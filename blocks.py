"""序列编码器的三种骨干：Mamba-1 / Mamba-2(SSD) / Transformer。

从判别式那条线（mamba-cvr 仓库）抽出来的公共部分，保证本仓库自包含。
后端按设备切换的两条硬约束（都是实测踩出来的）：
  - CUDA 上 attention 必须走 SDPA/flash：朴素实现在 L=4096/batch=256/2头 下
    单个 L x L 矩阵按 fp32 就是 34 GB，任何卡都会 OOM。
  - MPS 上反而要用朴素实现：PyTorch 2.6 的 MPS SDPA 没走 memory-efficient 内核。
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FB = ["is_click", "long_view", "is_like"]
FILES = {
    "pure": ("KuaiRand-Pure", ["log_standard_4_08_to_4_21_pure.csv",
                               "log_standard_4_22_to_5_08_pure.csv"],
             "log_random_4_22_to_5_08_pure.csv"),
    "1k":   ("KuaiRand-1K",   ["log_standard_4_08_to_4_21_1k.csv",
                               "log_standard_4_22_to_5_08_1k.csv"],
             "log_random_4_22_to_5_08_1k.csv"),
}

try:
    from mamba_ssm import Mamba as MambaSSM
    HAS_MAMBA_SSM = True
except Exception:
    HAS_MAMBA_SSM = False
try:
    from mamba_ssm import Mamba2 as Mamba2SSM
    HAS_MAMBA2 = True
except Exception:
    HAS_MAMBA2 = False


def pscan(a, b):
    """Hillis-Steele 并行扫描：h_t = a_t * h_{t-1} + b_t。无 CUDA 时的退路。"""
    h, A = b, a
    L, d = a.shape[1], 1
    while d < L:
        hs = torch.cat([torch.zeros_like(h[:, :d]), h[:, :-d]], 1)
        As = torch.cat([torch.ones_like(A[:, :d]), A[:, :-d]], 1)
        h = h + A * hs
        A = A * As
        d *= 2
    return h


class MambaFallback(nn.Module):
    """纯 PyTorch 的选择性状态空间块。逻辑与 S6 一致，但没有 fused kernel。"""

    def __init__(self, d, n_state=16, expand=2):
        super().__init__()
        di = d * expand
        self.di, self.n = di, n_state
        self.in_proj = nn.Linear(d, 2 * di)
        self.conv = nn.Conv1d(di, di, 4, padding=3, groups=di)
        self.dt = nn.Linear(di, di)
        self.BC = nn.Linear(di, 2 * n_state)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, n_state + 1).float())
                                  .repeat(di, 1))
        self.D = nn.Parameter(torch.ones(di))
        self.out_proj = nn.Linear(di, d)

    def forward(self, x):
        B, L, _ = x.shape
        u, z = self.in_proj(x).chunk(2, -1)
        u = self.conv(u.transpose(1, 2))[:, :, :L].transpose(1, 2)
        u = F.silu(u)
        dt = F.softplus(self.dt(u))                        # (B,L,di)
        Bm, Cm = self.BC(u).chunk(2, -1)                   # (B,L,n)
        A = -torch.exp(self.A_log)                         # (di,n)
        dA = torch.exp(dt[..., None] * A[None, None])      # (B,L,di,n)
        dB = dt[..., None] * Bm[:, :, None, :]
        h = pscan(dA, dB * u[..., None])
        y = (h * Cm[:, :, None, :]).sum(-1) + self.D * u
        return self.out_proj(y * F.silu(z))


class Mamba2Block(nn.Module):
    """Mamba-2 / SSD（Dao & Gu, ICML 2024, arXiv:2405.21060）。

    相对 Mamba-1 的关键差别：核心层快 2–8×，且 SSD 让**大状态维变便宜**——
    这正好对应我们在 Mamba-1 上测到的痛点（d_state 16→64 精度只涨 0.0017，
    但一轮从 182.8 秒涨到 455.0 秒，成本优势全没了）。
    Mamba-2 的默认 d_state 就是 64–128。
    """

    def __init__(self, d, n_state=64, expand=2, headdim=64, drop=0.1):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.mix = Mamba2SSM(d_model=d, d_state=n_state, d_conv=4,
                             expand=expand, headdim=headdim)
        self.backend = f"mamba2/SSD(d_state={n_state})"
        self.drop = nn.Dropout(drop)

    def forward(self, x, causal=None):
        return x + self.drop(self.mix(self.ln(x)))


class MambaBlock(nn.Module):
    def __init__(self, d, n_state=16, expand=2, drop=0.1):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        if HAS_MAMBA_SSM and torch.cuda.is_available():
            self.mix = MambaSSM(d_model=d, d_state=n_state, d_conv=4, expand=expand)
            self.backend = "mamba_ssm(CUDA)"
        else:
            self.mix = MambaFallback(d, n_state, expand)
            self.backend = "pure-pytorch(fallback)"
        self.drop = nn.Dropout(drop)

    def forward(self, x, causal=None):
        return x + self.drop(self.mix(self.ln(x)))


class AttnBlock(nn.Module):
    """对照臂。注意力后端按设备切换——这不是可选项：

    MPS：PyTorch 2.6 的 MPS SDPA 没走 memory-efficient 内核，实测比朴素实现
         还费（L=2000/B=32：4156MB vs 3048MB），故用朴素。
    CUDA：SDPA 走 flash-attention，不物化 L×L。L=4096/B=256/2头 的注意力矩阵
         按 fp32 算是 34 GB，朴素实现在任何卡上都会 OOM。
    """

    def __init__(self, d, heads=2, drop=0.1):
        super().__init__()
        self.h = heads
        self.use_sdpa = torch.cuda.is_available()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(),
                                nn.Linear(2 * d, d), nn.Dropout(drop))
        self.drop = nn.Dropout(drop)
        self.backend = "transformer"

    def forward(self, x, causal):
        B, L, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).chunk(3, -1)
        shp = lambda t: t.view(B, L, self.h, D // self.h).transpose(1, 2)
        q, k, v = shp(q), shp(k), shp(v)
        if self.use_sdpa:
            o = F.scaled_dot_product_attention(
                q, k, v, is_causal=True,
                dropout_p=self.drop.p if self.training else 0.0)
        else:
            att = (q @ k.transpose(-2, -1)) / (D // self.h) ** 0.5
            att = att.masked_fill(causal, float("-inf")).softmax(-1)
            o = self.drop(att) @ v
        o = o.transpose(1, 2).reshape(B, L, D)
        return x + self.ff(self.ln2(x + self.drop(self.proj(o))))



