"""基于语义 ID 的生成式推荐：Mamba vs Transformer。

## 与 genrec_next.py 的关键差别

genrec_next.py 用平铺物品词表，模型要学 437 万个 embedding，每个只被观测 2.7 次，
实测 user_AUC 只有 0.52（几乎随机）。

这里物品表示改为码本组合：

    item_emb = emb_a[code_a] + emb_b[code_b] + emb_c[code_c]

参数量从 437万 x d 降到 3 x 1024 x d，长尾物品通过共享码字继承同簇表示。
预测端同样拆成三个头，各自在 1024 个码字上做 softmax。

这是 OneRec 用 SID 的根本原因的一次亲手复现：不是省显存，是无界长尾 catalog 下
平铺词表根本训不动。

## 评测

沿用无偏设定：候选 = 随机曝光推给该用户的物品（均匀随机 -> 无偏），
按 log P(a) + log P(b) + log P(c) 给候选打分排序。
"""
import argparse, json, os, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.multiprocessing.set_sharing_strategy("file_system")
HERE = os.path.dirname(os.path.abspath(__file__))
from blocks import MambaBlock, Mamba2Block, AttnBlock

D = os.path.join(HERE, "data/KuaiRand-1K/data")


class SIDGen(nn.Module):
    def __init__(self, n_code, n_layers_sid, arch="mamba2", d=256, layers=2,
                 maxlen=2048, d_state=128, headdim=64, drop=0.1):
        super().__init__()
        self.arch, self.L = arch, n_layers_sid
        # 物品由码本组合表示——不再有 437 万行的 embedding 表
        self.code_emb = nn.ModuleList([nn.Embedding(n_code + 1, d, padding_idx=0)
                                       for _ in range(n_layers_sid)])
        self.pos = nn.Embedding(maxlen, d)
        if arch == "mamba2":
            self.blocks = nn.ModuleList([Mamba2Block(d, n_state=d_state, headdim=headdim,
                                                     drop=drop) for _ in range(layers)])
        elif arch == "mamba":
            self.blocks = nn.ModuleList([MambaBlock(d, n_state=d_state, drop=drop)
                                         for _ in range(layers)])
        else:
            self.blocks = nn.ModuleList([AttnBlock(d, drop=drop) for _ in range(layers)])
        self.backend = self.blocks[0].backend
        self.ln = nn.LayerNorm(d)
        self.drop = nn.Dropout(drop)
        self.heads = nn.ModuleList([nn.Linear(d, n_code) for _ in range(n_layers_sid)])
        for e in self.code_emb:
            nn.init.normal_(e.weight, std=0.02)
            with torch.no_grad():
                e.weight[0].zero_()

    def encode(self, codes):
        """codes: (B, T, L) 每个位置一个物品的 L 个码字（0 表示 padding）。"""
        B, T, _ = codes.shape
        x = sum(self.code_emb[l](codes[:, :, l]) for l in range(self.L))
        pad = (codes[:, :, 0] == 0).unsqueeze(-1)
        x = self.drop(x + self.pos(torch.arange(T, device=codes.device))[None])
        x = x.masked_fill(pad, 0.0)
        causal = torch.triu(torch.ones(T, T, device=codes.device, dtype=torch.bool), 1)
        for b in self.blocks:
            x = b(x, causal)
            x = x.masked_fill(pad, 0.0)
        return self.ln(x)

    def forward(self, codes):
        h = self.encode(codes)
        return [head(h) for head in self.heads]      # L 个 (B,T,n_code)

    @torch.no_grad()
    def score_candidates(self, codes, cand_codes):
        """cand_codes: (B, C, L)。返回每个候选的 log 概率之和。"""
        h = self.encode(codes)[:, -1]                # (B,d)
        s = 0
        for l in range(self.L):
            lp = F.log_softmax(self.heads[l](h), dim=-1)          # (B,n_code)
            s = s + torch.gather(lp, 1, cand_codes[:, :, l] - 1)  # 码字从 1 开始
        return s


def build(maxlen, sid_path, min_hist=200):
    z = np.load(os.path.join(HERE, sid_path), allow_pickle=True)
    item_ids, codes = z["item_ids"], z["codes"] + 1        # 0 留给 padding
    n_code, n_lay = int(z["codebook"]), int(z["layers"])
    i2row = {v: i for i, v in enumerate(item_ids)}

    cols = ["user_id", "video_id", "time_ms", "is_click"]
    std = pd.concat([pd.read_csv(os.path.join(D, f), usecols=cols) for f in
                     ["log_standard_4_08_to_4_21_1k.csv",
                      "log_standard_4_22_to_5_08_1k.csv"]], ignore_index=True)
    std = std.sort_values(["user_id", "time_ms"])
    rnd = pd.read_csv(os.path.join(D, "log_random_4_22_to_5_08_1k.csv"), usecols=cols)

    std["row"] = std.video_id.map(i2row).astype(np.int64)
    rnd["row"] = rnd.video_id.map(i2row).astype(np.int64)

    hist, uidx = {}, {}
    for u, g in std.groupby("user_id", sort=False):
        if len(g) < min_hist:
            continue
        uidx[u] = len(uidx)
        hist[uidx[u]] = codes[g.row.values]                # (T, L)
    gt = {}
    for u, g in rnd.groupby("user_id", sort=False):
        if u not in uidx:
            continue
        if len(g) >= 10 and 0 < g.is_click.sum() < len(g):
            gt[uidx[u]] = (codes[g.row.values], g.is_click.values.astype(np.float32))
    return hist, gt, n_code, n_lay


class DS(torch.utils.data.Dataset):
    def __init__(self, hist, maxlen):
        self.h, self.L = hist, maxlen
        self.keys = sorted(hist.keys())

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        c = self.h[self.keys[i]]
        L = self.L
        a = c[-(L + 1):]
        seq, tgt = a[:-1], a[1:]
        n = min(len(seq), L)
        ps = np.zeros((L, c.shape[1]), np.int64)
        pt = np.zeros((L, c.shape[1]), np.int64)
        ps[-n:], pt[-n:] = seq[-n:], tgt[-n:]
        return torch.from_numpy(ps), torch.from_numpy(pt)


@torch.no_grad()
def evaluate(model, hist, gt, maxlen, dev, ks=(1, 5, 10)):
    from sklearn.metrics import roc_auc_score
    model.eval()
    R = {f"recall@{k}": 0.0 for k in ks} | {f"ndcg@{k}": 0.0 for k in ks}
    aucs, n = [], 0
    for u in sorted(gt.keys()):
        c = hist[u]
        m = min(len(c), maxlen)
        pc = np.zeros((1, maxlen, c.shape[1]), np.int64)
        pc[0, -m:] = c[-m:]
        cand, lab = gt[u]
        sc = model.score_candidates(torch.from_numpy(pc).to(dev),
                                    torch.from_numpy(cand[None]).to(dev))[0]
        sc = sc.float().cpu().numpy()
        rel = lab[np.argsort(-sc)]
        npos = int(lab.sum())
        for k in ks:
            R[f"recall@{k}"] += float(rel[:k].sum()) / npos
            dcg = float(sum(rel[j] / np.log2(j + 2) for j in range(min(k, len(rel)))))
            idcg = float(sum(1 / np.log2(j + 2) for j in range(min(k, npos))))
            R[f"ndcg@{k}"] += dcg / idcg
        aucs.append(roc_auc_score(lab, sc))
        n += 1
    return {k: round(v / n, 5) for k, v in R.items()} | \
           {"user_AUC": round(float(np.mean(aucs)), 5), "n_users": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["mamba2", "mamba", "transformer"], default="mamba2")
    ap.add_argument("--maxlen", type=int, default=2048)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--d_state", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--sid", default="data/kuairand1k_sid.npz")
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    hist, gt, n_code, n_lay = build(a.maxlen, a.sid)
    print(f"用户 {len(hist)}  可评测 {len(gt)}  码本 {n_code} x {n_lay} 层  "
          f"建样本 {time.time()-t0:.0f}s")

    dl = torch.utils.data.DataLoader(DS(hist, a.maxlen), batch_size=a.batch,
                                     shuffle=True, num_workers=a.workers, drop_last=True)
    model = SIDGen(n_code, n_lay, a.arch, a.d, a.layers, a.maxlen, a.d_state).to(dev)
    npar = sum(p.numel() for p in model.parameters())
    print(f"arch={a.arch} backend={model.backend} 参数 {npar:,}"
          f"（对比平铺词表需 {487979*a.d/1e6:.0f}M 仅 item embedding）")
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)

    H = []
    for ep in range(1, a.epochs + 1):
        model.train(); tot = m = 0.0; t1 = time.time()
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for s, t in dl:
            s, t = s.to(dev), t.to(dev)
            with torch.autocast("cuda", torch.bfloat16, enabled=(a.amp and dev == "cuda")):
                outs = model(s)
                msk = (t[:, :, 0] != 0)
                loss = sum(F.cross_entropy(o[msk], t[:, :, l][msk] - 1)
                           for l, o in enumerate(outs)) / len(outs)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += loss.item(); m += 1
        rec = {"epoch": ep, "loss": round(tot / m, 4), "epoch_s": round(time.time() - t1, 1),
               "peak_mb": round(torch.cuda.max_memory_allocated() / 1048576, 1) if dev == "cuda" else 0}
        if ep % 2 == 0 or ep == a.epochs:
            rec.update(evaluate(model, hist, gt, a.maxlen, dev))
        H.append(rec)
        print(json.dumps(rec), flush=True)

    best = max([h for h in H if "user_AUC" in h], key=lambda r: r["user_AUC"])
    out = {"config": vars(a), "backend": model.backend, "n_params": npar,
           "history": H, "best": best}
    fp = os.path.join(HERE, f"results/sidgen_{a.arch}_L{a.maxlen}_s{a.seed}.json")
    with open(fp, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n最佳: {json.dumps({k: v for k, v in best.items() if '@' in k or k in ('epoch','user_AUC')})}")
    print(f"结果已写入 {fp}")


if __name__ == "__main__":
    main()
