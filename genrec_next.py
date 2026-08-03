"""生成式推荐：next-item 生成 + 无偏 recall 评测。

## 与前面工作的关系

前面做的是**判别式**——给定 (历史, 候选)，打一个分。
这里是**生成式**——给定历史，从全量物品里生成/排出 top-k，这是 TIGER / HSTU / OneRec
那条线的起点形态（SID 是后续的词表压缩技巧，不影响"长上下文有没有用"这个问题）。

## 无偏评测（这一点文献里几乎没人做）

生成式推荐的评测普遍在有偏日志上算 recall。这里用 KuaiRand 的 `is_rand`：

    从随机曝光日志里取用户**实际点击**的物品作为 ground truth。
    这些物品是被均匀随机推到用户面前的，用户仍然点了 —— 是不含曝光偏差的真实偏好。

历史一律取自标准日志（时间上早于随机曝光窗口），避免泄漏。

## 要回答的问题

长上下文对**生成式**推荐有没有用？前面在判别式 CTR 上测出的收益（20000+ 桶 +0.025）
能不能迁移到生成任务上。
"""
import argparse, json, os, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.multiprocessing.set_sharing_strategy("file_system")
HERE = os.path.dirname(os.path.abspath(__file__))
from blocks import FILES, FB, MambaBlock, Mamba2Block, AttnBlock


class SeqGen(nn.Module):
    """序列编码器 + 全量物品 softmax 头（权重与 item embedding 绑定）。"""

    def __init__(self, n_items, arch="mamba2", d=256, layers=2, maxlen=8192,
                 d_state=128, headdim=64, drop=0.1):
        super().__init__()
        self.arch = arch
        self.item = nn.Embedding(n_items + 1, d, padding_idx=0)
        self.fb = nn.Linear(len(FB), d)
        self.pos = nn.Embedding(maxlen, d)
        if arch == "mamba2":
            self.blocks = nn.ModuleList([Mamba2Block(d, n_state=d_state,
                                                     headdim=headdim, drop=drop)
                                         for _ in range(layers)])
        elif arch == "mamba":
            self.blocks = nn.ModuleList([MambaBlock(d, n_state=d_state, drop=drop)
                                         for _ in range(layers)])
        else:
            self.blocks = nn.ModuleList([AttnBlock(d, drop=drop) for _ in range(layers)])
        self.backend = self.blocks[0].backend
        self.ln = nn.LayerNorm(d)
        self.drop = nn.Dropout(drop)
        nn.init.normal_(self.item.weight, std=0.02)
        with torch.no_grad():
            self.item.weight[0].zero_()

    def encode(self, hist, fb):
        B, L = hist.shape
        pad = (hist == 0).unsqueeze(-1)
        x = self.item(hist) + self.fb(fb)
        x = self.drop(x + self.pos(torch.arange(L, device=hist.device))[None])
        x = x.masked_fill(pad, 0.0)
        causal = torch.triu(torch.ones(L, L, device=hist.device, dtype=torch.bool), 1)
        for b in self.blocks:
            x = b(x, causal)
            x = x.masked_fill(pad, 0.0)
        return self.ln(x)

    def forward(self, hist, fb, pos_items, neg_items):
        """训练：BCE + 负采样（全量 softmax 在 48 万物品上放不下）。"""
        h = self.encode(hist, fb)
        pe, ne = self.item(pos_items), self.item(neg_items)
        return (h * pe).sum(-1), (h * ne).sum(-1)

    @torch.no_grad()
    def topk(self, hist, fb, k=200, exclude=None):
        """生成：用最后一个位置的状态对全量物品打分取 top-k。"""
        h = self.encode(hist, fb)[:, -1]
        logits = h @ self.item.weight.T
        logits[:, 0] = -1e9
        if exclude is not None:
            logits.scatter_(1, exclude, -1e9)
        return logits.topk(k, dim=-1).indices


class GenDataset(torch.utils.data.Dataset):
    def __init__(self, hv, hf, users, ends, maxlen, n_items, seed=0):
        self.hv, self.hf, self.u, self.e = hv, hf, users, ends
        self.maxlen, self.n_items = maxlen, n_items
        self.rng = np.random.RandomState(seed)

    def __len__(self):
        return len(self.u)

    def __getitem__(self, i):
        u, e, L = self.u[i], self.e[i], self.maxlen
        v, f = self.hv[u], self.hf[u]
        s = max(0, e - L - 1)
        av, af = v[s:e], f[s:e]                       # 取 L+1 段，再切成输入/目标
        seq, fb, tgt = av[:-1], af[:-1], av[1:]       # 长度一致，右移一位
        n = min(len(seq), L)
        pv = np.zeros(L, np.int64); pf = np.zeros((L, len(FB)), np.float32)
        pt = np.zeros(L, np.int64)
        pv[-n:], pf[-n:], pt[-n:] = seq[-n:], fb[-n:], tgt[-n:]
        neg = self.rng.randint(1, self.n_items, size=L)
        neg = np.where(pt == 0, 0, neg)
        return (torch.from_numpy(pv), torch.from_numpy(pf),
                torch.from_numpy(pt), torch.from_numpy(neg))


def build(dataset="1k", maxlen=8192, min_item_freq=5, min_hist=200):
    sub, std_files, rnd_file = FILES[dataset]
    root = os.path.join(HERE, "data", sub, "data")
    cols = ["user_id", "video_id", "time_ms"] + FB
    std = pd.concat([pd.read_csv(os.path.join(root, f), usecols=cols)
                     for f in std_files], ignore_index=True).sort_values(["user_id", "time_ms"])
    rnd = pd.read_csv(os.path.join(root, rnd_file), usecols=cols
                      ).sort_values(["user_id", "time_ms"])

    vc = std.video_id.value_counts()
    vid = {v: i + 2 for i, v in enumerate(vc[vc >= min_item_freq].index)}
    n_items = len(vid) + 1
    std["vid"] = std.video_id.map(vid).fillna(1).astype(np.int64)
    rnd["vid"] = rnd.video_id.map(vid).fillna(1).astype(np.int64)

    hv, hf, uidx = {}, {}, {}
    for u, g in std.groupby("user_id", sort=False):
        if len(g) < min_hist:
            continue
        uidx[u] = len(uidx)
        hv[uidx[u]] = g.vid.values
        hf[uidx[u]] = g[FB].values.astype(np.float32)

    # 无偏评测集：候选 = 随机推给该用户的全部物品，标签 = 是否点击。
    # 候选由均匀随机曝光产生，故不含曝光偏差；候选集小，区分度高。
    # （早先试过"从 48.8 万全量物品里排出长尾 GT"，随机命中率仅 0.0018，测不出差异。）
    gt = {}
    for u, g in rnd.groupby("user_id", sort=False):
        if u not in uidx:
            continue
        d = g[g.vid > 1]
        if len(d) >= 10 and d.is_click.sum() >= 1 and d.is_click.sum() < len(d):
            gt[uidx[u]] = (d.vid.values.astype(np.int64),
                           d.is_click.values.astype(np.float32))

    users = np.array(sorted(hv.keys()), dtype=np.int32)
    ends = np.array([len(hv[u]) for u in users], dtype=np.int32)
    return hv, hf, users, ends, gt, n_items


@torch.no_grad()
def eval_unbiased(model, hv, hf, gt, maxlen, dev, ks=(1, 5, 10), bs=8):
    """在"随机曝光给该用户的候选集"内排序，看点击的物品能否被排到前面。

    候选由均匀随机曝光产生 -> 无偏。指标：NDCG@k、Recall@k、以及用户级 AUC。
    """
    from sklearn.metrics import roc_auc_score
    model.eval()
    us = sorted(gt.keys())
    R = {f"recall@{k}": 0.0 for k in ks} | {f"ndcg@{k}": 0.0 for k in ks}
    aucs, n = [], 0
    for b in range(0, len(us), bs):
        chunk = us[b:b + bs]
        pv = np.zeros((len(chunk), maxlen), np.int64)
        pf = np.zeros((len(chunk), maxlen, len(FB)), np.float32)
        for r, u in enumerate(chunk):
            v, f = hv[u], hf[u]
            m = min(len(v), maxlen)
            pv[r, -m:], pf[r, -m:] = v[-m:], f[-m:]
        h = model.encode(torch.from_numpy(pv).to(dev),
                         torch.from_numpy(pf).to(dev))[:, -1]          # (B,d)
        for r, u in enumerate(chunk):
            cand, lab = gt[u]
            e = model.item(torch.from_numpy(cand).to(dev))              # (C,d)
            sc = (e @ h[r]).float().cpu().numpy()
            order = np.argsort(-sc)
            rel = lab[order]
            npos = int(lab.sum())
            for k in ks:
                R[f"recall@{k}"] += float(rel[:k].sum()) / npos
                dcg = float(sum(rel[j] / np.log2(j + 2) for j in range(min(k, len(rel)))))
                idcg = sum(1 / np.log2(j + 2) for j in range(min(k, npos)))
                R[f"ndcg@{k}"] += dcg / idcg
            aucs.append(roc_auc_score(lab, sc))
            n += 1
    out = {k: round(float(v) / n, 5) for k, v in R.items()}
    out["user_AUC"] = round(float(np.mean(aucs)), 5)
    out["n_users"] = n
    out["avg_cand"] = round(float(np.mean([len(gt[u][0]) for u in us])), 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["mamba2", "mamba", "transformer"], default="mamba2")
    ap.add_argument("--maxlen", type=int, default=2048)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--d_state", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    hv, hf, users, ends, gt, n_items = build("1k", a.maxlen)
    print(f"用户 {len(users)}  物品 {n_items:,}  无偏GT用户 {len(gt)}  "
          f"平均GT物品 {np.mean([len(v) for v in gt.values()]):.1f}  建样本 {time.time()-t0:.0f}s")

    ds = GenDataset(hv, hf, users, ends, a.maxlen, n_items, a.seed)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=True,
                                     num_workers=a.workers, drop_last=True)
    model = SeqGen(n_items, a.arch, a.d, a.layers, a.maxlen, a.d_state).to(dev)
    print(f"arch={a.arch} backend={model.backend} 参数 {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)

    hist = []
    for ep in range(1, a.epochs + 1):
        model.train(); tot = m = 0.0; t1 = time.time()
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for v, f, pos, neg in dl:
            v, f, pos, neg = v.to(dev), f.to(dev), pos.to(dev), neg.to(dev)
            with torch.autocast("cuda", torch.bfloat16, enabled=(a.amp and dev == "cuda")):
                lp, ln = model(v, f, pos, neg)
                msk = (pos != 0).float()
                loss = ((F.softplus(-lp) + F.softplus(ln)) * msk).sum() / msk.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += loss.item(); m += 1
        ev = eval_unbiased(model, hv, hf, gt, a.maxlen, dev)
        pk = torch.cuda.max_memory_allocated() / 1048576 if dev == "cuda" else 0
        rec = {"epoch": ep, "loss": round(tot / m, 4), "epoch_s": round(time.time() - t1, 1),
               "peak_mb": round(pk, 1), **ev}
        hist.append(rec)
        print(json.dumps(rec), flush=True)

    best = max(hist, key=lambda r: r["user_AUC"])
    out = {"config": vars(a), "backend": model.backend, "history": hist, "best": best}
    fp = os.path.join(HERE, f"results/genrec_{a.arch}_L{a.maxlen}_d{a.d}_s{a.seed}.json")
    with open(fp, "w") as fjs:
        json.dump(out, fjs, indent=2, ensure_ascii=False)
    print(f"\n最佳: " + json.dumps({k: v for k, v in best.items() if "@" in k or k == "epoch"}))
    print(f"结果已写入 {fp}")


if __name__ == "__main__":
    main()
