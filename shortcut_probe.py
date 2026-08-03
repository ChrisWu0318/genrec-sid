"""生成式推荐里的 shortcut：模型真的在用用户历史，还是在吐热度先验？

## 思路来源

迁移自 Video-R1/T-GRPO 那条线的做法（USYD CS41-1 capstone，Enhanced T-GRPO
for Video Temporal Reasoning）：视频问答里模型可能靠语言先验猜对答案而没真看视频，
判定方法是**输入消融**——把视频遮蔽/破坏，看准确率掉不掉。掉得少就说明没在用。

对应关系是字面级的：

    Video-QA:  模型在看视频，还是靠语言先验？
    GenRec:    模型在用用户历史，还是靠热度先验？

## 为什么怀疑这里也有 shortcut

本仓库此前三个互相独立的观察，全部符合"模型没怎么用历史"这一个解释：

  · 三个架构（Mamba/Mamba-2/Transformer）差异被 seed 噪声淹没
  · 上下文 512 -> 8192（16 倍）只涨 0.005~0.008
  · 模型输出比训练日志**更**集中（有效物品数 −43%），离无偏吸引力更远
    （corr 0.170 vs 日志的 0.407）

第三条尤其可疑——这正是"输出热度先验"该有的形状。

## 四种输入破坏

    full     真实历史（基线）
    empty    历史置空，模型只能吐先验
    swap     换成随机另一个用户的历史（对应视频那边的"换成随机视频"）
    shuffle  同一批物品、打乱时序（测的是"有没有用顺序"而非"有没有用内容"）

再加一个直接量化：不同用户 top-k 列表的平均重合度。
若重合度极高，说明模型在给所有人推同一个榜。
"""
import argparse, json, os, sys, time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from blocks import FILES, FB
from genrec_sid import SIDGen


def load(dataset, sid_path, min_hist, min_cand=10):
    sub, std_f, rnd_f = FILES[dataset]
    root = os.path.join(HERE, "data", sub, "data")
    cols = ["user_id", "video_id", "time_ms"] + FB
    std = pd.concat([pd.read_csv(os.path.join(root, f), usecols=cols) for f in std_f],
                    ignore_index=True).sort_values(["user_id", "time_ms"])
    rnd = pd.read_csv(os.path.join(root, rnd_f), usecols=cols)
    z = np.load(os.path.join(HERE, sid_path), allow_pickle=True)
    item_ids, codes = z["item_ids"], z["codes"] + 1
    n_code, n_lay = int(z["codebook"]), int(z["layers"])
    i2row = {v: i for i, v in enumerate(item_ids)}
    for df in (std, rnd):
        df["row"] = df.video_id.map(i2row)
    std = std.dropna(subset=["row"]); std["row"] = std.row.astype(np.int64)
    rnd = rnd.dropna(subset=["row"]); rnd["row"] = rnd.row.astype(np.int64)
    hist = {u: codes[g.row.values] for u, g in std.groupby("user_id", sort=False)
            if len(g) >= min_hist}
    gt = {}
    for u, g in rnd.groupby("user_id", sort=False):
        if u in hist and len(g) >= min_cand and 0 < g.is_click.sum() < len(g):
            gt[u] = (codes[g.row.values], g.is_click.values.astype(np.float32))
    return hist, gt, codes, item_ids, n_code, n_lay


def pack(hist, ks, L, n_lay, mode="full", rng=None, alt=None):
    """按 mode 构造输入历史。alt 为用于 swap 的另一批用户 key。"""
    out = np.zeros((len(ks), L, n_lay), np.int64)
    for r, k in enumerate(ks):
        if mode == "empty":
            continue
        src = hist[alt[r]] if mode == "swap" else hist[k]
        c = src[-L:]
        if mode == "shuffle":
            c = c[rng.permutation(len(c))]
        out[r, -len(c):] = c
    return torch.from_numpy(out)


def cand_score(model, h_row, cand, n_lay, dev):
    s = 0
    for l in range(n_lay):
        lp = F.log_softmax(model.heads[l](h_row).float(), -1)
        s = s + lp[torch.from_numpy(cand[:, l] - 1).to(dev)]
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="pure")
    ap.add_argument("--sid", default="data/sid_pure_c256_l3.npz")
    ap.add_argument("--arch", default="mamba2")
    ap.add_argument("--maxlen", type=int, default=512)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--d_state", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--min_hist", type=int, default=20)
    ap.add_argument("--topk", type=int, default=20, help="算列表重合度用的 k")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--amp", action="store_true")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    hist, gt, codes, item_ids, n_code, n_lay = load(a.dataset, a.sid, a.min_hist)
    keys = sorted(hist.keys()); L = a.maxlen
    print(f"[{a.dataset}] 用户 {len(keys):,}  可评测 {len(gt):,}  SID {n_code}x{n_lay}")

    model = SIDGen(n_code, n_lay, a.arch, a.d, 2, L, a.d_state).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train(); kk = list(keys); np.random.shuffle(kk); tot = m = 0
        for i in range(0, len(kk) - a.batch, a.batch):
            bs = kk[i:i + a.batch]
            ps = np.zeros((len(bs), L, n_lay), np.int64)
            pt = np.zeros((len(bs), L, n_lay), np.int64)
            for r, k in enumerate(bs):
                c = hist[k][-(L + 1):]
                s_, t_ = c[:-1], c[1:]
                n = min(len(s_), L)
                ps[r, -n:], pt[r, -n:] = s_[-n:], t_[-n:]
            s = torch.from_numpy(ps).to(dev); t = torch.from_numpy(pt).to(dev)
            with torch.autocast("cuda", torch.bfloat16, enabled=(a.amp and dev == "cuda")):
                outs = model(s)
                msk = t[:, :, 0] != 0
                loss = sum(F.cross_entropy(o[msk], t[:, :, l][msk] - 1)
                           for l, o in enumerate(outs)) / n_lay
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += float(loss.detach()); m += 1
        if ep % 5 == 0 or ep == a.epochs:
            print(f"  epoch {ep}  loss {tot/m:.4f}", flush=True)
    print(f"训练 {time.time()-t0:.0f}s\n")

    # ---- 四种输入破坏下的无偏 AUC ----
    from sklearn.metrics import roc_auc_score
    eu = sorted(gt.keys())
    rng = np.random.RandomState(a.seed)
    model.eval()
    res = {}
    topk_lists = {}
    for mode in ("full", "empty", "swap", "shuffle"):
        aucs = []
        lists = []
        with torch.no_grad():
            for i in range(0, len(eu), a.batch):
                bs = eu[i:i + a.batch]
                alt = [eu[(i + j + 137) % len(eu)] for j in range(len(bs))]  # 错位换人
                s = pack(hist, bs, L, n_lay, mode, rng, alt).to(dev)
                h = model.encode(s)[:, -1]
                for r, u in enumerate(bs):
                    cand, lab = gt[u]
                    sc = cand_score(model, h[r], cand, n_lay, dev).cpu().numpy()
                    aucs.append(roc_auc_score(lab, sc))
                # 列表重合度：取第一层码本的 top-k 作为代表
                lp0 = F.log_softmax(model.heads[0](h).float(), -1)
                lists.append(lp0.topk(a.topk, -1).indices.cpu().numpy())
        res[mode] = float(np.mean(aucs))
        topk_lists[mode] = np.concatenate(lists, 0)

    print("=== 输入消融：无偏 user_AUC ===")
    base = res["full"]
    for mode in ("full", "empty", "swap", "shuffle"):
        d = res[mode] - base
        tag = "（基线）" if mode == "full" else f"  Δ {d:+.5f}   保留 {100*(res[mode]-0.5)/(base-0.5):.0f}% 的有效信号"
        print(f"  {mode:<8} {res[mode]:.5f}{tag}")

    # ---- 个性化程度：不同用户 top-k 的平均重合度 ----
    T = topk_lists["full"]
    n = min(2000, len(T))
    idx = rng.choice(len(T), n, replace=False)
    sub = T[idx]
    ov = []
    for _ in range(5000):
        i, j = rng.randint(0, n, 2)
        if i != j:
            ov.append(len(np.intersect1d(sub[i], sub[j])) / a.topk)
    ovl = float(np.mean(ov))
    print(f"\n=== 个性化程度 ===")
    print(f"  随机两个用户的 top-{a.topk} 平均重合度  {ovl:.1%}")
    print(f"  （若接近 100%，说明模型在给所有人推同一个榜）")

    drop_swap = (base - res["swap"]) / max(base - 0.5, 1e-9)
    verdict = ("模型基本没用历史 —— shortcut 坐实" if drop_swap < 0.2 else
               "历史被部分使用" if drop_swap < 0.5 else "历史是主要依据")
    print(f"\n=== 结论 ===\n  换成别人的历史，有效信号损失 {drop_swap:.1%}  -> {verdict}")

    out = {"auc": res, "topk_overlap": ovl, "signal_loss_on_swap": float(drop_swap),
           "verdict": verdict, "config": vars(a)}
    fp = os.path.join(HERE, f"results/shortcut_{a.dataset}.json")
    with open(fp, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n已写入 {fp}")


if __name__ == "__main__":
    main()
