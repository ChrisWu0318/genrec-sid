"""方向① 第二枪（v2）：模型继承了多少闭环偏差。

## v1 的问题

v1 的 top-k 取法是「第一层 top-k、第二三层 argmax」——不是 beam search，
所有候选共享同一个后缀，输出分布必然畸变。得出的相关性数字不可用。

## v2 修了两件事

**① 正确的联合 top-K**
本模型的三个头共享隐状态、彼此独立，即 P(c0,c1,c2)=P(c0)P(c1)P(c2)。
所以联合 top-K 可以精确求：每层取 top-m，枚举 m^3 个组合按 logp 之和排序。
（注意：这与 OneRec 的自回归 SID 生成不同——那里 c1 条件于 c0。
  本模型是因子化的，属于简化版，这个差异会影响分布形状，需在结论中标注。）

**② 加集中度指标**
只看「被埋没物品的份额」分不清两件事：
    模型真的挖掘了长尾  vs  模型只是输出更分散
所以同时报 Gini、top10% 份额、有效物品数（熵的指数）。
若模型的份额提升完全由「更分散」解释，那不算逃出闭环。
"""
import argparse, json, os, sys
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from blocks import FILES, FB
from genrec_sid import SIDGen


def concentration(w):
    """返回 (Gini, top10%份额, 有效物品数)。w 为非负权重向量。"""
    w = np.asarray(w, dtype=float)
    w = w[w >= 0]
    s = w.sum()
    if s <= 0:
        return float("nan"), float("nan"), float("nan")
    p = w / s
    x = np.sort(p)
    n = len(x)
    gini = float((2 * np.arange(1, n + 1) - n - 1).dot(x) / n)
    top10 = float(np.sort(p)[::-1][:max(1, n // 10)].sum())
    nz = p[p > 0]
    eff = float(np.exp(-(nz * np.log(nz)).sum()))
    return gini, top10, eff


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
    ap.add_argument("--topk", type=int, default=50, help="每用户取的候选物品数")
    ap.add_argument("--beam_m", type=int, default=16, help="每层保留的码字数")
    ap.add_argument("--min_rand", type=int, default=30)
    ap.add_argument("--min_hist", type=int, default=20)
    ap.add_argument("--amp", action="store_true")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sub, std_f, rnd_f = FILES[a.dataset]
    root = os.path.join(HERE, "data", sub, "data")
    cols = ["user_id", "video_id", "time_ms"] + FB
    std = pd.concat([pd.read_csv(os.path.join(root, f), usecols=cols) for f in std_f],
                    ignore_index=True).sort_values(["user_id", "time_ms"])
    rnd = pd.read_csv(os.path.join(root, rnd_f), usecols=cols)

    z = np.load(os.path.join(HERE, a.sid), allow_pickle=True)
    item_ids, codes = z["item_ids"], z["codes"] + 1
    n_code, n_lay = int(z["codebook"]), int(z["layers"])
    assert n_lay == 3, "本脚本的联合 top-K 按 3 层写死"
    i2row = {v: i for i, v in enumerate(item_ids)}
    print(f"[{a.dataset}] SID {n_code}x{n_lay}  物品 {len(item_ids):,}")

    std["row"] = std.video_id.map(i2row)
    std = std.dropna(subset=["row"]); std["row"] = std.row.astype(np.int64)
    hist = {u: codes[g.row.values] for u, g in std.groupby("user_id", sort=False)
            if len(g) >= a.min_hist}
    keys = sorted(hist.keys())
    print(f"可用用户 {len(keys):,}")

    L = a.maxlen
    def pack(ks, with_target):
        ps = np.zeros((len(ks), L, n_lay), np.int64)
        pt = np.zeros((len(ks), L, n_lay), np.int64) if with_target else None
        for r, k in enumerate(ks):
            c = hist[k][-(L + 1):] if with_target else hist[k]
            if with_target:
                s, t = c[:-1], c[1:]
            else:
                s = c
            n = min(len(s), L)
            ps[r, -n:] = s[-n:]
            if with_target:
                pt[r, -n:] = t[-n:]
        out = [torch.from_numpy(ps).to(dev)]
        if with_target:
            out.append(torch.from_numpy(pt).to(dev))
        return out

    model = SIDGen(n_code, n_lay, a.arch, a.d, 2, L, a.d_state).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for ep in range(1, a.epochs + 1):
        model.train(); np.random.shuffle(keys); tot = m = 0
        for i in range(0, len(keys) - a.batch, a.batch):
            s, t = pack(keys[i:i + a.batch], True)
            with torch.autocast("cuda", torch.bfloat16, enabled=(a.amp and dev == "cuda")):
                outs = model(s)
                msk = t[:, :, 0] != 0
                loss = sum(F.cross_entropy(o[msk], t[:, :, l][msk] - 1)
                           for l, o in enumerate(outs)) / n_lay
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += loss.item(); m += 1
        if ep % 5 == 0 or ep == a.epochs:
            print(f"  epoch {ep}  loss {tot/m:.4f}", flush=True)

    # SID -> 物品；碰撞时把权重均分，避免碰撞多的 SID 被高估
    key_of = codes[:, 0].astype(np.int64)
    for l in range(1, n_lay):
        key_of = key_of * (n_code + 1) + codes[:, l]
    sid2items = defaultdict(list)
    for i, k in enumerate(key_of):
        sid2items[k].append(i)

    print(f"\n联合 top-{a.topk} 生成（每层保留 {a.beam_m} 个码字，枚举 {a.beam_m**3:,} 组合）…")
    keys = sorted(hist.keys())
    cnt = np.zeros(len(item_ids))
    model.eval()
    with torch.no_grad():
        for i in range(0, len(keys), a.batch):
            ks = keys[i:i + a.batch]
            (s,) = pack(ks, False)
            h = model.encode(s)[:, -1]
            lps = [F.log_softmax(head(h).float(), -1) for head in model.heads]
            tops = [lp.topk(a.beam_m, -1) for lp in lps]
            for r in range(len(ks)):
                # 三层独立 -> 联合 logp = 三者之和，精确枚举 m^3
                v0, i0 = tops[0].values[r], tops[0].indices[r]
                v1, i1 = tops[1].values[r], tops[1].indices[r]
                v2, i2 = tops[2].values[r], tops[2].indices[r]
                j = (v0[:, None, None] + v1[None, :, None] + v2[None, None, :]).reshape(-1)
                order = torch.argsort(j, descending=True)
                got = 0
                for oi in order.tolist():
                    c2 = oi % a.beam_m
                    c1 = (oi // a.beam_m) % a.beam_m
                    c0 = oi // (a.beam_m * a.beam_m)
                    kk = ((int(i0[c0]) + 1) * (n_code + 1) + int(i1[c1]) + 1) \
                         * (n_code + 1) + int(i2[c2]) + 1
                    its = sid2items.get(kk)
                    if not its:
                        continue
                    w = 1.0 / len(its)          # 碰撞时均分
                    for it in its:
                        cnt[it] += w
                    got += 1
                    if got >= a.topk:
                        break

    # 对齐三个分布
    r = rnd.groupby("video_id")["is_click"].agg(["sum", "count"])
    r = r[r["count"] >= a.min_rand]
    r["appeal"] = r["sum"] / r["count"]
    exp = std.groupby("video_id").size().rename("n_exp")
    mdl = pd.Series(cnt, index=item_ids, name="n_model")
    d = r.join(exp, how="inner").join(mdl, how="inner").fillna(0)
    print(f"可比物品 {len(d):,}   模型总曝光 {d['n_model'].sum():,.0f}")

    s_log = spearmanr(d["n_model"], d["n_exp"]).correlation
    s_app = spearmanr(d["n_model"], d["appeal"]).correlation
    base = spearmanr(d["n_exp"], d["appeal"]).correlation
    print(f"\n=== ① 模型输出分布像谁 ===")
    print(f"  corr(模型, 日志曝光)   {s_log:+.3f}")
    print(f"  corr(模型, 无偏吸引力) {s_app:+.3f}")
    print(f"  参照 corr(日志, 吸引力) {base:+.3f}")
    if s_app > base:
        v1 = "模型比日志更接近吸引力（自带去偏）"
    elif s_log > s_app:
        v1 = "继承闭环：更像日志而非吸引力"
    else:
        v1 = "两者接近，无明显倾向"
    print(f"  -> {v1}")

    print(f"\n=== ② 集中度：是「挖掘长尾」还是「只是更分散」===")
    print(f"{'分布':<16}{'Gini':>9}{'top10%份额':>12}{'有效物品数':>12}")
    for name, w in [("日志曝光", d["n_exp"].values), ("模型输出", d["n_model"].values),
                    ("吸引力(参照)", d["appeal"].values)]:
        g, t10, eff = concentration(w)
        print(f"{name:<16}{g:>9.3f}{t10:>11.1%}{eff:>12,.0f}")

    print(f"\n=== ③ 被埋没物品 ===")
    d["q_appeal"] = pd.qcut(d["appeal"].rank(method="first"), 4, labels=False)
    d["q_share"] = pd.qcut(d["n_exp"].rank(method="first"), 4, labels=False)
    buried = d[(d.q_appeal == 3) & (d.q_share <= 1)]
    sh_log = buried["n_exp"].sum() / d["n_exp"].sum()
    sh_mdl = buried["n_model"].sum() / max(d["n_model"].sum(), 1e-9)
    # 均匀分配下这批物品应得的份额——用来判断"提升"是否只是分散化的副产品
    sh_unif = len(buried) / len(d)
    print(f"  被埋没物品 {len(buried):,} 个（占 {sh_unif:.1%}）")
    print(f"  日志份额 {sh_log:.2%}   模型份额 {sh_mdl:.2%}   均匀分配应得 {sh_unif:.2%}")
    if sh_mdl <= sh_log * 1.2:
        v3 = "模型也把它们埋掉了"
    elif sh_mdl <= sh_unif:
        v3 = "模型份额高于日志，但仍低于均匀分配 —— 提升更像分散化副产品，不是主动挖掘"
    else:
        v3 = "模型份额超过均匀分配 —— 存在主动挖掘"
    print(f"  -> {v3}")

    gm = concentration(d["n_model"].values); gl = concentration(d["n_exp"].values)
    out = {"corr_model_log": float(s_log), "corr_model_appeal": float(s_app),
           "corr_log_appeal": float(base), "verdict_corr": v1,
           "gini_model": gm[0], "gini_log": gl[0],
           "top10_model": gm[1], "top10_log": gl[1],
           "eff_items_model": gm[2], "eff_items_log": gl[2],
           "buried_share_log": float(sh_log), "buried_share_model": float(sh_mdl),
           "buried_share_uniform": float(sh_unif), "verdict_buried": v3,
           "n_buried": int(len(buried)), "n_items": int(len(d)),
           "note": "模型三头因子化，非自回归；与 OneRec 的 AR-SID 生成有差异"}
    fp = os.path.join(HERE, f"results/loop_probe2_{a.dataset}.json")
    with open(fp, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n已写入 {fp}")


if __name__ == "__main__":
    main()
