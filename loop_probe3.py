"""方向① 第三枪：用随机曝光数据做干预，能否把闭环打开。

## 前两枪确立的事实

- 闭环存在：曝光分配 vs 无偏吸引力 Spearman 仅 +0.407，重分配上界 +84.1%
- 模型在放大它：输出比日志更集中（Gini 0.850 vs 0.714，有效物品数 −43%），
  且离真实吸引力更远（corr 0.170 vs 日志的 0.407）

## 这一枪的干预

主损失照旧（在有偏的标准日志上做 next-item 预测），
额外加一个**无偏辅助损失**：在随机曝光的候选集上做 listwise 排序，
把用户实际点击的物品排到前面。随机曝光是均匀分配的，所以这个监督信号不含曝光偏差。

    loss = CE_next_item(标准日志)  +  alpha * ListwiseCE(随机曝光候选集)

**防泄漏**：随机曝光日志按用户 50/50 切分，一半参与辅助损失训练，
另一半只用于评测。评测集从未被训练看到。

## 判据（先写死）

对 alpha in {0, 0.1, 0.5, 1.0} 各训一遍，看：

1. **无偏 user_AUC**（在留出用户上）—— 干预是否损害准确率
2. **集中度**（Gini / 有效物品数）—— 干预是否打开了闭环
3. **被埋没物品份额** —— 是否真的把高吸引力低曝光的物品捞出来

若存在某个 alpha 使得 user_AUC 不降（或上升）且有效物品数显著上升
    -> 干预有效，方向① 有实用价值
若准确率与多样性只能二选一
    -> 存在权衡，需刻画权衡曲线（这本身也是有用的结论）
若两者都不动
    -> 干预无效
"""
import argparse, json, os, sys, time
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
    w = np.asarray(w, dtype=float); w = w[w >= 0]
    s = w.sum()
    if s <= 0:
        return float("nan"), float("nan"), float("nan")
    p = w / s
    x = np.sort(p); n = len(x)
    gini = float((2 * np.arange(1, n + 1) - n - 1).dot(x) / n)
    top10 = float(np.sort(p)[::-1][:max(1, n // 10)].sum())
    nz = p[p > 0]
    return gini, top10, float(np.exp(-(nz * np.log(nz)).sum()))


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
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.1, 0.5, 1.0])
    ap.add_argument("--beam_m", type=int, default=12)
    ap.add_argument("--topc", type=int, default=64, help="每用户取的联合组合数")
    ap.add_argument("--min_rand", type=int, default=30)
    ap.add_argument("--min_hist", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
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
    i2row = {v: i for i, v in enumerate(item_ids)}
    std["row"] = std.video_id.map(i2row)
    std = std.dropna(subset=["row"]); std["row"] = std.row.astype(np.int64)
    rnd["row"] = rnd.video_id.map(i2row)
    rnd = rnd.dropna(subset=["row"]); rnd["row"] = rnd.row.astype(np.int64)

    hist = {u: codes[g.row.values] for u, g in std.groupby("user_id", sort=False)
            if len(g) >= a.min_hist}
    keys = sorted(hist.keys())

    # 随机曝光按用户 50/50 切：一半进辅助损失，一半只做评测
    rng = np.random.RandomState(20260804)
    aux_u, eval_u = {}, {}
    for u, g in rnd.groupby("user_id", sort=False):
        if u not in hist or len(g) < 10 or not (0 < g.is_click.sum() < len(g)):
            continue
        pack = (codes[g.row.values], g.is_click.values.astype(np.float32))
        (aux_u if rng.rand() < 0.5 else eval_u)[u] = pack
    print(f"[{a.dataset}] 用户 {len(keys):,}  辅助损失用户 {len(aux_u):,}  "
          f"评测用户 {len(eval_u):,}（互不重叠）")

    L = a.maxlen
    def pack_hist(ks, with_tgt):
        ps = np.zeros((len(ks), L, n_lay), np.int64)
        pt = np.zeros((len(ks), L, n_lay), np.int64) if with_tgt else None
        for r, k in enumerate(ks):
            c = hist[k][-(L + 1):] if with_tgt else hist[k]
            s = c[:-1] if with_tgt else c
            n = min(len(s), L)
            ps[r, -n:] = s[-n:]
            if with_tgt:
                pt[r, -n:] = c[1:][-n:]
        r_ = [torch.from_numpy(ps).to(dev)]
        if with_tgt:
            r_.append(torch.from_numpy(pt).to(dev))
        return r_

    def cand_score(model, h_row, cand):
        """给候选集打分：三层 log-softmax 相加。h_row:(d,) cand:(C,L)"""
        s = 0
        for l in range(n_lay):
            lp = F.log_softmax(model.heads[l](h_row).float(), -1)
            s = s + lp[torch.from_numpy(cand[:, l] - 1).to(dev)]
        return s

    # SID -> 物品（用于统计输出分布）
    key_of = codes[:, 0].astype(np.int64)
    for l in range(1, n_lay):
        key_of = key_of * (n_code + 1) + codes[:, l]
    uniq_key = np.unique(key_of)
    key_pos = {k: i for i, k in enumerate(uniq_key)}
    bucket = defaultdict(list)
    for i, k in enumerate(key_of):
        bucket[key_pos[k]].append(i)
    bucket = {k: np.array(v) for k, v in bucket.items()}

    # 评测用的真值
    r_ = rnd.groupby("video_id")["is_click"].agg(["sum", "count"])
    r_ = r_[r_["count"] >= a.min_rand]
    r_["appeal"] = r_["sum"] / r_["count"]
    exp = std.groupby("video_id").size().rename("n_exp")

    results = []
    for alpha in a.alphas:
        torch.manual_seed(a.seed); np.random.seed(a.seed)
        model = SIDGen(n_code, n_lay, a.arch, a.d, 2, L, a.d_state).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        aux_keys = sorted(aux_u.keys())
        t0 = time.time()
        for ep in range(1, a.epochs + 1):
            model.train(); kk = list(keys); np.random.shuffle(kk)
            tot = m = 0
            for i in range(0, len(kk) - a.batch, a.batch):
                bs = kk[i:i + a.batch]
                s, t = pack_hist(bs, True)
                with torch.autocast("cuda", torch.bfloat16, enabled=(a.amp and dev == "cuda")):
                    outs = model(s)
                    msk = t[:, :, 0] != 0
                    loss = sum(F.cross_entropy(o[msk], t[:, :, l][msk] - 1)
                               for l, o in enumerate(outs)) / n_lay
                if alpha > 0:
                    ab = [k for k in np.random.choice(aux_keys, min(8, len(aux_keys)),
                                                      replace=False)]
                    (sa,) = pack_hist(ab, False)
                    ha = model.encode(sa)[:, -1]
                    al = 0.0
                    for r, u in enumerate(ab):
                        cand, lab = aux_u[u]
                        sc = cand_score(model, ha[r], cand)
                        pos = torch.from_numpy(lab).to(dev)
                        # listwise：候选集内 softmax，正例的概率质量最大化
                        al = al - (F.log_softmax(sc, -1) * pos).sum() / pos.sum().clamp(min=1)
                    loss = loss + alpha * al / len(ab)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                tot += float(loss); m += 1
            if ep % 5 == 0 or ep == a.epochs:
                print(f"  [alpha={alpha}] epoch {ep}  loss {tot/m:.4f}", flush=True)

        # ---- 评测：无偏 user_AUC（留出用户）----
        from sklearn.metrics import roc_auc_score
        model.eval(); aucs = []
        with torch.no_grad():
            eu = sorted(eval_u.keys())
            for i in range(0, len(eu), a.batch):
                bs = eu[i:i + a.batch]
                (s,) = pack_hist(bs, False)
                h = model.encode(s)[:, -1]
                for r, u in enumerate(bs):
                    cand, lab = eval_u[u]
                    sc = cand_score(model, h[r], cand).cpu().numpy()
                    aucs.append(roc_auc_score(lab, sc))
        auc = float(np.mean(aucs))

        # ---- 输出分布（向量化的联合 top-K）----
        cnt = np.zeros(len(item_ids))
        with torch.no_grad():
            for i in range(0, len(keys), a.batch):
                bs = keys[i:i + a.batch]
                (s,) = pack_hist(bs, False)
                h = model.encode(s)[:, -1]
                tv, ti = [], []
                for l in range(n_lay):
                    v, idx = F.log_softmax(model.heads[l](h).float(), -1).topk(a.beam_m, -1)
                    tv.append(v); ti.append(idx)
                j = (tv[0][:, :, None, None] + tv[1][:, None, :, None]
                     + tv[2][:, None, None, :]).reshape(len(bs), -1)
                sel = j.topk(min(a.topc, j.shape[1]), -1).indices.cpu().numpy()
                I0 = ti[0].cpu().numpy(); I1 = ti[1].cpu().numpy(); I2 = ti[2].cpu().numpy()
                m2 = a.beam_m * a.beam_m
                c0 = I0[np.arange(len(bs))[:, None], sel // m2]
                c1 = I1[np.arange(len(bs))[:, None], (sel // a.beam_m) % a.beam_m]
                c2 = I2[np.arange(len(bs))[:, None], sel % a.beam_m]
                kk2 = ((c0 + 1) * (n_code + 1) + c1 + 1) * (n_code + 1) + c2 + 1
                pos = np.searchsorted(uniq_key, kk2.ravel())
                ok = (pos < len(uniq_key)) & (uniq_key[np.minimum(pos, len(uniq_key)-1)] == kk2.ravel())
                for p in pos[ok]:
                    b = bucket[p]
                    cnt[b] += 1.0 / len(b)

        mdl = pd.Series(cnt, index=item_ids, name="n_model")
        d = r_.join(exp, how="inner").join(mdl, how="inner").fillna(0)
        g, t10, eff = concentration(d["n_model"].values)
        s_app = spearmanr(d["n_model"], d["appeal"]).correlation
        s_log = spearmanr(d["n_model"], d["n_exp"]).correlation
        d["q_appeal"] = pd.qcut(d["appeal"].rank(method="first"), 4, labels=False)
        d["q_share"] = pd.qcut(d["n_exp"].rank(method="first"), 4, labels=False)
        bur = d[(d.q_appeal == 3) & (d.q_share <= 1)]
        sh = bur["n_model"].sum() / max(d["n_model"].sum(), 1e-9)

        rec = {"alpha": alpha, "user_AUC": round(auc, 5), "gini": round(g, 4),
               "top10": round(t10, 4), "eff_items": round(eff, 1),
               "corr_appeal": round(float(s_app), 4), "corr_log": round(float(s_log), 4),
               "buried_share": round(float(sh), 5), "train_s": round(time.time() - t0, 1)}
        results.append(rec)
        print(f"  -> {json.dumps(rec, ensure_ascii=False)}\n", flush=True)

    gl = concentration(d["n_exp"].values)
    print(f"\n{'alpha':>7}{'user_AUC':>11}{'Gini':>9}{'有效物品':>10}"
          f"{'corr吸引力':>12}{'被埋没份额':>12}")
    for r in results:
        print(f"{r['alpha']:>7}{r['user_AUC']:>11.5f}{r['gini']:>9.4f}"
              f"{r['eff_items']:>10,.0f}{r['corr_appeal']:>12.4f}{r['buried_share']:>11.2%}")
    print(f"{'日志':>7}{'—':>11}{gl[0]:>9.4f}{gl[2]:>10,.0f}"
          f"{spearmanr(d['n_exp'], d['appeal']).correlation:>12.4f}"
          f"{bur['n_exp'].sum()/d['n_exp'].sum():>11.2%}")

    base = results[0]
    best = max(results[1:], key=lambda r: r["eff_items"]) if len(results) > 1 else None
    if best:
        print(f"\n=== 判据 ===")
        d_auc = best["user_AUC"] - base["user_AUC"]
        d_eff = best["eff_items"] / base["eff_items"] - 1
        print(f"  最佳 alpha={best['alpha']}：user_AUC {d_auc:+.5f}，有效物品数 {d_eff:+.1%}")
        if d_auc >= -0.002 and d_eff > 0.10:
            print("  -> 干预有效：准确率基本不降，闭环打开，方向① 有实用价值")
        elif d_eff > 0.10:
            print("  -> 存在权衡：多样性上升但准确率下降，需刻画权衡曲线")
        else:
            print("  -> 干预无效")

    fp = os.path.join(HERE, f"results/loop_probe3_{a.dataset}.json")
    with open(fp, "w") as f:
        json.dump({"config": vars(a), "results": results,
                   "log_baseline": {"gini": gl[0], "eff_items": gl[2]}}, f,
                  indent=2, ensure_ascii=False)
    print(f"\n已写入 {fp}")


if __name__ == "__main__":
    main()
