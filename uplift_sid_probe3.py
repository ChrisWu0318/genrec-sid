"""方向③ 第三枪：异质 uplift（物品 × 人群的交互项）是否存在、是否被共现编码。

## 与前一枪的区别（不是续命，是换靶）

probe2 测的是**物品级边际 uplift**（这个物品平均能带来多少增量），
结论：共现向量能解释 60.5%，判据失败。

但方向③ 的原始主张是**异质 uplift**——「这个物品**对谁**增量最大」。
"哪些物品受欢迎" 与 "哪些物品对哪类人特别有效" 是两件事，probe2 打错了靶。

## 分解

把 item x segment 的 uplift 矩阵做方差分解：

    U[i,s] = mu + a_i(物品主效应) + b_s(人群主效应) + e[i,s](交互项)

**交互项 e[i,s] 才是异质 uplift**，也是方向③ 真正想让 tokenizer 学的东西。

## 三条判据（先写死）

1. **交互项存在吗**：交互方差 / 总方差。但小样本下噪声本身就会制造"交互"，
   所以必须跟**噪声零假设**比——用二项抽样方差算出"纯噪声能产生多少交互方差"。
   若 观测交互方差 <= 噪声预期，则异质性不存在，方向作废。
2. **交互项被共现编码了吗**：用共现向量预测交互残差 e[i,s]，交叉验证 R²。
   R² > 0.4 则已被捕获，方向作废。
3. **信噪比**：扣掉噪声后的真实交互方差，占总方差多少。< 10% 则收益空间太小。
"""
import argparse, json, os
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_score

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = {"pure": ("KuaiRand-Pure",
                  ["log_standard_4_08_to_4_21_pure.csv", "log_standard_4_22_to_5_08_pure.csv"],
                  "log_random_4_22_to_5_08_pure.csv")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="pure")
    ap.add_argument("--segments", type=int, default=4)
    ap.add_argument("--min_cell", type=int, default=15, help="每个 (物品,人群) 格的最小观测")
    ap.add_argument("--dim", type=int, default=64)
    a = ap.parse_args()

    sub, std_f, rnd_f = FILES[a.dataset]
    root = os.path.join(HERE, "data", sub, "data")
    cols = ["user_id", "video_id", "is_click"]
    std = pd.concat([pd.read_csv(os.path.join(root, f), usecols=cols) for f in std_f],
                    ignore_index=True)
    rnd = pd.read_csv(os.path.join(root, rnd_f), usecols=cols)

    # 人群分段：按活跃度分位（简单、可解释、与物品无关，避免循环）
    act = std.groupby("user_id").size()
    seg = pd.qcut(act.rank(method="first"), a.segments, labels=False)
    smap = dict(zip(act.index, seg))
    std["seg"] = std.user_id.map(smap)
    rnd["seg"] = rnd.user_id.map(smap)
    rnd = rnd.dropna(subset=["seg"])
    print(f"[{a.dataset}] 用户 {len(act):,} 分 {a.segments} 段，"
          f"每段 {len(act)//a.segments:,} 人  活跃度分界 "
          f"{[int(x) for x in act.quantile(np.linspace(0,1,a.segments+1)).values]}")

    k1 = std.groupby(["video_id", "seg"])["is_click"].agg(["sum", "count"])
    k0 = rnd.groupby(["video_id", "seg"])["is_click"].agg(["sum", "count"])
    m = k1.join(k0, lsuffix="_r", rsuffix="_n", how="inner")
    m = m[(m["count_r"] >= a.min_cell) & (m["count_n"] >= a.min_cell)].copy()
    m["p_r"] = m["sum_r"] / m["count_r"]
    m["p_n"] = m["sum_n"] / m["count_n"]
    m["u"] = m["p_r"] - m["p_n"]
    # 每格 uplift 估计的抽样方差（两个二项比例之差）
    m["var_noise"] = (m["p_r"] * (1 - m["p_r"]) / m["count_r"]
                      + m["p_n"] * (1 - m["p_n"]) / m["count_n"])
    m = m.reset_index()
    n_item = m.video_id.nunique()
    print(f"有效格 {len(m):,}   涉及物品 {n_item:,}   "
          f"平均每物品 {len(m)/max(n_item,1):.2f} 段\n")

    # 只保留在 >=2 个人群段上都有观测的物品，才谈得上"异质"
    cnt = m.groupby("video_id").size()
    m = m[m.video_id.isin(cnt[cnt >= 2].index)]
    print(f"至少覆盖 2 段的物品 {m.video_id.nunique():,}，对应 {len(m):,} 格")

    # 双向方差分解
    mu = m["u"].mean()
    ai = m.groupby("video_id")["u"].transform("mean") - mu
    bs = m.groupby("seg")["u"].transform("mean") - mu
    e = m["u"] - mu - ai - bs
    tot = m["u"].var()
    print(f"\n=== 方差分解（总方差 {tot:.5f}）===")
    print(f"  物品主效应 a_i   {ai.var()/tot:>7.1%}")
    print(f"  人群主效应 b_s   {bs.var()/tot:>7.1%}")
    print(f"  交互项  e[i,s]   {e.var()/tot:>7.1%}")

    # 判据①：交互项 vs 噪声零假设
    noise = m["var_noise"].mean()
    print(f"\n=== 判据① 交互项是真的还是噪声 ===")
    print(f"  观测交互方差   {e.var():.5f}")
    print(f"  噪声预期方差   {noise:.5f}   （二项抽样，每格 >= {a.min_cell} 次观测）")
    true_e = max(e.var() - noise, 0.0)
    print(f"  扣噪后真实交互 {true_e:.5f}   占总方差 {true_e/tot:.1%}")
    if e.var() <= noise * 1.1:
        print("  -> 交互项落在噪声内，**异质性不存在，方向作废**")
        verdict1 = "fail"
    else:
        print(f"  -> 交互项显著高于噪声（{e.var()/noise:.2f}x），异质性存在")
        verdict1 = "pass"

    # 判据②：共现能否预测交互残差
    items = pd.Index(std.video_id.unique())
    users = pd.Index(std.user_id.unique())
    iid = {v: i for i, v in enumerate(items)}
    uid = {u: i for i, u in enumerate(users)}
    M = sp.csr_matrix((1.0 + 2.0 * std.is_click.values,
                       (std.video_id.map(iid).values, std.user_id.map(uid).values)),
                      shape=(len(items), len(users)), dtype=np.float32)
    M.sum_duplicates()
    idf = np.log1p(len(items) / (1 + np.asarray((M > 0).sum(axis=0)).ravel()))
    E = TruncatedSVD(a.dim, random_state=0).fit_transform(M.multiply(idf[None, :]).tocsr())
    E = (E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)).astype(np.float32)

    print(f"\n=== 判据② 共现向量能预测交互残差吗（分段做，5 折 CV R²）===")
    m = m.assign(resid=e.values)
    r2s = []
    for s in sorted(m.seg.unique()):
        d = m[m.seg == s]
        rows = np.array([iid[v] for v in d.video_id])
        if len(d) < 200:
            continue
        r2 = cross_val_score(RidgeCV(alphas=np.logspace(-3, 3, 13)), E[rows],
                             d["resid"].values, cv=5, scoring="r2").mean()
        r2s.append(r2)
        print(f"  第 {int(s)} 段  n={len(d):>6,}   R² = {r2:+.4f}")
    mr2 = float(np.mean(r2s)) if r2s else float("nan")
    print(f"  平均 R² = {mr2:+.4f}  -> "
          f"{'交互项已被共现捕获，方向作废' if mr2 > 0.4 else '交互项大部分正交于共现'}")
    verdict2 = "fail" if mr2 > 0.4 else "pass"

    print(f"\n=== 结论 ===")
    if verdict1 == "pass" and verdict2 == "pass" and true_e / tot >= 0.10:
        print("  三条判据全过 —— 异质 uplift 存在、且未被共现编码，方向③ 成立")
    else:
        why = []
        if verdict1 == "fail": why.append("交互项落在噪声内")
        if verdict2 == "fail": why.append("交互项已被共现捕获")
        if true_e / tot < 0.10: why.append(f"扣噪后交互仅占 {true_e/tot:.1%}，空间太小")
        print("  未通过：" + "；".join(why))

    out = {"segments": a.segments, "min_cell": a.min_cell, "n_cells": int(len(m)),
           "n_items": int(m.video_id.nunique()), "var_total": float(tot),
           "share_item": float(ai.var()/tot), "share_seg": float(bs.var()/tot),
           "share_inter": float(e.var()/tot), "noise_var": float(noise),
           "true_inter_share": float(true_e/tot), "r2_resid": mr2,
           "verdict": verdict1 == "pass" and verdict2 == "pass" and true_e/tot >= 0.10}
    fp = os.path.join(HERE, f"results/uplift_probe3_{a.dataset}.json")
    with open(fp, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n已写入 {fp}")


if __name__ == "__main__":
    main()
