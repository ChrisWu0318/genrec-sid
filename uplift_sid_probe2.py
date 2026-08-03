"""方向③ 第二枪：uplift 相对「行为共现表示」是不是新信息。

## 为什么必须先问这个

probe1 显示 per-item uplift 可估（信噪比 3.27）。但这不够——
如果现有的**共现 SID 已经把 uplift 编码进去了**，那「按 uplift 目标学 tokenizer」
就是空转：换个目标函数，聚出来的簇还是同一批。

所以决定性的问题是：**共现向量能多大程度预测 uplift？**

    R² 高  -> uplift 是共现的函数，方向没内容，就此打住
    R² 低  -> uplift 是正交信息，按它重训 tokenizer 才有意义

## 三个对照

1. 用共现 SVD 向量预测 uplift（岭回归，交叉验证 R²）
2. 用共现向量预测 CTR_rec —— 作参照，看共现本身能解释多少「受欢迎程度」
3. 现有 SID 的簇内 uplift 方差 vs 全局方差 —— 若簇内方差几乎等于全局，
   说明同一个 SID 里混了增量截然不同的物品，量化过程把 uplift 信息丢了
"""
import argparse, json, os
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_score

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = {
    "pure": ("KuaiRand-Pure", ["log_standard_4_08_to_4_21_pure.csv",
                               "log_standard_4_22_to_5_08_pure.csv"],
             "log_random_4_22_to_5_08_pure.csv"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="pure")
    ap.add_argument("--min_obs", type=int, default=30)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--codebook", type=int, default=256)
    ap.add_argument("--layers", type=int, default=3)
    a = ap.parse_args()

    sub, std_f, rnd_f = FILES[a.dataset]
    root = os.path.join(HERE, "data", sub, "data")
    cols = ["user_id", "video_id", "is_click"]
    std = pd.concat([pd.read_csv(os.path.join(root, f), usecols=cols) for f in std_f],
                    ignore_index=True)
    rnd = pd.read_csv(os.path.join(root, rnd_f), usecols=cols)

    g1 = std.groupby("video_id")["is_click"].agg(["sum", "count"])
    g0 = rnd.groupby("video_id")["is_click"].agg(["sum", "count"])
    m = g1.join(g0, lsuffix="_rec", rsuffix="_rand", how="inner")
    m = m[(m["count_rec"] >= a.min_obs) & (m["count_rand"] >= a.min_obs)]
    m["ctr_rec"] = m["sum_rec"] / m["count_rec"]
    m["ctr_rand"] = m["sum_rand"] / m["count_rand"]
    m["uplift"] = m["ctr_rec"] - m["ctr_rand"]
    print(f"可估物品 {len(m):,}")

    # 共现向量（与 build_sid.py 同口径）
    items = pd.Index(std.video_id.unique())
    users = pd.Index(std.user_id.unique())
    iid = {v: i for i, v in enumerate(items)}
    uid = {u: i for i, u in enumerate(users)}
    M = sp.csr_matrix((1.0 + 2.0 * std.is_click.values,
                       (std.video_id.map(iid).values, std.user_id.map(uid).values)),
                      shape=(len(items), len(users)), dtype=np.float32)
    M.sum_duplicates()
    idf = np.log1p(len(items) / (1 + np.asarray((M > 0).sum(axis=0)).ravel()))
    M = M.multiply(idf[None, :]).tocsr()
    E = TruncatedSVD(a.dim, random_state=0).fit_transform(M).astype(np.float32)
    E /= (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)
    print(f"共现向量 {E.shape}")

    rows = np.array([iid[v] for v in m.index if v in iid])
    keep = np.array([v in iid for v in m.index])
    X = E[rows]
    up = m["uplift"].values[keep]
    ctr = m["ctr_rec"].values[keep]

    rg = lambda y: cross_val_score(RidgeCV(alphas=np.logspace(-3, 3, 13)), X, y,
                                   cv=5, scoring="r2").mean()
    r2_up, r2_ctr = rg(up), rg(ctr)
    print(f"\n=== 共现向量的解释力（5 折交叉验证 R²）===")
    print(f"  预测 uplift    R² = {r2_up:+.4f}")
    print(f"  预测 CTR_rec   R² = {r2_ctr:+.4f}   （参照：共现能解释多少「受欢迎程度」）")
    verdict = ("uplift 基本是共现的函数 —— 方向没内容" if r2_up > 0.6 else
               "uplift 大部分正交于共现 —— 按它重训 tokenizer 有意义")
    print(f"  -> {verdict}")

    # 现有 SID 的簇内 uplift 方差
    from build_sid import residual_kmeans
    codes, _ = residual_kmeans(E, a.layers, a.codebook, verbose=False)
    key = codes[:, 0].astype(np.int64)
    for l in range(1, a.layers):
        key = key * a.codebook + codes[:, l]
    df = pd.DataFrame({"sid": key[rows], "up": up})
    within = df.groupby("sid")["up"].var().dropna()
    grp = df.groupby("sid").size()
    multi = within[grp[within.index] >= 3]
    print(f"\n=== 现有共现 SID 的簇内 uplift 方差（{a.codebook}×{a.layers}）===")
    print(f"  全局方差       {up.var():.5f}")
    if len(multi):
        print(f"  簇内平均方差   {multi.mean():.5f}   （{len(multi):,} 个含 ≥3 物品的簇）")
        print(f"  方差解释比例   {1 - multi.mean()/up.var():.1%}"
              f"   -> {'簇几乎没区分 uplift' if 1-multi.mean()/up.var() < 0.2 else '簇部分捕获了 uplift'}")
    else:
        print("  没有含 ≥3 物品的簇，无法评估")

    # 一级码本（最粗那层）的区分度
    d1 = pd.DataFrame({"c": codes[rows, 0], "up": up})
    w1 = d1.groupby("c")["up"].var().dropna()
    n1 = d1.groupby("c").size()
    w1 = w1[n1[w1.index] >= 5]
    if len(w1):
        print(f"  仅第一层码本   簇内平均方差 {w1.mean():.5f}"
              f"   解释比例 {1 - w1.mean()/up.var():.1%}")

    out = {"n_items": int(len(up)), "r2_uplift": float(r2_up), "r2_ctr": float(r2_ctr),
           "var_global": float(up.var()),
           "var_within_sid": float(multi.mean()) if len(multi) else None,
           "explained": float(1 - multi.mean()/up.var()) if len(multi) else None}
    fp = os.path.join(HERE, f"results/uplift_probe2_{a.dataset}.json")
    with open(fp, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n已写入 {fp}")


if __name__ == "__main__":
    main()
