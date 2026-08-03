"""给 KuaiRand 物品造语义 ID（行为版）。

## 为什么必须有 SID

KuaiRand-1K：998 个用户 / 437 万物品 / 1171 万交互 = 每物品 2.7 次观测。
平铺词表下，模型要学 437 万个 embedding 而每个只被看到两三次 —— 学不会。
加大频次过滤又会把序列砍没（freq>=100 只剩 2,460 物品、序列 357）。

SID 把这个约束解开：模型只学 3 x codebook 个码本 token，长尾物品通过聚类
继承同簇表示。这正是 OneRec 用 SID 的根本原因——不是省显存，是无界长尾
catalog 下平铺词表训不动。

## 与 OneRec 的差别

OneRec：物品文本 -> Qwen3-Embedding -> 残差 K-Means
本脚本：KuaiRand 视频无文本（只有匿名 ID 与数值属性），改用
        物品-用户共现矩阵 -> TruncatedSVD -> 行为向量 -> 同样的残差 K-Means。
语义来源不同（行为 vs 内容），量化方式一致。
"""
import argparse, json, os, time
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD

HERE = os.path.dirname(os.path.abspath(__file__))
DATASETS = {
    "1k": ("KuaiRand-1K", ["log_standard_4_08_to_4_21_1k.csv",
                           "log_standard_4_22_to_5_08_1k.csv"],
           "log_random_4_22_to_5_08_1k.csv"),
    "pure": ("KuaiRand-Pure", ["log_standard_4_08_to_4_21_pure.csv",
                               "log_standard_4_22_to_5_08_pure.csv"],
             "log_random_4_22_to_5_08_pure.csv"),
}


def residual_kmeans(X, n_layers, k, seed=0, verbose=True, mppc=256):
    """残差 K-Means：逐层对残差聚类，等价于 OneRec 的 res_kmeans（faiss 版）。"""
    import faiss
    codes = np.zeros((len(X), n_layers), dtype=np.int32)
    cents = []
    res = X.astype(np.float32).copy()
    for l in range(n_layers):
        # mppc 控制训练用的点数上限（k*mppc），全量点仍参与 assign。
        # 不设的话 437 万点 x 4096 簇会跑到天亮。
        km = faiss.Kmeans(res.shape[1], k, niter=20, seed=seed + l, verbose=False,
                          max_points_per_centroid=mppc)
        km.train(res)
        _, idx = km.index.search(res, 1)
        idx = idx.ravel()
        codes[:, l] = idx
        c = km.centroids
        cents.append(c)
        res = res - c[idx]                       # 减去本层重构，下一层拟合残差
        if verbose:
            print(f"  层 {l}: 残差能量 {np.square(res).sum() / np.square(X).sum():.4f}  "
                  f"占用码字 {len(np.unique(idx)):,}/{k:,}")
    return codes, cents


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["1k", "pure"], default="1k")
    ap.add_argument("--dim", type=int, default=64, help="SVD 维度")
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--codebook", type=int, default=1024)
    ap.add_argument("--mppc", type=int, default=256, help="k-means 每簇训练点上限")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    t0 = time.time()
    sub, std_f, rnd_f = DATASETS[a.dataset]
    D = os.path.join(HERE, "data", sub, "data")
    std = pd.concat([pd.read_csv(os.path.join(D, f),
                                 usecols=["user_id", "video_id", "is_click"])
                     for f in std_f], ignore_index=True)
    rnd = pd.read_csv(os.path.join(D, rnd_f),
                      usecols=["user_id", "video_id", "is_click"])

    items = pd.Index(pd.concat([std.video_id, rnd.video_id]).unique())
    users = pd.Index(std.user_id.unique())
    iid = {v: i for i, v in enumerate(items)}
    uid = {u: i for i, u in enumerate(users)}
    print(f"物品 {len(items):,}  用户 {len(users):,}  标准日志 {len(std):,}  "
          f"随机日志 {len(rnd):,}")

    # 随机曝光的候选里有多少在标准日志里出现过——决定评测有没有意义
    seen = set(std.video_id.unique())
    cov = rnd.video_id.isin(seen).mean()
    print(f"随机曝光候选中，在标准日志出现过的占比: {cov:.1%}")

    # 物品 x 用户 共现矩阵（点击加权，未点击也算一次曝光共现）
    r = std.video_id.map(iid).values
    c = std.user_id.map(uid).values
    v = 1.0 + 2.0 * std.is_click.values                # 点击给更高权重
    M = sp.csr_matrix((v, (r, c)), shape=(len(items), len(users)), dtype=np.float32)
    M.sum_duplicates()
    # 按用户活跃度做 IDF 式降权，避免重度用户主导
    idf = np.log1p(len(items) / (1 + np.asarray((M > 0).sum(axis=0)).ravel()))
    M = M.multiply(idf[None, :]).tocsr()
    print(f"共现矩阵 {M.shape}  非零 {M.nnz:,}  ({time.time()-t0:.0f}s)")

    # SVD 结果缓存：码本扫描时只有 k-means 变，SVD 可复用（省 2 分钟/次）
    cache = os.path.join(HERE, f"data/_svd_{a.dataset}_d{a.dim}.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        E, items_c = z["E"], z["items"]
        assert len(items_c) == len(items), "缓存的物品集与当前不一致，删掉重建"
        print(f"复用 SVD 缓存 {E.shape}  ({time.time()-t0:.0f}s)")
    else:
        svd = TruncatedSVD(n_components=a.dim, random_state=0, algorithm="randomized")
        E = svd.fit_transform(M).astype(np.float32)
        E /= (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)
        np.savez(cache, E=E, items=items.values)
        print(f"SVD -> {E.shape}  解释方差 {svd.explained_variance_ratio_.sum():.3f}  "
              f"({time.time()-t0:.0f}s)")

    print(f"残差 K-Means: {a.layers} 层 x {a.codebook} 码字")
    codes, cents = residual_kmeans(E, a.layers, a.codebook, mppc=a.mppc)

    # 碰撞率：多少物品共享完全相同的 SID
    key = codes[:, 0].astype(np.int64)
    for l in range(1, a.layers):
        key = key * a.codebook + codes[:, l]
    uniq = len(np.unique(key))
    print(f"\n唯一 SID {uniq:,} / 物品 {len(items):,}  碰撞率 {1-uniq/len(items):.1%}")

    out = os.path.join(HERE, a.out or f"data/sid_{a.dataset}_c{a.codebook}_l{a.layers}.npz")
    np.savez_compressed(out, item_ids=items.values, codes=codes,
                        dim=a.dim, layers=a.layers, codebook=a.codebook)
    print(f"已写入 {out}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
