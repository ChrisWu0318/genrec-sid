"""方向③ 的第一枪：per-item 的「推荐增量」到底估不估得出来。

## 想法

现在的 SID 按【行为共现】聚类——谁看过它。
方向③ 想按【干预响应】聚类——**把它推给用户，比随机塞给用户，能多带来多少点击**。

如果两种 SID 聚出的簇结构显著不同，那「按 uplift 目标学 tokenizer」才有意义；
如果 uplift 本身估不出来（噪声淹没），整个方向就此打住，不必再往下建模型。

## 为什么能估

KuaiRand 的 `is_rand` 给了一批均匀随机曝光：

    T=1  推荐系统曝光（标准日志）    -> CTR_rec(item)
    T=0  均匀随机曝光（随机日志）    -> CTR_rand(item)
    item 的推荐增量 = CTR_rec - CTR_rand

随机曝光是均匀分配的，所以 CTR_rand 是该物品的「无偏基线吸引力」；
两者之差就是「被推荐系统精准投放所带来的增量」。

## 判据（先写死）

1. 有多少物品在两个日志里都有足够观测（各 >= MIN_OBS）？
   —— 太少则不可估，方向作废。
2. 这批物品的 uplift 分布有多宽？与 CTR 本身的相关性多高？
   —— 若 uplift 与 CTR 高度相关（|r| > 0.9），说明 uplift 没带来新信息，
      按 uplift 聚类等价于按 CTR 聚类，方向价值大打折扣。
3. uplift 的估计噪声（用 Wilson 区间近似）与其分布宽度比多少？
   —— 噪声 > 信号则不可用。
"""
import argparse, json, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = {
    "pure": ("KuaiRand-Pure", ["log_standard_4_08_to_4_21_pure.csv",
                               "log_standard_4_22_to_5_08_pure.csv"],
             "log_random_4_22_to_5_08_pure.csv"),
    "1k": ("KuaiRand-1K", ["log_standard_4_08_to_4_21_1k.csv",
                           "log_standard_4_22_to_5_08_1k.csv"],
           "log_random_4_22_to_5_08_1k.csv"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["pure", "1k"], default="pure")
    ap.add_argument("--min_obs", type=int, default=30, help="两个日志各自的最小观测数")
    ap.add_argument("--label", default="is_click")
    a = ap.parse_args()

    sub, std_f, rnd_f = FILES[a.dataset]
    root = os.path.join(HERE, "data", sub, "data")
    cols = ["user_id", "video_id", a.label]
    std = pd.concat([pd.read_csv(os.path.join(root, f), usecols=cols) for f in std_f],
                    ignore_index=True)
    rnd = pd.read_csv(os.path.join(root, rnd_f), usecols=cols)
    print(f"[{a.dataset}] 标准日志 {len(std):,}  随机日志 {len(rnd):,}  "
          f"用户 {std.user_id.nunique():,}")
    print(f"整体 CTR: 推荐曝光 {std[a.label].mean():.4f}   随机曝光 {rnd[a.label].mean():.4f}"
          f"   全局增量 {std[a.label].mean()-rnd[a.label].mean():+.4f}\n")

    g1 = std.groupby("video_id")[a.label].agg(["sum", "count"])
    g0 = rnd.groupby("video_id")[a.label].agg(["sum", "count"])
    m = g1.join(g0, lsuffix="_rec", rsuffix="_rand", how="inner")

    print(f"{'门槛':>8}{'可估物品数':>12}{'占随机日志曝光':>16}{'uplift均值':>12}{'uplift标准差':>14}")
    for th in (5, 10, 30, 50, 100):
        s = m[(m["count_rec"] >= th) & (m["count_rand"] >= th)]
        if len(s) == 0:
            continue
        up = s["sum_rec"] / s["count_rec"] - s["sum_rand"] / s["count_rand"]
        cover = s["count_rand"].sum() / len(rnd)
        print(f"{th:>8}{len(s):>12,}{cover:>15.1%}{up.mean():>12.4f}{up.std():>14.4f}")

    s = m[(m["count_rec"] >= a.min_obs) & (m["count_rand"] >= a.min_obs)]
    if len(s) < 50:
        print(f"\n可估物品仅 {len(s)} 个 —— 方向作废（数据不支持 per-item uplift）")
        return

    ctr_rec = s["sum_rec"] / s["count_rec"]
    ctr_rand = s["sum_rand"] / s["count_rand"]
    up = ctr_rec - ctr_rand

    # 估计噪声：两个二项比例之差的标准误
    se = np.sqrt(ctr_rec * (1 - ctr_rec) / s["count_rec"]
                 + ctr_rand * (1 - ctr_rand) / s["count_rand"])

    print(f"\n=== 判据（门槛 >= {a.min_obs}，{len(s):,} 个物品）===")
    print(f"  ① 可估物品数        {len(s):,}  "
          f"（占随机日志曝光 {s['count_rand'].sum()/len(rnd):.1%}）")
    r_ctr = np.corrcoef(up, ctr_rec)[0, 1]
    r_rand = np.corrcoef(up, ctr_rand)[0, 1]
    print(f"  ② uplift 与 CTR_rec 相关 {r_ctr:+.3f}   与 CTR_rand 相关 {r_rand:+.3f}")
    print(f"     -> {'uplift 基本等价于 CTR，方向价值打折' if abs(r_ctr) > 0.9 else 'uplift 带来了 CTR 之外的信息'}")
    snr = up.std() / se.mean()
    print(f"  ③ 信噪比  分布标准差 {up.std():.4f} / 平均估计误差 {se.mean():.4f} = {snr:.2f}")
    print(f"     -> {'信号淹没在噪声里' if snr < 1.5 else '信号可用'}")

    q = up.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    print(f"\n  uplift 分位数: " + "  ".join(f"p{int(k*100)}={v:+.4f}" for k, v in q.items()))
    neg = (up < 0).mean()
    print(f"  增量为负的物品占比 {neg:.1%}"
          f"（这些是「被推荐反而不如随机」的物品——如果占比可观，说明推荐系统在错配）")

    out = {"dataset": a.dataset, "min_obs": a.min_obs, "n_items": int(len(s)),
           "coverage": float(s["count_rand"].sum() / len(rnd)),
           "uplift_mean": float(up.mean()), "uplift_std": float(up.std()),
           "corr_with_ctr_rec": float(r_ctr), "corr_with_ctr_rand": float(r_rand),
           "mean_se": float(se.mean()), "snr": float(snr),
           "frac_negative": float(neg)}
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    fp = os.path.join(HERE, f"results/uplift_probe_{a.dataset}.json")
    with open(fp, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n已写入 {fp}")


if __name__ == "__main__":
    main()
