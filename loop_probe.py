"""方向① 第一枪：反馈闭环真的存在吗，逃出去有多少收益。

## 问题

生成式推荐在推荐系统自己产生的日志上训练，学到的是「现有推荐系统已经会推什么」。
它结构上发现不了系统从未曝光过的东西——训得越好，闭环锁得越紧。
OneRec-V2 全量实验中冷启动视频曝光暴跌 44.7%，正是这个闭环的症状。

`is_rand` 的均匀随机曝光是唯一不受推荐系统影响的观测，也是唯一的出口。

## 先证伪什么

在建任何模型之前，先问数据本身：

1. **闭环存在吗**：推荐系统的曝光分配，与物品的「无偏真实吸引力」（随机曝光下的 CTR）
   偏离多少？若曝光已经正比于吸引力，就没有闭环可逃。
2. **有多少收益**：把曝光按真实吸引力重新分配，点击总量能涨多少？
   这是逃出闭环的**收益上界**。若上界很小，方向作废。
3. **被埋没的物品有多少**：高吸引力但低曝光的物品，占多大比例、贡献多少潜在点击。

## 判据（先写死）

- 曝光份额与真实吸引力的 Spearman 相关 > 0.7  -> 分配已接近最优，方向作废
- 重分配的点击提升上界 < 10%                   -> 收益空间太小，方向作废
- 被埋没物品（吸引力前 25% 且曝光后 50%）< 5%   -> 没什么可挖，方向作废
"""
import argparse, json, os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = {"pure": ("KuaiRand-Pure",
                  ["log_standard_4_08_to_4_21_pure.csv", "log_standard_4_22_to_5_08_pure.csv"],
                  "log_random_4_22_to_5_08_pure.csv"),
         "1k": ("KuaiRand-1K",
                ["log_standard_4_08_to_4_21_1k.csv", "log_standard_4_22_to_5_08_1k.csv"],
                "log_random_4_22_to_5_08_1k.csv")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="pure")
    ap.add_argument("--min_rand", type=int, default=30, help="估计吸引力所需的最小随机曝光数")
    a = ap.parse_args()

    sub, std_f, rnd_f = FILES[a.dataset]
    root = os.path.join(HERE, "data", sub, "data")
    cols = ["user_id", "video_id", "is_click"]
    std = pd.concat([pd.read_csv(os.path.join(root, f), usecols=cols) for f in std_f],
                    ignore_index=True)
    rnd = pd.read_csv(os.path.join(root, rnd_f), usecols=cols)

    exp = std.groupby("video_id").size().rename("n_exp")
    r = rnd.groupby("video_id")["is_click"].agg(["sum", "count"])
    r = r[r["count"] >= a.min_rand]
    r["appeal"] = r["sum"] / r["count"]                 # 无偏真实吸引力
    d = r.join(exp, how="inner").fillna({"n_exp": 0})
    d["share"] = d["n_exp"] / d["n_exp"].sum()
    print(f"[{a.dataset}] 标准日志 {len(std):,}  随机日志 {len(rnd):,}")
    print(f"可估吸引力的物品 {len(d):,}（随机曝光 >= {a.min_rand} 次），"
          f"覆盖标准日志曝光 {d['n_exp'].sum()/len(std):.1%}\n")

    # ① 曝光分配 vs 真实吸引力
    rho = spearmanr(d["share"], d["appeal"]).correlation
    pear = np.corrcoef(d["share"], d["appeal"])[0, 1]
    print("=== 判据① 曝光分配是否已正比于吸引力 ===")
    print(f"  Spearman 相关 {rho:+.3f}   Pearson {pear:+.3f}")
    print(f"  -> {'分配已接近最优，闭环无可逃' if rho > 0.7 else '曝光与真实吸引力显著脱节，闭环存在'}")

    # ② 重分配的收益上界：把总曝光量按吸引力排序贪心分配
    tot_exp = d["n_exp"].sum()
    cur_clicks = (d["n_exp"] * d["appeal"]).sum()        # 当前分配下的期望点击（用无偏吸引力算）
    o = d.sort_values("appeal", ascending=False)
    cap = d["n_exp"].max()                              # 单物品曝光上限，用现实中出现过的最大值
    alloc, left = [], tot_exp
    for ap_ in o["appeal"].values:
        take = min(cap, left)
        alloc.append(take); left -= take
        if left <= 0:
            break
    alloc = np.array(alloc + [0] * (len(o) - len(alloc)))
    best_clicks = (alloc * o["appeal"].values).sum()
    print(f"\n=== 判据② 重分配的收益上界 ===")
    print(f"  当前分配期望点击   {cur_clicks:>12,.0f}")
    print(f"  按吸引力贪心分配   {best_clicks:>12,.0f}   （单物品上限 {cap:,}，与现实持平）")
    gain = best_clicks / cur_clicks - 1
    print(f"  提升上界           {gain:>12.1%}")
    print(f"  -> {'收益空间太小，方向作废' if gain < 0.10 else '有可观的重分配空间'}")

    # ③ 被埋没的物品
    d["q_appeal"] = pd.qcut(d["appeal"].rank(method="first"), 4, labels=False)
    d["q_share"] = pd.qcut(d["share"].rank(method="first"), 4, labels=False)
    buried = d[(d.q_appeal == 3) & (d.q_share <= 1)]
    over = d[(d.q_appeal == 0) & (d.q_share >= 2)]
    print(f"\n=== 判据③ 被埋没 / 被高估的物品 ===")
    print(f"  被埋没（吸引力前25% 且 曝光后50%）  {len(buried):>6,} 个"
          f"  = {len(buried)/len(d):.1%}   平均吸引力 {buried['appeal'].mean():.3f}"
          f"  仅占曝光 {buried['share'].sum():.1%}")
    print(f"  被高估（吸引力后25% 且 曝光前50%）  {len(over):>6,} 个"
          f"  = {len(over)/len(d):.1%}   平均吸引力 {over['appeal'].mean():.3f}"
          f"  却占曝光 {over['share'].sum():.1%}")

    # 曝光四分位上的吸引力阶梯——闭环的直观体现
    print(f"\n  曝光四分位 → 平均吸引力：")
    for q in range(4):
        s = d[d.q_share == q]
        print(f"    Q{q+1}（曝光{'最低' if q==0 else '最高' if q==3 else '中'}）"
              f"  n={len(s):>5,}  平均吸引力 {s['appeal'].mean():.4f}"
              f"  占曝光 {s['share'].sum():>6.1%}")

    ok = (rho <= 0.7) and (gain >= 0.10) and (len(buried)/len(d) >= 0.05)
    print(f"\n=== 结论 ===")
    print("  三条判据全过 —— 闭环存在且有可观收益空间，方向① 成立" if ok
          else "  未通过，方向① 需重新考虑")

    out = {"dataset": a.dataset, "n_items": int(len(d)), "spearman": float(rho),
           "pearson": float(pear), "gain_upper_bound": float(gain),
           "buried_frac": float(len(buried)/len(d)),
           "buried_exposure_share": float(buried["share"].sum()),
           "over_frac": float(len(over)/len(d)),
           "over_exposure_share": float(over["share"].sum()), "verdict": bool(ok)}
    fp = os.path.join(HERE, f"results/loop_probe_{a.dataset}.json")
    with open(fp, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n已写入 {fp}")


if __name__ == "__main__":
    main()
