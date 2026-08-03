"""诊断：加大物品频次过滤，能否在保住长序列的同时让物品 embedding 可学。"""
import pandas as pd

D = "data/KuaiRand-1K/data/"
s = pd.concat([pd.read_csv(D + f, usecols=["user_id", "video_id"]) for f in
               ["log_standard_4_08_to_4_21_1k.csv", "log_standard_4_22_to_5_08_1k.csv"]])
vc = s.video_id.value_counts()
tot, nu = len(s), s.user_id.nunique()
print(f"总交互 {tot:,}   物品 {len(vc):,}   用户 {nu}\n")
print(f"{'freq>=':>8}{'物品数':>12}{'保留交互':>14}{'占比':>8}{'每物品':>9}{'每用户序列':>12}")
for f in (5, 20, 50, 100, 200, 500, 1000):
    keep = vc[vc >= f]
    n = int(keep.sum())
    if len(keep) == 0:
        continue
    print(f"{f:>8}{len(keep):>12,}{n:>14,}{n/tot*100:>7.1f}%{n/len(keep):>9.0f}{n/nu:>12,.0f}")
