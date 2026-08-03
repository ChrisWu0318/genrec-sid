#!/bin/bash
# SID 生成式推荐：三臂 × 三长度 × 两 seed。
# 码本词表把开销压下来后每轮仅 1–20 秒，全矩阵约 1 小时。
# 对照基线（平铺物品词表，genrec_next.py）：user_AUC 0.527，一轮 20.8s，2474MB。
cd "$(dirname "$0")"
export PATH=/root/miniconda3/bin:$PATH
ulimit -n 65536 2>/dev/null || true
for S in 0 1; do
 for L in 512 2048 8192; do
  for A in mamba2 transformer mamba; do
    f="results/sidgen_${A}_L${L}_s${S}.json"
    [ -f "$f" ] && { echo "have $f"; continue; }
    echo "=== $A L=$L seed=$S $(date +%H:%M:%S) ==="
    python -u genrec_sid.py --arch $A --maxlen $L --seed $S --amp \
      --epochs 40 --batch 16 --workers 4 2>&1 | tail -3
  done
 done
done
echo "=== 全部完成 $(date +%H:%M) ==="
