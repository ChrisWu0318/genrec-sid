#!/bin/bash
# 补 seed：当前 seed 标准差(±0.001~0.005)大于架构间差距，1-2 个 seed 分辨不出。
# 按 std≈0.003 估算，每臂 5 个 seed 可分辨 0.005 的差距。单个配置仅 1-5 分钟。
cd "$(dirname "$0")"
export PATH=/root/miniconda3/bin:$PATH
ulimit -n 65536 2>/dev/null || true
for P in "run_""sidgen.sh" "run_""codebook.sh"; do
  while pgrep -f "$P" >/dev/null; do sleep 60; done
done
echo "=== 补 seed 开始 $(date +%H:%M) ==="
for S in 2 3 4; do
 for L in 512 2048 8192; do
  for A in mamba2 transformer mamba; do
    f="results/sidgen_${A}_L${L}_s${S}.json"
    [ -f "$f" ] && continue
    echo "=== $A L=$L seed=$S $(date +%H:%M:%S) ==="
    python -u genrec_sid.py --arch $A --maxlen $L --seed $S --amp \
      --epochs 40 --batch 16 --workers 4 2>&1 | tail -2
  done
 done
done
echo "=== 补 seed 完成 $(date +%H:%M) ==="
