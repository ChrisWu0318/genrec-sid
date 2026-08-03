#!/bin/bash
# 码本扫描：SID 的信息瓶颈曲线。
# 大家都是拍个 8192x3 就用，没人做过「码本大小/层数 -> 碰撞率 -> 推荐质量」的曲线。
# 长度固定在 2048（前一轮扫描里最优的一档），只变 SID 配置。
cd "$(dirname "$0")"
export PATH=/root/miniconda3/bin:$PATH
ulimit -n 65536 2>/dev/null || true
A="run_""sidgen.sh"
while pgrep -f "$A" >/dev/null; do sleep 60; done      # 等架构扫描让出 GPU
echo "=== 码本扫描开始 $(date +%H:%M) ==="
for CFG in "64 3" "256 3" "1024 3" "4096 3" "1024 2" "1024 4"; do
  set -- $CFG; C=$1; L=$2
  F="data/sid_c${C}_l${L}.npz"
  if [ ! -f "$F" ]; then
    echo "--- 造 SID codebook=$C layers=$L $(date +%H:%M:%S) ---"
    python -u build_sid.py --codebook $C --layers $L --out "$F" 2>&1 | grep -E "唯一 SID|残差能量|已写入"
  fi
  for S in 0 1; do
    R="results/cb_c${C}_l${L}_s${S}.json"
    [ -f "$R" ] && { echo "have $R"; continue; }
    echo "--- 训练 c=$C l=$L seed=$S $(date +%H:%M:%S) ---"
    python -u genrec_sid.py --arch mamba2 --maxlen 2048 --seed $S --amp \
      --epochs 40 --batch 16 --workers 4 --sid "$F" 2>&1 | tail -2
    mv "results/sidgen_mamba2_L2048_s${S}.json" "$R" 2>/dev/null
  done
done
echo "=== 码本扫描完成 $(date +%H:%M) ==="
