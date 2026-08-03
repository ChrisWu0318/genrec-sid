#!/bin/bash
# 收尾：等码本扫描真正结束（连 python 一起等），补齐缺口，再补 seed。
# 之前的竞态：run_seeds 的等待循环里 codebook 还没启动，第二个 while 立刻通过。
cd "$(dirname "$0")"
export PATH=/root/miniconda3/bin:$PATH
ulimit -n 65536 2>/dev/null || true

idle() {  # 等到没有任何训练/建SID进程 且 显存释放
  A="genrec_sid.py --""arch"; B="build_""sid.py"; C="run_""codebook.sh"
  while pgrep -f "$A" >/dev/null || pgrep -f "$B" >/dev/null || pgrep -f "$C" >/dev/null; do
    sleep 30
  done
  for i in $(seq 40); do
    M=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    [ "$M" -lt 3000 ] && return 0
    sleep 10
  done
}

idle
echo "=== 收尾开始 $(date +%H:%M) ==="

# ① 补码本扫描的缺口
for CFG in "64 3" "256 3" "1024 3" "4096 3" "1024 2" "1024 4"; do
  set -- $CFG; C=$1; L=$2; F="data/sid_c${C}_l${L}.npz"
  [ -f "$F" ] || { echo "跳过 c=$C l=$L（SID 未生成）"; continue; }
  for S in 0 1; do
    R="results/cb_c${C}_l${L}_s${S}.json"
    [ -f "$R" ] && continue
    echo "--- 补 c=$C l=$L seed=$S $(date +%H:%M:%S) ---"
    python -u genrec_sid.py --arch mamba2 --maxlen 2048 --seed $S --amp \
      --epochs 40 --batch 16 --workers 4 --sid "$F" 2>&1 | tail -2
    mv "results/sidgen_mamba2_L2048_s${S}.json" "$R" 2>/dev/null
  done
done

# ② 补 seed 2/3/4（架构 x 长度）
for S in 2 3 4; do
 for L in 512 2048 8192; do
  for A in mamba2 transformer mamba; do
    f="results/sidgen_${A}_L${L}_s${S}.json"
    [ -f "$f" ] && continue
    echo "--- $A L=$L seed=$S $(date +%H:%M:%S) ---"
    python -u genrec_sid.py --arch $A --maxlen $L --seed $S --amp \
      --epochs 40 --batch 16 --workers 4 2>&1 | tail -2
  done
 done
done
echo "=== 收尾完成 $(date +%H:%M) ==="
