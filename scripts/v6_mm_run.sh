#!/usr/bin/env bash
set -euo pipefail
umask 077
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 P0_MODEL=9b
dir=.runtime/v6_mm
py=~/miniconda3/envs/vlm/bin/python
gpus=(1 2 4)
for pass in 1 2; do
    CUDA_VISIBLE_DEVICES=${gpus[0]} "$py" scripts/v6_mm_infer.py pilot > "$dir/pilot$pass.log" 2>&1
done
grep 'pilot complete 0 ' "$dir/pilot2.log"
.runtime/env/bin/python scripts/v6_mm_gate.py
pids=()
for i in "${!gpus[@]}"; do
    CUDA_VISIBLE_DEVICES=${gpus[$i]} "$py" scripts/v6_mm_infer.py full "$i" "${#gpus[@]}" > "$dir/gpu$i.log" 2>&1 &
    pids+=($!)
done
for p in "${pids[@]}"; do wait "$p";done
