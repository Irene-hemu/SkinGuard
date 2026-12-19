#!/usr/bin/env bash
set -eu
umask 077
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
run_qwen(){
    CUDA_VISIBLE_DEVICES="$1" ~/miniconda3/envs/vlm/bin/python scripts/v6_p0_qwen.py "$2" "$3" "$4"
}
dir=.runtime/$(python scripts/v6_p0_track.py)
run_qwen 1 1 0 1 > "$dir/check.log" 2>&1
grep 'hits 80' "$dir/check.log" || run_qwen 1 1 0 1
python - "$dir" <<'PY'
import json,pathlib
import sys
d=pathlib.Path(sys.argv[1])
rows=[r for r in json.loads((d/'inputs.json').read_text()) if r['pilot']]
assert len(rows)==20
for r in rows:
    for arm in 'VL':
        for rev in (0,1):
            a=json.loads((d/'receipts'/f"{r['fold']}_{r['id']}_{arm}{rev}.json").read_text())
            assert a['d']==(a['a']-a['b'])*(1 if rev else -1)
PY
gpus=(1 2 4)
pids=()
for i in 0 1 2; do
    run_qwen "${gpus[$i]}" 0 "$i" 3 > "$dir/gpu$i.log" 2>&1 &
    pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
