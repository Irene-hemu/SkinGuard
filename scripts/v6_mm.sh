#!/usr/bin/env bash
# Run only from the SkinGuard checkout. All GPU calls are offline.
set -euo pipefail
umask 077
export P0_MODEL=9b PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/.runtime/mpl"
py=.runtime/env/bin/python
vlm=~/miniconda3/envs/vlm/bin/python
dir=.runtime/v6_mm
case "${1:-}" in
  prepare)
    bash scripts/replay_local.sh unittest discover -s tests -p 'test_v6_*.py'
    bash scripts/replay_local.sh scripts.v6_p0_verify
    bash scripts/replay_local.sh scripts.v6_p0_compare
    "$py" scripts/v6_mm_input.py
    "$py" scripts/v6_mm_verify.py --inputs
    "$vlm" scripts/v6_mm_images.py
    ;;
  collect) bash scripts/v6_mm_run.sh ;;
  stats) "$py" scripts/v6_mm_stats.py ;;
  audit)
    "$vlm" scripts/v6_mm_infer.py verify
    "$vlm" scripts/v6_mm_resources.py
    "$py" scripts/v6_mm_verify.py
    ;;
  explain) "$py" scripts/v6_mm_notes.py
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}" "$vlm" scripts/v6_mm_infer.py explain
    "$py" scripts/v6_mm_notes.py --audit ;;
  repeat)
    sha256sum reports/v6_mm/*.{csv,png,json} "$dir"/*.{csv,json} > "$dir"/checksums
    "$py" scripts/v6_mm_stats.py
    sha256sum -c "$dir"/checksums
    ;;
  *) echo "Choose prepare, collect, stats, audit, explain or repeat" >&2;exit 2 ;;
esac
