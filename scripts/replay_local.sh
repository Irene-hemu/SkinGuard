#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:.:.runtime/monet-deps${REPLAY_TORCH211:+:.runtime/torch211}
export MPLCONFIGDIR="$PWD/.runtime/mpl" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export http_proxy=http://127.0.0.1:27898 https_proxy=http://127.0.0.1:27898
export HTTP_PROXY="$http_proxy" HTTPS_PROXY="$http_proxy" no_proxy='' NO_PROXY=''
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"
exec .runtime/env/bin/python -m "$@"
