#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python_bin="${SKINGUARD_PYTHON:-}"
if [[ -z "$python_bin" ]]; then
  if [[ -x .venv/bin/python ]]; then python_bin=.venv/bin/python
  elif [[ -x .venv/Scripts/python.exe ]]; then python_bin=.venv/Scripts/python.exe
  elif [[ -x /mnt/e/anaconda/envs/medsam2/python.exe ]]; then python_bin=/mnt/e/anaconda/envs/medsam2/python.exe
  elif [[ -x /home/lijm2024/miniconda3/envs/unix/bin/python ]]; then python_bin=/home/lijm2024/miniconda3/envs/unix/bin/python
  else python_bin=python3; fi
fi
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS="${SKINGUARD_BLAS_THREADS:-2}"
"$python_bin" -c 'import fastapi, uvicorn, PIL' || {
  printf '%s\n' '请在项目虚拟环境安装 requirements.lock，或用 SKINGUARD_PYTHON 选择已有 Python。' >&2
  exit 1
}
"$python_bin" -m skinguard.worker --root "${SKINGUARD_STATE:-.runtime}" &
worker_pid=$!
trap 'kill "$worker_pid" 2>/dev/null || true' EXIT
if [[ "${SKINGUARD_OPEN_BROWSER:-1}" == "1" ]] && command -v xdg-open >/dev/null && [[ -n "${DISPLAY:-}" ]]; then
  (sleep 1; xdg-open http://127.0.0.1:8765 >/dev/null 2>&1 || true) &
fi
"$python_bin" -m uvicorn skinguard.api:factory --factory --host 127.0.0.1 --port 8765
