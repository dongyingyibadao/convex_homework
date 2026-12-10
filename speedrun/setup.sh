#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
if [[ -n "${SPEEDRUN_PYTHON:-}" ]]; then
    python_bin="$SPEEDRUN_PYTHON"
else
    venv="$root/.runtime/speedrun-venv"
    "${PYTHON310:-python3.10}" -m venv "$venv"
    python_bin="$venv/bin/python"
    "$python_bin" -m pip install --index-url https://download.pytorch.org/whl/cu128 'torch==2.10.0+cu128'
    "$python_bin" -m pip install 'numpy==1.26.4' 'triton==3.6.0' ninja 'tiktoken==0.14.0'
fi
"$python_bin" -c 'import torch,numpy,triton,tiktoken; assert torch.__version__ == "2.10.0+cu128"; print(torch.__version__,triton.__version__)'
"$python_bin" "$root/speedrun/prepare.py"
cuda_options=()
toolkit="${SPEEDRUN_CUDA_HOME:-}"
if [[ -z "$toolkit" && -x /usr/local/cuda-12.4/bin/nvcc ]]; then toolkit=/usr/local/cuda-12.4; fi
if [[ -n "$toolkit" ]]; then cuda_options=(--cuda-home "$toolkit"); fi
CUDA_VISIBLE_DEVICES='' "$python_bin" "$root/.runtime/speedrun-source/launch.py" \
    --build-extensions --extension-cache "$root/.runtime/speedrun-aot" "${cuda_options[@]}"
