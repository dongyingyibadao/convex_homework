#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
python_bin="${PYTHON310:-python3.10}"
venv="$root/.runtime/venv"
"$python_bin" -m venv "$venv"
"$venv/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cu128 'torch==2.10.0+cu128'
"$venv/bin/python" -m pip install 'numpy==1.26.4' 'triton==3.6.0'
"$venv/bin/python" "$root/runtime/build.py" --output-dir "$root/.runtime/fa3"
"$venv/bin/python" -c 'import sys,torch; sys.path.insert(0,sys.argv[1]); import flash_attn3; print(torch.__version__,flash_attn3.__file__)' "$root/.runtime/fa3/vendor"
