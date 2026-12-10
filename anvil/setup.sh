#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"

venv="$root/.runtime/anvil-venv"
if [[ -n "${ANVIL_PYTHON:-}" ]]; then
    python_bin="$ANVIL_PYTHON"
else
    "${PYTHON312:-python3.12}" -m venv "$venv"
    python_bin="$venv/bin/python"
    "$python_bin" -m pip install --index-url https://download.pytorch.org/whl/cu128 'torch==2.10.0+cu128'
    "$python_bin" -m pip install -r anvil/requirements.txt
fi

"$python_bin" -B -c '
import sys
import huggingface_hub, numpy, tiktoken, torch, triton
if sys.version_info[:2] != (3, 12) or torch.__version__ != "2.10.0+cu128":
    raise SystemExit("Use Linux Python 3.12 and torch==2.10.0+cu128.")
'
source_dir="$("$python_bin" -B -m anvil.prepare)"
"$python_bin" -B -c '
import sys
sys.path.insert(0, sys.argv[1])
from exact_match import SlotIndex, StreamIndex
print("Verified run-833 source and imported its retrieval extension.")
' "$source_dir"
