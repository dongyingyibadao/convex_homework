#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
if [[ $# -lt 1 ]]; then
    echo "Usage: bash speedrun/run.sh run-501 [launcher options]" >&2
    exit 2
fi
run_id="$1"
shift
python_bin="${SPEEDRUN_PYTHON:-$root/.runtime/speedrun-venv/bin/python}"
"$python_bin" "$root/speedrun/prepare.py"
cuda_options=()
toolkit="${SPEEDRUN_CUDA_HOME:-}"
if [[ -z "$toolkit" && -x /usr/local/cuda-12.4/bin/nvcc ]]; then toolkit=/usr/local/cuda-12.4; fi
if [[ -n "$toolkit" ]]; then cuda_options=(--cuda-home "$toolkit"); fi
exec env -u PYTHONPATH PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    PYTHON_EXEC="$python_bin" "$python_bin" -B "$root/.runtime/speedrun-source/launch.py" \
    --out "$root/local-output/$run_id" --run-id "$run_id" --seed 42 --steps 3480 --eval-start 3455 \
    --extension-cache "$root/.runtime/speedrun-aot" "${cuda_options[@]}" \
    --no-preload-ram --no-save-if-unqualified "$@"
