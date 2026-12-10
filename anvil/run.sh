#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"

if [[ ! "${1:-}" =~ ^run-[0-9]{3,}$ ]]; then
    echo "Usage: bash anvil/run.sh run-501 [--print-command] [launcher options]" >&2
    exit 2
fi
run_id="$1"
shift
print_command=false
if [[ "${1:-}" == --print-command ]]; then
    print_command=true
    shift
fi

python_bin="${ANVIL_PYTHON:-$root/.runtime/anvil-venv/bin/python}"
cd "$root"
python_bin="$(command -v "$python_bin")"
source_dir="$("$python_bin" -B -m anvil.prepare)"
public="${COURSE_PUBLIC_DIR:-/inspire/qb-ilm2/project/convex-and-nonlinear-optimization/public}"
published="$public/submissions/concave-pessimization/run-833"
fa3="${COURSE_FA3_DIR:-$published/fa3pkg/fa3_local}"
cuda_home="${ANVIL_CUDA_HOME:-${CUDA_HOME:-/usr/local/cuda-12.4}}"
runtime="${ANVIL_CUDA13_RUNTIME:-$published/runtime}"

command=("$python_bin" -B "$source_dir/launch.py"
    --team concave-pessimization --run-number "$((10#${run_id#run-}))"
    --output "$root/local-output/$run_id" --data-dir "$public/fineweb10B"
    --fa3-dir "$fa3" --cuda-home "$cuda_home"
    --scheduled-steps 1300 --ngram-rows 2097152 --seed 1 --lr-scale 1.0
    --index-shards 103 --retrieval-build-threads 48 --retrieval-validation-entries 8
    --compile-threads 12 --compiler-cache-dir "$root/.runtime/anvil-compiler-cache"
    --validation-targets 10000000 "$@")
if "$print_command"; then
    printf '%q ' "${command[@]}"
    printf '\n'
    exit 0
fi

if [[ ! -r "$runtime/cuda13/libcudart.so.13" ]]; then
    echo "Cannot find libcudart.so.13 in $runtime/cuda13. Set ANVIL_CUDA13_RUNTIME." >&2
    exit 1
fi
if [[ ! -r "$cuda_home/include/cuda_runtime.h" ]]; then
    echo "Cannot find CUDA headers in $cuda_home. Set ANVIL_CUDA_HOME." >&2
    exit 1
fi

export LD_LIBRARY_PATH="$runtime/cuda13${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
compat="${COURSE_CUDA_COMPAT:-auto}"
if [[ "$compat" == auto ]]; then
    compat=$("$python_bin" -B - <<'PY'
import ctypes
try:
    version = ctypes.c_int()
    ok = ctypes.CDLL("libcuda.so.1").cuDriverGetVersion(ctypes.byref(version)) == 0
    print(int(ok and 0 < version.value < 13000))
except OSError:
    print(0)
PY
)
fi
if [[ "$compat" == 1 ]]; then
    if [[ ! -r "$runtime/compat/libcuda.so.1" ]]; then
        echo "Cannot find CUDA forward-compatibility driver in $runtime/compat." >&2
        exit 1
    fi
    export LD_LIBRARY_PATH="$runtime/compat:$LD_LIBRARY_PATH"
fi
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHON_EXEC="$python_bin"
export PATH="$(dirname "$python_bin"):$PATH"
exec "${command[@]}"
