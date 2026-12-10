#!/usr/bin/env bash
# Rebuild exact_match PyO3/AVX-512 extension from Rust source (requires Rust 1.89+ and maturin).
set -euo pipefail
cd "$(dirname "$0")"
export RUSTFLAGS="-C target-feature=+avx512f,+avx512bw,+avx512dq,+avx512vl,+avx2,+bmi2"
maturin build --release -o .
pip install --force-reinstall --no-deps ./exact_match*.whl
