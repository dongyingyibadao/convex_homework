#!/usr/bin/env bash
# Turnkey 4xH200 / 4xH20 launch script for ultimate_speedrun (MoE + CPLM + SSMax + Retrieval + ExactCounts/DocChain/ChainFit).
#
# Usage on QZ 4xH200:
#   TEAM_ID=your-team RUN_NO=run-001 \
#   DATA_DIR=/inspire/qb-ilm2/project/convex-and-nonlinear-optimization/public/fineweb10B \
#   SUBMISSION_ROOT=/inspire/qb-ilm2/project/convex-and-nonlinear-optimization/public/submissions \
#   bash run_h200.sh
#
# Default NUM_SCHEDULED_ITERATIONS=690 (+10 ext = 700 steps) achieves val_loss=3.2681 (60.89s on 4xH20, ~19-21s on 4xH200).
# Extra-safe margin (~3.259):  NUM_SCHEDULED_ITERATIONS=740 ...
# Faster sprint (~3.274):      NUM_SCHEDULED_ITERATIONS=660 ...
set -uo pipefail
cd "$(dirname "$0")"

TEAM_ID=${TEAM_ID:?set TEAM_ID (lowercase letters, digits, hyphens)}
RUN_NO=${RUN_NO:-run-001}
NPROC=${NPROC:-4}
DATA_DIR=${DATA_DIR:-/inspire/qb-ilm2/project/convex-and-nonlinear-optimization/public/fineweb10B}
SUBMISSION_ROOT=${SUBMISSION_ROOT:-./submissions}
NUM_SCHEDULED_ITERATIONS=${NUM_SCHEDULED_ITERATIONS:-690}
VAL_INDEX_SHARDS=${VAL_INDEX_SHARDS:-101}
RETR_BUILD_THREADS=${RETR_BUILD_THREADS:-72}
NGRAM_ROWS=${NGRAM_ROWS:-2130000}
CANON_MASK=${CANON_MASK:-0}
LR_SCALE=${LR_SCALE:-1.0}
USE_EXACT_CHAIN=${USE_EXACT_CHAIN:-1}
export RUN_ID=${RUN_ID:-${TEAM_ID}-${RUN_NO}-$(date +%Y%m%d-%H%M%S)}

mkdir -p runs logs
SMI_FILE="runs/${RUN_ID}.smi.txt"
nvidia-smi > "$SMI_FILE"
ls "$DATA_DIR"/fineweb_val_000000.bin > /dev/null || { echo "fineweb_val_000000.bin missing in $DATA_DIR"; exit 1; }

# Ensure exact_match wheel is installed in active Python environment
python -c "import exact_match" 2>/dev/null || {
  echo "[setup] installing bundled exact_match wheel..."
  pip install -q --no-deps exact_match/exact_match*.whl
}

export TRAIN_FILES="$DATA_DIR/fineweb_train_*.bin"
export VAL_FILES="$DATA_DIR/fineweb_val_000000.bin"
export COURSE_OUT="$PWD/runs"
export NGRAM_ROWS CANON_MASK LR_SCALE NUM_SCHEDULED_ITERATIONS VAL_INDEX_SHARDS RETR_BUILD_THREADS USE_EXACT_CHAIN
export ANVIL_WD=${ANVIL_WD:-2.25}
export LR_COOLDOWN_FRAC=${LR_COOLDOWN_FRAC:-0.50}
export SAVE_MODEL=1

torchrun --standalone --nproc_per_node="$NPROC" train.py 2>&1 | tee "runs/${RUN_ID}.out"
rc=${PIPESTATUS[0]}
echo "training exit code: $rc"
[ "$rc" -eq 0 ] || exit "$rc"

python package_submission.py \
  --runs-dir runs --run-id "$RUN_ID" --smi-file "$SMI_FILE" \
  --team "$TEAM_ID" --run-no "$RUN_NO" --out-root "$SUBMISSION_ROOT" --exit-code "$rc" || exit 1

OUT="$SUBMISSION_ROOT/$TEAM_ID/$RUN_NO"
python verify_log.py "$OUT"/*.txt || exit 1
echo "=== Offline CPU inference smoke test ==="
(cd "$OUT" && CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 python infer.py --model-dir model --prompt "Hello" --max-new-tokens 24 --device cpu)
echo "=== DONE! Submission ready in $OUT ==="
