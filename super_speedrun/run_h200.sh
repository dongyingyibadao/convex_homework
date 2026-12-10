#!/usr/bin/env bash
# Turnkey 4xH200 / 4xH20 pure-neural (ZERO external retrieval!) launch script for super_speedrun.
# Use this if you want a 100% pure-neural model (~55-58s on 4xH200, zero 96GB retrieval table controversy).
#
#   TEAM_ID=your-team RUN_NO=run-001 \
#   DATA_DIR=/inspire/qb-ilm2/project/convex-and-nonlinear-optimization/public/fineweb10B \
#   SUBMISSION_ROOT=/inspire/qb-ilm2/project/convex-and-nonlinear-optimization/public/submissions \
#   bash run_h200.sh
set -uo pipefail
cd "$(dirname "$0")"

TEAM_ID=${TEAM_ID:?set TEAM_ID (lowercase letters, digits, hyphens)}
RUN_NO=${RUN_NO:-run-001}
NPROC=${NPROC:-4}
DATA_DIR=${DATA_DIR:-/inspire/qb-ilm2/project/convex-and-nonlinear-optimization/public/fineweb10B}
SUBMISSION_ROOT=${SUBMISSION_ROOT:-./submissions}
NUM_SCHEDULED_ITERATIONS=${NUM_SCHEDULED_ITERATIONS:-1122}
NGRAM_ROWS=${NGRAM_ROWS:-2130000}
CANON_MASK=${CANON_MASK:-0}
export RUN_ID=${RUN_ID:-${TEAM_ID}-${RUN_NO}-$(date +%Y%m%d-%H%M%S)}

mkdir -p runs logs
SMI_FILE="runs/${RUN_ID}.smi.txt"
nvidia-smi > "$SMI_FILE"
ls "$DATA_DIR"/fineweb_val_000000.bin > /dev/null || { echo "fineweb_val_000000.bin missing in $DATA_DIR"; exit 1; }

export TRAIN_FILES="$DATA_DIR/fineweb_train_*.bin"
export VAL_FILES="$DATA_DIR/fineweb_val_000000.bin"
export COURSE_OUT="$PWD/runs"
export NGRAM_ROWS CANON_MASK NUM_SCHEDULED_ITERATIONS SAVE_MODEL=1

torchrun --standalone --nproc_per_node="$NPROC" train.py 2>&1 | tee "runs/${RUN_ID}.out"
rc=${PIPESTATUS[0]}
[ "$rc" -eq 0 ] || exit "$rc"

python package_submission.py \
  --runs-dir runs --run-id "$RUN_ID" --smi-file "$SMI_FILE" \
  --team "$TEAM_ID" --run-no "$RUN_NO" --out-root "$SUBMISSION_ROOT" --exit-code "$rc" || exit 1

OUT="$SUBMISSION_ROOT/$TEAM_ID/$RUN_NO"
python verify_log.py "$OUT"/*.txt || exit 1
(cd "$OUT" && CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 python infer.py --model-dir model --prompt "Hello" --max-new-tokens 24 --device cpu)
echo "=== DONE! Pure-neural submission ready in $OUT ==="
