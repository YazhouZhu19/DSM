#!/usr/bin/env bash
# Score one NIfTI dataset fold with a full DSM checkpoint.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -lt 3 || $# -gt 4 || ! $2 =~ ^[0-4]$ ]]; then
    echo "Usage: bash scripts/test.sh DATASET FOLD CHECKPOINT.pth '[LABEL_IDS]'" >&2
    exit 2
fi
if [[ $# == 4 ]]; then
    labels=$4
elif [[ $1 == CARDIAC_bssFP || $1 == CARDIAC_LGE ]]; then
    labels='[1,2,3]'
else
    echo "Specify a list of test labels for $1" >&2
    exit 2
fi
[[ -f $3 ]] || { echo "Missing checkpoint: $3" >&2; exit 1; }
python test.py with mode=test dataset="$1" eval_fold="$2" \
    supp_idx=2 n_part=3 test_label="$labels" seed=2025 \
    num_workers="${NUM_WORKERS:-0}" reload_model_path="$3" path.log_dir=./results
