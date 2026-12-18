#!/usr/bin/env bash
# AMOS-CT example with supervoxel pseudo-labels and one episode per batch.
set -euo pipefail
cd "$(dirname "$0")/.."
fold=${1:-0}
[[ $fold =~ ^[0-4]$ ]] || { echo "Expected a fold from 0 to 4" >&2; exit 2; }
python train.py with mode=train dataset=AMOS_CT eval_fold="$fold" \
    use_gt=False exclude_label=None num_workers="${NUM_WORKERS:-0}" \
    n_steps=40000 max_iters_per_load=1000 lr_step_gamma=0.8 seed=2025 \
    save_snapshot_every=5000 path.log_dir=./exps_train_on_AMOS_CT
