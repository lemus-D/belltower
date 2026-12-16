#!/usr/bin/env bash
# Short A/B test runs (history in train.sh). Now: default 3DGS strategy (split/clone/prune), no app_opt,
# 6000 steps, every 50th image held out. Purpose: confirm the loss keeps falling past step 3000, which the
# MCMC runs did not (MCMC cap 2M: mean loss 0.20 at 1k rising to 0.41 at 5k).
set -uo pipefail
OUT=/mnt/c/Colmap/belltower_proj/splat/results/test_default
rm -rf "$OUT"; mkdir -p "$OUT"
cd ~/gsplat/examples
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
~/gs/bin/python simple_trainer.py default \
  --data_dir /mnt/c/Colmap/belltower_proj/splat/data --data_factor 2 --result_dir "$OUT" \
  --test_every 50 --max_steps 6000 \
  --packed --antialiased --eval_steps 6000 --save_steps 6000 --disable_viewer 2>&1 | tee "$OUT/train.log"
