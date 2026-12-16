#!/usr/bin/env bash
# Train the bell-tower Gaussian splat in WSL (gsplat 1.5.3, RTX 4070 Laptop 8 GB), resuming automatically.
#   wsl -d Ubuntu -- bash /mnt/c/Colmap/belltower_proj/splat/train.sh
# History (2026-12-05): cap 3M filled the GPU by step 3.5k, cap 1.5M by step 7.7k (CUDA then spills into shared
# system memory under WSL, ~5 it/s -> ~1 it/s); cap 1M ran fine but one camera view spiked tile-intersection
# memory into a CUDA OOM at step 14.1k. So: cap 1M, expandable_segments, a checkpoint every 1000 steps, and a
# loop that resumes from the newest checkpoint after any crash (simple_trainer_bt.py adds resume support).
# - data_factor 2 (1080x1920 frames; images_2 pre-made as PNG by prepare_data.py)
# - NO app_opt: with it the loss stalled at ~0.2 and the 30k model rendered a grey blur (PSNR 13.9); a 2k-step
#   A/B without it reached loss ~0.09 and PSNR 20.8 on held-out views. It also costs a lot of VRAM: without it, 1M Gaussians
#   peaked at 1.45 GB, so cap 2M.
# - default (3DGS split/clone/prune) strategy, not mcmc: mcmc with cap 2M diverged (mean loss 0.20 at 1k ->
#   0.41 at 5k); a default-strategy test kept falling (0.19, 0.17, 0.15, 0.14 over the first 4k steps).
#   NOTE: resume restores splats only; the default strategy's grad accumulators restart, which is fine.
# - test_every 50: 19 of 930 images held out, so the final PSNR is an honest check on unseen views
set -uo pipefail
DATA=/mnt/c/Colmap/belltower_proj/splat/data
OUT=/mnt/c/Colmap/belltower_proj/splat/results/tower3
STEPS=${STEPS:-30000}
LAST=$((STEPS - 1))
mkdir -p "$OUT/ckpts"
~/gs/bin/python /mnt/c/Colmap/belltower_proj/splat/make_resumable_trainer.py
cd ~/gsplat/examples
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SAVE=$(seq 1000 1000 "$STEPS" | tr '\n' ' ')
for attempt in 1 2 3 4 5 6 7 8 9 10; do
  [ -f "$OUT/ply/point_cloud_$LAST.ply" ] && { echo "TRAINING DONE"; exit 0; }
  N=$(ls -1 "$OUT/ckpts" 2>/dev/null | grep -oE '^ckpt_[0-9]+' | cut -d_ -f2 | sort -n | tail -1)
  CK=${N:+$OUT/ckpts/ckpt_${N}_rank0.pt}
  echo "== attempt $attempt, resume from: ${CK:-scratch}" | tee -a "$OUT/train.log"
  RESUME_CKPT="$CK" ~/gs/bin/python simple_trainer_bt.py default \
    --data_dir "$DATA" --data_factor 2 --result_dir "$OUT" \
    --test_every 50 --max_steps "$STEPS" \
    --packed --antialiased \
    --save_ply --ply_steps 10000 20000 "$STEPS" --save_steps $SAVE --eval_steps "$STEPS" \
    --disable_viewer 2>&1 | tee -a "$OUT/train.log"
  # keep only the two newest checkpoints (184 MB each)
  ls -1 "$OUT/ckpts" 2>/dev/null | grep -oE '^ckpt_[0-9]+' | cut -d_ -f2 | sort -n | head -n -2 | \
    xargs -r -I{} rm -f "$OUT/ckpts/ckpt_{}_rank0.pt"
done
echo "TRAINING GAVE UP after 10 attempts"; exit 1
