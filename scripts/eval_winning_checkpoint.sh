#!/usr/bin/env bash
set -euo pipefail

PY=${PY:-python}
GPU=${GPU:-0}

CUDA_VISIBLE_DEVICES=${GPU} "$PY" train_hybrid.py \
  --eval-only \
  --checkpoint checkpoints/win75_hybrid_s6/checkpoint_best.pt \
  --pairs datasets/pairs_sabdab_clean_clustered75_noprune.csv \
  --graph-pt datasets/ABAG-DG/sabdab_clean/processed/data.pt \
  --seq-path datasets/seq_natural.fasta \
  --split holdout --use-predefined-split --group-column cluster_id --val-ratio 0.1 \
  --model-mode hybrid --seq-input esm \
  --run-name eval_win75_hybrid_s6
