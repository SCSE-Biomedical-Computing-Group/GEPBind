#!/usr/bin/env bash
set -euo pipefail

PY=${PY:-python}
GPU=${GPU:-0}

COMMON="--pairs datasets/pairs_sabdab_clean_clustered75_noprune.csv \
--graph-pt datasets/ABAG-DG/sabdab_clean/processed/data.pt \
--seq-path datasets/seq_natural.fasta \
--split holdout --use-predefined-split --group-column cluster_id --val-ratio 0.1 \
--seed 6 --target-norm minmax --loss-fn huber --huber-delta 1.0 \
--max-len 1536 --attn-heads 8 \
--crop-mode-train random --crop-mode-val center \
--antigen-crop-mode-train random --antigen-crop-mode-val even \
--antigen-crops 2 --antigen-pool-mode interface --antigen-interface-crop \
--seq-pool-mode mean --interface-cutoff 6 \
--model-mode hybrid --seq-input esm \
--seq-dim 768 --esm-out-dim 1024 --seq-fusion concat --graph-fusion concat \
--graph-hidden 768 --graph-layers 4 --graph-heads 8 \
--graph-pool-mode mean --graph-readout-mode attn_dense_det \
--hybrid-head-dropout 0.2 --seq-head-dropout 0.1 --graph-head-dropout 0.1 \
--esm-finetune-layers 0 --grad-accum-steps 2 --batch-size 2 \
--lr 6e-5 --weight-decay 5e-4 \
--pearson-loss-weight 0.01 --mse-loss-weight 0.25 --hybrid-residual-scale 0.15 \
--best-model-metric rmse --early-stop-metric rmse \
--early-stop-patience 12 --early-stop-min-delta 0.0 --num-epochs 70"

# Local/Global encoder pairs used in the paper ablation.
declare -a COMBOS=(
  "GINE Performer"
  "GINE Transformer"
  "GINE Mamba_Hybrid_Degree"
  "CustomGatedGCN Performer"
  "CustomGatedGCN Transformer"
  "CustomGatedGCN Mamba_Hybrid_Degree"
)

for C in "${COMBOS[@]}"; do
  LOCAL=$(echo "$C" | awk '{print $1}')
  GLOBAL=$(echo "$C" | awk '{print $2}')
  RUN="ablate75_graph_${LOCAL}_${GLOBAL}_s6_repro"
  echo "[RUN] $RUN"
  CUDA_VISIBLE_DEVICES=${GPU} "$PY" train_hybrid.py $COMMON \
    --graph-local-gnn-type "$LOCAL" \
    --graph-global-model-type "$GLOBAL" \
    --run-name "$RUN"
done
