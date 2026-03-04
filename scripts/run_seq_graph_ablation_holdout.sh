#!/usr/bin/env bash
set -euo pipefail

PY=${PY:-python}
GPU_SEQ=${GPU_SEQ:-0}
GPU_GRAPH=${GPU_GRAPH:-1}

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
--seq-dim 768 --esm-out-dim 1024 --seq-fusion concat --graph-fusion concat \
--graph-hidden 768 --graph-layers 4 --graph-heads 8 \
--graph-local-gnn-type GINE --graph-global-model-type Performer \
--graph-pool-mode mean --graph-readout-mode attn_dense_det \
--hybrid-head-dropout 0.2 --seq-head-dropout 0.1 --graph-head-dropout 0.1 \
--esm-finetune-layers 0 --grad-accum-steps 2 --batch-size 2 \
--lr 6e-5 --weight-decay 5e-4 \
--pearson-loss-weight 0.01 --mse-loss-weight 0.25 --hybrid-residual-scale 0.15 \
--best-model-metric rmse --early-stop-metric rmse \
--early-stop-patience 12 --early-stop-min-delta 0.0 --num-epochs 70"

CUDA_VISIBLE_DEVICES=${GPU_SEQ} "$PY" train_hybrid.py $COMMON --model-mode seq   --seq-input esm --run-name win75_seq_s6_repro &
CUDA_VISIBLE_DEVICES=${GPU_GRAPH} "$PY" train_hybrid.py $COMMON --model-mode graph                 --run-name win75_graph_s6_repro &
wait
