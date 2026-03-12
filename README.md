# GEPBind

GEPBind is a hybrid antibody-antigen affinity predictor for \(\Delta G\) regression that combines:
- sequence representations from ESM2, and
- graph-based structural encoding (GPS Layer, GINE + Performer).

## Included Contents

- Core training/evaluation code:
  - `train_hybrid.py`
  - `esm2_embedder.py`
  - `src/`
  - `graphgps/`
  - `mamba/`
  - 
- Reproducibility data assets (75% clustered split):
  - `datasets/pairs_sabdab_clean_clustered75_noprune.csv`
  - `datasets/seq_natural.fasta`



## Environment Setup

```bash
pip install -r requirements.txt
pip install -e mamba
```

Optional (only for antibody-specific PLM ablations):
```bash
pip install -r requirements-optional.txt
```

## Quick Start

### 1) Evaluate shipped winner checkpoint

```bash
bash scripts/eval_winning_checkpoint.sh
```

### 2) Re-train winner configuration 

```bash
bash scripts/run_winning_holdout_train.sh
```

### 3) Run seq-only and graph-only holdout ablations

```bash
bash scripts/run_seq_graph_ablation_holdout.sh
```

### 4) Run graph encoder ablation subset

```bash
bash scripts/run_graph_encoder_ablation_holdout.sh
```

## GEPBind Configuration 
See `configs/winning_holdout_s6.txt` for the exact setting used in the reported winner.




