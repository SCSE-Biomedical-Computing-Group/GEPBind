"""
Train a hybrid model: Graph-Mamba + AAindex + ESM2 (per-residue).
"""
from __future__ import annotations

import argparse
import csv
import copy
import importlib.util
import os
import random
import sys
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

os.environ.setdefault("GRAPHGPS_MINIMAL_IMPORT", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import UninitializedBuffer, UninitializedParameter
from torch.utils.data import DataLoader, random_split
from torch_geometric.data import Batch

from esm2_embedder import ESM2Embedder, AbLangResidueEmbedder, AntiBERTyResidueEmbedder
from src.hybrid_dataset import HybridAbAgDataset
from src.models.hybrid_mamba import HybridGraphMamba
from src.utils import seq_aaindex_dict, log, pearsonr
from sklearn.model_selection import KFold, GroupKFold, GroupShuffleSplit
from torcheval.metrics.functional import r2_score


def _load_cropping():
    module_path = Path(__file__).resolve().parent / "src" / "utils" / "cropping.py"
    spec = importlib.util.spec_from_file_location("cropping", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load cropping module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_cropping = _load_cropping()
get_crop = _cropping.get_crop
get_multicrops = _cropping.get_multicrops


def _maybe_init_wandb(args):
    if not args.wandb:
        return None
    try:
        import wandb
    except ImportError as exc:
        raise ImportError("wandb is not installed; pip install wandb") from exc

    tags = [t.strip() for t in (args.wandb_tags or "").split(",") if t.strip()]
    run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity or None,
        group=args.wandb_group or None,
        name=args.wandb_name or None,
        tags=tags or None,
        config=vars(args),
    )
    wandb.define_metric("val_rmse", summary="last")
    wandb.define_metric("val_pearson", summary="last")
    wandb.define_metric("val_spearman", summary="last")
    # Allow sweep config to override args.
    for key, value in dict(wandb.config).items():
        setattr(args, key, value)
    return run


def add_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    data = parser.add_argument_group("Data")
    model = parser.add_argument_group("Model")
    train = parser.add_argument_group("Training")

    data.add_argument("--pairs", default="datasets/pairs_sabdab.csv")
    data.add_argument("--graph-pt", default="datasets/ABAG-DG/processed/data.pt")
    data.add_argument("--seq-path", default="datasets/seq_natural.fasta")
    data.add_argument("--max-len", type=int, default=256)

    model.add_argument("--graph-in-dim", type=int, default=44)
    model.add_argument("--graph-hidden", type=int, default=256)
    model.add_argument("--graph-layers", type=int, default=4)
    model.add_argument("--graph-heads", type=int, default=4)
    model.add_argument("--graph-readout-mode", choices=["legacy", "mean", "attn", "multi", "attn_dense_det"], default="legacy")
    model.add_argument("--graph-layer-fusion", choices=["last", "mean"], default="last")
    model.add_argument("--graph-edge-mlp", action="store_true")
    model.add_argument("--graph-dropout", type=float, default=0.0)
    model.add_argument("--graph-attn-dropout", type=float, default=0.1)
    model.add_argument("--graph-attn-impl", choices=["auto", "global", "aggr"], default="auto")
    model.add_argument("--graph-fusion-gate", action="store_true")
    model.add_argument("--graph-head-hidden", type=int, default=256)
    model.add_argument("--graph-head-depth", type=int, default=2)
    model.add_argument("--graph-head-dropout", type=float, default=0.0)
    model.add_argument("--hybrid-head-hidden", type=int, default=256)
    model.add_argument("--hybrid-head-depth", type=int, default=2)
    model.add_argument("--hybrid-head-dropout", type=float, default=0.1)
    model.add_argument("--seq-head-hidden", type=int, default=256)
    model.add_argument("--seq-head-depth", type=int, default=2)
    model.add_argument("--seq-head-dropout", type=float, default=0.1)
    model.add_argument(
        "--hybrid-residual-scale",
        type=float,
        default=0.0,
        help="Optional residual blend of seq/graph branch predictions into hybrid output.",
    )
    model.add_argument("--graph-local-gnn-type", default="CustomGatedGCN")
    model.add_argument("--graph-global-model-type", default="Mamba_Hybrid_Degree_Noise")
    model.add_argument("--seq-dim", type=int, default=256)
    model.add_argument("--attn-heads", type=int, default=8)
    model.add_argument("--seq-fusion", choices=["cross", "concat"], default="cross")
    model.add_argument("--graph-fusion", choices=["cross", "concat"], default="cross")
    model.add_argument("--esm-out-dim", type=int, default=768)
    model.add_argument("--esm-model-name", type=str, default="facebook/esm2_t33_650M_UR50D")
    model.add_argument("--ab-plm", choices=["esm", "protbert", "prott5", "ablang", "antiberty"], default="esm")
    model.add_argument("--ag-plm", choices=["esm", "protbert", "prott5"], default="esm")
    model.add_argument("--ablang-model-folder", type=str, default="download")
    model.add_argument("--model-mode", choices=["hybrid", "seq", "graph"], default="hybrid")
    model.add_argument("--seq-input", choices=["both", "esm", "aa"], default="both")

    train.add_argument("--num-epochs", type=int, default=20)
    train.add_argument("--batch-size", type=int, default=2)
    train.add_argument("--grad-accum-steps", type=int, default=1)
    train.add_argument("--early-stop-patience", type=int, default=0)
    train.add_argument("--early-stop-min-delta", type=float, default=0.0)
    train.add_argument(
        "--best-model-metric",
        choices=["rmse", "pearson"],
        default="rmse",
        help="Metric used to select checkpoint_best.pt.",
    )
    train.add_argument(
        "--early-stop-metric",
        choices=["rmse", "pearson"],
        default="rmse",
        help="Metric used for early stopping.",
    )
    train.add_argument("--lr", type=float, default=1e-4)
    train.add_argument("--weight-decay", type=float, default=0.0)
    train.add_argument(
        "--target-norm",
        choices=["minmax", "zscore"],
        default="zscore",
        help="Target normalization strategy.",
    )
    train.add_argument(
        "--loss-fn",
        choices=["l1", "huber"],
        default="huber",
        help="Regression loss function.",
    )
    train.add_argument("--huber-delta", type=float, default=1.0)
    train.add_argument(
        "--pearson-loss-weight",
        type=float,
        default=0.0,
        help="Optional batch-level Pearson correlation loss weight (0 disables).",
    )
    train.add_argument(
        "--mse-loss-weight",
        type=float,
        default=0.0,
        help="Optional auxiliary MSE loss weight added to the main regression loss.",
    )
    train.add_argument("--device", type=int, default=0)
    train.add_argument("--metrics-csv", default="hybrid_metrics.csv")
    train.add_argument("--cv-summary-csv", default="hybrid_cv_summary.csv")
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--split", choices=["holdout", "kfold"], default="holdout")
    train.add_argument("--val-ratio", type=float, default=0.1)
    train.add_argument("--test-ratio", type=float, default=0.0)
    train.add_argument("--k-folds", type=int, default=10)
    train.add_argument("--fold-idx", type=int, default=0)
    train.add_argument("--run-all-folds", action="store_true")
    train.add_argument("--no-group-split", action="store_true")
    train.add_argument(
        "--group-column",
        choices=["auto", "cluster_id", "pdb_id_base", "sample_id"],
        default="auto",
        help="Grouping column for group split/CV. 'auto' prefers cluster_id, then pdb_id_base.",
    )
    train.add_argument(
        "--use-predefined-split",
        action="store_true",
        help="Use precomputed split column in pairs CSV (train/test) for holdout and kfold pool.",
    )
    train.add_argument("--crop-mode-train", choices=["random", "center"], default="random")
    train.add_argument("--crop-mode-val", choices=["center", "random"], default="center")
    train.add_argument("--antigen-crop-mode-train", choices=["random", "even", "center"], default="random")
    train.add_argument("--antigen-crop-mode-val", choices=["even", "center", "random"], default="even")
    train.add_argument("--antigen-crops", type=int, default=4)
    train.add_argument("--esm-finetune-layers", type=int, default=0)
    train.add_argument("--esm-lr", type=float, default=None)
    train.add_argument("--antigen-interface-crop", action="store_true")
    train.add_argument("--seq-pool-mode", choices=["mean", "attn"], default="mean")
    train.add_argument("--graph-pool-mode", choices=["mean", "attn", "attn_dense_det"], default="mean")
    train.add_argument("--best-epoch-mod", type=int, default=5)
    train.add_argument("--antigen-pool-mode", choices=["all", "interface"], default="all")
    train.add_argument("--interface-cutoff", type=float, default=6.0)
    train.add_argument("--log-interface-mask", action="store_true")
    train.add_argument("--allow-nondeterministic", action="store_true")
    train.add_argument(
        "--contrastive-weight",
        type=float,
        default=0.0,
        help="Weight for optional cross-modal contrastive loss (hybrid mode only).",
    )
    train.add_argument(
        "--contrastive-temp",
        type=float,
        default=0.1,
        help="Temperature for contrastive InfoNCE.",
    )
    train.add_argument(
        "--contrastive-proj-dim",
        type=int,
        default=128,
        help="Projection dimension for contrastive heads.",
    )
    train.add_argument(
        "--contrastive-queue-size",
        type=int,
        default=2048,
        help="Number of queued negatives for contrastive loss.",
    )
    train.add_argument(
        "--contrastive-warmup-steps",
        type=int,
        default=0,
        help="Train steps before enabling contrastive term.",
    )
    train.add_argument("--wandb", action="store_true")
    train.add_argument("--wandb-project", default="AAPred")
    train.add_argument("--wandb-entity", default="")
    train.add_argument("--wandb-group", default="")
    train.add_argument("--wandb-name", default="")
    train.add_argument("--wandb-tags", default="")
    train.add_argument("--output-dir", default="runs", help="Base directory for logs/checkpoints")
    train.add_argument("--run-name", default="", help="Optional run name (subdir under output-dir)")
    train.add_argument("--checkpoint", default="", help="Path to checkpoint for eval-only")
    train.add_argument("--eval-only", action="store_true", help="Evaluate a checkpoint without training")
    train.add_argument(
        "--dump-preds-csv",
        default="",
        help="Optional path to dump per-sample predictions during eval-only (index,y_true,y_pred).",
    )
    train.add_argument(
        "--init-from-ckpt",
        default="",
        help="Optional checkpoint to initialize current model mode (seq/graph/hybrid) before training.",
    )
    train.add_argument(
        "--init-seq-ckpt",
        default="",
        help="Optional seq-model checkpoint to initialize hybrid sequence branch.",
    )
    train.add_argument(
        "--init-graph-ckpt",
        default="",
        help="Optional graph-model checkpoint to initialize hybrid graph branch.",
    )
    train.add_argument(
        "--init-seq-load-esm",
        action="store_true",
        help="If set, also load esm_state_dict from --init-seq-ckpt when available.",
    )

    return parser


_PLM_MODEL_MAP = {
    "esm": lambda args: args.esm_model_name,
    "protbert": lambda _args: "Rostlab/prot_bert",
    "prott5": lambda _args: "Rostlab/prot_t5_xl_half_uniref50-enc",
}


def _build_one_embedder(args, device: torch.device, plm: str, chain: str | None = None) -> nn.Module:
    if plm in _PLM_MODEL_MAP:
        model_name = _PLM_MODEL_MAP[plm](args)
        return ESM2Embedder(
            model_name=model_name,
            out_dim=args.esm_out_dim,
            freeze_esm=True,
            device=str(device),
            use_cls=False,
            max_residues=args.max_len,
        )
    if plm == "ablang":
        if chain not in {"light", "heavy"}:
            raise ValueError("AbLang is only valid for antibody light/heavy chains.")
        return AbLangResidueEmbedder(
            chain=chain,
            out_dim=args.esm_out_dim,
            model_folder=args.ablang_model_folder,
            freeze_esm=True,
            device=str(device),
            max_residues=args.max_len,
            use_cls=False,
        )
    if plm == "antiberty":
        return AntiBERTyResidueEmbedder(
            out_dim=args.esm_out_dim,
            freeze_esm=True,
            device=str(device),
            max_residues=args.max_len,
            use_cls=False,
        )
    raise ValueError(f"Unsupported PLM type: {plm}")


def _build_seq_embedders(args, device: torch.device) -> Tuple[dict | None, nn.Module | None]:
    if args.model_mode == "graph":
        return None, None
    if args.ab_plm == "ablang" and args.ag_plm != "esm":
        # Keep first mixed-plm stage controlled: antibody-specific PLM + winning antigen PLM.
        log("Info: using AbLang for antibody and ESM-family PLM for antigen.", print_also=True)

    same_all = args.ab_plm == args.ag_plm and args.ab_plm != "ablang" and args.ab_plm != "antiberty"
    if same_all:
        emb = _build_one_embedder(args, device, args.ab_plm)
        log(f"Using shared PLM backbone for all chains: {args.ab_plm}", print_also=True)
        return {"light": emb, "heavy": emb, "antigen": emb}, emb

    emb_l = _build_one_embedder(args, device, args.ab_plm, chain="light" if args.ab_plm == "ablang" else None)
    emb_h = _build_one_embedder(args, device, args.ab_plm, chain="heavy" if args.ab_plm == "ablang" else None)
    emb_ag = _build_one_embedder(args, device, args.ag_plm)
    log(
        f"Using split PLMs: antibody={args.ab_plm} (L/H), antigen={args.ag_plm}.",
        print_also=True,
    )
    # Primary embedder used for ckpt compatibility and optional finetune path.
    return {"light": emb_l, "heavy": emb_h, "antigen": emb_ag}, emb_ag


class ResidueEmbedderCache:
    def __init__(self, embedder: nn.Module, max_len: int, use_cache: bool = True, detach: bool = True):
        self.embedder = embedder
        self.max_len = max_len
        self.use_cache = use_cache
        self.detach = detach
        self.cache: Dict[str, torch.Tensor] = {}
        self.mask_cache: Dict[str, torch.Tensor] = {}

    def _key(self, seq_id: str, start: int, end: int, crop_seq: str) -> str:
        return f"{seq_id}|{start}:{end}|{hash(crop_seq)}"

    def embed(self, seqs: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.use_cache:
            emb, mask = self.embedder.forward_residue(seqs, max_len=self.max_len)
            return emb, mask
        missing = [s for s in seqs if s not in self.cache]
        if missing:
            emb, mask = self.embedder.forward_residue(missing, max_len=self.max_len)
            if self.detach:
                emb = emb.detach().cpu()
                mask = mask.detach().cpu()
            for s, e, m in zip(missing, emb, mask):
                self.cache[s] = e
                self.mask_cache[s] = m
        embs = torch.stack([self.cache[s] for s in seqs], dim=0)
        masks = torch.stack([self.mask_cache[s] for s in seqs], dim=0)
        return embs, masks

    def embed_crops(self, crops: List[Tuple[str, int, int, str]]) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.use_cache:
            seqs = [crop_seq for (_, _, _, crop_seq) in crops]
            emb, mask = self.embedder.forward_residue(seqs, max_len=self.max_len)
            return emb, mask
        keys = [self._key(seq_id, start, end, crop_seq) for seq_id, start, end, crop_seq in crops]
        missing = []
        missing_keys = []
        for key, (_, _, _, crop_seq) in zip(keys, crops):
            if key not in self.cache:
                missing.append(crop_seq)
                missing_keys.append(key)
        if missing:
            emb, mask = self.embedder.forward_residue(missing, max_len=self.max_len)
            if self.detach:
                emb = emb.detach().cpu()
                mask = mask.detach().cpu()
            for key, e, m in zip(missing_keys, emb, mask):
                self.cache[key] = e
                self.mask_cache[key] = m
        embs = torch.stack([self.cache[k] for k in keys], dim=0)
        masks = torch.stack([self.mask_cache[k] for k in keys], dim=0)
        return embs, masks


def _slice_pad(t: torch.Tensor, start: int, end: int, max_len: int) -> torch.Tensor:
    seg = t[start:end]
    if seg.size(0) < max_len:
        pad = torch.zeros((max_len - seg.size(0), seg.size(1)), dtype=seg.dtype)
        seg = torch.cat([seg, pad], dim=0)
    return seg


def _crop_aa_batch(aaindex: Dict[str, torch.Tensor], ids: List[str], crops, max_len: int) -> torch.Tensor:
    out = []
    for seq_id, (_, start, end, _) in zip(ids, crops):
        feats = aaindex[seq_id]
        out.append(_slice_pad(feats, start, end, max_len))
    return torch.stack(out, dim=0)


def _pool_crop_embeddings(
    embs: torch.Tensor,
    masks: torch.Tensor,
    interface_masks: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # embs: [K, L, D], masks: [K, L]
    if interface_masks is not None:
        if interface_masks.device != masks.device:
            interface_masks = interface_masks.to(masks.device)
        if interface_masks.dtype != torch.bool:
            interface_masks = interface_masks.to(dtype=torch.bool)
        masks = masks & interface_masks
    masks_f = masks.to(dtype=embs.dtype).unsqueeze(-1)
    denom = masks_f.sum(dim=0).clamp(min=1.0)
    pooled = (embs * masks_f).sum(dim=0) / denom
    mask_any = masks.any(dim=0)
    return pooled, mask_any


def _embed_multicrops(
    cache: ResidueEmbedderCache,
    multi_specs,
    max_len: int,
    interface_masks=None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # multi_specs: list[list[(seq_id, start, end, crop_seq)]], len=B
    flat = [spec for specs in multi_specs for spec in specs]
    embs, masks = cache.embed_crops(flat)
    out_embs = []
    out_masks = []
    idx = 0
    for i, specs in enumerate(multi_specs):
        k = len(specs)
        chunk = embs[idx:idx + k]
        chunk_mask = masks[idx:idx + k]
        chunk_interface = None
        if interface_masks is not None:
            chunk_interface = interface_masks[i]
        pooled, pooled_mask = _pool_crop_embeddings(chunk, chunk_mask, chunk_interface)
        out_embs.append(pooled)
        out_masks.append(pooled_mask)
        idx += k
    return torch.stack(out_embs, dim=0), torch.stack(out_masks, dim=0)


def _pool_aa_multicrop(
    aaindex: Dict[str, torch.Tensor],
    ids: List[str],
    multi_specs,
    max_len: int,
    interface_masks=None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    out = []
    masks = []
    for i, (seq_id, specs) in enumerate(zip(ids, multi_specs)):
        feats = aaindex[seq_id]
        crops = []
        crop_masks = []
        crop_interface = None
        if interface_masks is not None:
            crop_interface = interface_masks[i]
        for (_, start, end, _) in specs:
            crop = _slice_pad(feats, start, end, max_len)
            crops.append(crop)
            crop_masks.append(crop.abs().sum(dim=-1) > 0)
        crop_stack = torch.stack(crops, dim=0)
        mask_stack = torch.stack(crop_masks, dim=0)
        pooled, pooled_mask = _pool_crop_embeddings(crop_stack, mask_stack, crop_interface)
        out.append(pooled)
        masks.append(pooled_mask)
    return torch.stack(out, dim=0), torch.stack(masks, dim=0)


def collate_batch(samples: List[dict]):
    indices = [s["index"] for s in samples]
    light_ids = [s["light_id"] for s in samples]
    heavy_ids = [s["heavy_id"] for s in samples]
    antigen_ids = [s["antigen_id"] for s in samples]
    light_seqs = [s["light_seq"] for s in samples]
    heavy_seqs = [s["heavy_seq"] for s in samples]
    antigen_seqs = [s["antigen_seq"] for s in samples]
    graphs = [s["graph"] for s in samples]
    y = torch.tensor([s["y"] for s in samples], dtype=torch.float32)

    graph_batch = Batch.from_data_list(graphs)
    return {
        "indices": indices,
        "light_ids": light_ids,
        "heavy_ids": heavy_ids,
        "antigen_ids": antigen_ids,
        "light_seqs": light_seqs,
        "heavy_seqs": heavy_seqs,
        "antigen_seqs": antigen_seqs,
        "graph_batch": graph_batch,
        "y": y,
    }


def compute_norm(y: torch.Tensor, method: str) -> Tuple[float, float]:
    if method == "zscore":
        mean = float(y.mean().item())
        std = float(y.std(unbiased=False).item())
        if std == 0.0:
            std = 1.0
        return mean, std
    norm_min = float(y.min().item())
    norm_max = float(y.max().item())
    denom = norm_max - norm_min
    if denom == 0.0:
        denom = 1.0
    return norm_min, norm_max


def normalize_y(y: torch.Tensor, norm_a: float, norm_b: float, method: str) -> torch.Tensor:
    if method == "zscore":
        std = norm_b if norm_b != 0.0 else 1.0
        return (y - norm_a) / std
    denom = norm_b - norm_a
    if denom == 0.0:
        denom = 1.0
    return (y - norm_a) / denom


def denormalize_y(y: torch.Tensor, norm_a: float, norm_b: float, method: str) -> torch.Tensor:
    if method == "zscore":
        std = norm_b if norm_b != 0.0 else 1.0
        return (y * std) + norm_a
    denom = float(norm_b - norm_a)
    if denom == 0.0:
        denom = 1.0
    return (y * denom) + float(norm_a)


def eval_metrics(pred: torch.Tensor, y: torch.Tensor, norm_a: float, norm_b: float, method: str):
    pred = denormalize_y(pred, norm_a, norm_b, method)
    y = denormalize_y(y, norm_a, norm_b, method)

    rmse = torch.sqrt(torch.mean((y - pred) ** 2)).item()
    mae = torch.mean(torch.abs(y - pred)).item()
    if pred.numel() < 2 or y.numel() < 2:
        # Guard against tiny effective eval batches after filtering.
        r2 = float("nan")
        p = float("nan")
        s = float("nan")
        return rmse, mae, r2, p, s
    r2 = r2_score(pred, y).item()
    p = pearsonr(y, pred).item()
    # Spearman via rank-correlation to avoid additional SciPy dependency.
    pr = pred.detach().cpu().numpy()
    yr = y.detach().cpu().numpy()
    pr_rank = np.argsort(np.argsort(pr))
    yr_rank = np.argsort(np.argsort(yr))
    s = np.corrcoef(pr_rank, yr_rank)[0, 1]
    return rmse, mae, r2, p, float(s)


def _fold_metrics_path(base_path: str, fold_idx: int) -> str:
    if not base_path:
        return ""
    root, ext = os.path.splitext(base_path)
    ext = ext or ".csv"
    return f"{root}_fold{fold_idx}{ext}"

def _write_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)

def _prepare_run_dir(args) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = args.run_name.strip() or f"{ts}_{args.split}_{args.model_mode}"
    run_dir = Path(args.output_dir) / name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir

def _save_checkpoint(
    path: Path,
    model,
    optimizer,
    epoch: int,
    best_rmse: float,
    best_p: float,
    args,
    fold_idx,
    norm_min,
    norm_max,
    esm=None,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_rmse": best_rmse,
        "best_pearson": best_p,
        "args": vars(args),
        "fold_idx": fold_idx,
        "norm_min": norm_min,
        "norm_max": norm_max,
        "norm_method": args.target_norm,
    }
    if esm is not None:
        payload["esm_state_dict"] = esm.state_dict()
    torch.save(
        payload,
        str(path),
    )

def _load_checkpoint(path: str):
    if not path:
        raise ValueError("--checkpoint is required for --eval-only")
    return torch.load(path, map_location="cpu")


def _compat_state_dict_keys(state_dict: dict) -> dict:
    """Map legacy key names to current modules for eval-only loading."""
    out = dict(state_dict)
    for k, v in list(state_dict.items()):
        if "graph_encoder.graph_pool." in k:
            nk = k.replace("graph_encoder.graph_pool.", "graph_encoder.graph_pool_attn.")
            if nk not in out:
                out[nk] = v
    return out


def _checkpoint_uses_legacy_graph_pool(state_dict: dict) -> bool:
    return any(k.startswith("graph_encoder.graph_pool.") for k in state_dict.keys())


_SEQ_INIT_PREFIXES = (
    "aa_proj.",
    "esm_proj.",
    "seq_concat_proj.",
    "seq_attn.",
    "seq_ln.",
    "seq_pool.",
    "head_seq.",
)

_GRAPH_INIT_PREFIXES = (
    "graph_encoder.",
    "graph_proj.",
    "graph_attn.",
    "graph_gate.",
    "head_graph.",
)


def _normalize_state_keys(state_dict: dict) -> dict:
    out = {}
    for k, v in state_dict.items():
        nk = k[7:] if k.startswith("module.") else k
        out[nk] = v
    return out


def _extract_model_state_dict(payload: dict) -> dict:
    if isinstance(payload, dict) and "model_state_dict" in payload:
        return payload["model_state_dict"]
    return payload


def _load_partial_model_state(model: nn.Module, source_state: dict, prefixes: Tuple[str, ...], label: str):
    target_state = model.state_dict()
    source_state = _normalize_state_keys(source_state)
    update = {}
    missing = 0
    shape_mismatch = 0
    for k in target_state.keys():
        if not any(k.startswith(p) for p in prefixes):
            continue
        if k not in source_state:
            missing += 1
            continue
        # Some graph modules use lazy params. Their shapes are unavailable before first forward.
        if isinstance(target_state[k], (UninitializedParameter, UninitializedBuffer)):
            update[k] = source_state[k]
            continue
        if target_state[k].shape != source_state[k].shape:
            shape_mismatch += 1
            continue
        update[k] = source_state[k]
    target_state.update(update)
    model.load_state_dict(target_state, strict=False)
    log(
        f"Init {label}: loaded {len(update)} tensors "
        f"(missing={missing}, shape_mismatch={shape_mismatch}).",
        print_also=True,
    )


def _maybe_init_hybrid_from_component_ckpts(args, model: nn.Module, esm: ESM2Embedder | None):
    seq_ckpt = (args.init_seq_ckpt or "").strip()
    graph_ckpt = (args.init_graph_ckpt or "").strip()
    if not seq_ckpt and not graph_ckpt:
        return
    if args.model_mode != "hybrid":
        log(
            "Warning: --init-seq-ckpt/--init-graph-ckpt are only applied in --model-mode hybrid; ignoring.",
            print_also=True,
        )
        return
    if seq_ckpt:
        seq_payload = _load_checkpoint(seq_ckpt)
        seq_state = _extract_model_state_dict(seq_payload)
        _load_partial_model_state(model, seq_state, _SEQ_INIT_PREFIXES, label="seq branch")
        if args.init_seq_load_esm and esm is not None and isinstance(seq_payload, dict) and "esm_state_dict" in seq_payload:
            ret = esm.load_state_dict(seq_payload["esm_state_dict"], strict=False)
            log(
                f"Init seq ESM: missing={len(ret.missing_keys)} unexpected={len(ret.unexpected_keys)}",
                print_also=True,
            )
    if graph_ckpt:
        graph_payload = _load_checkpoint(graph_ckpt)
        graph_state = _extract_model_state_dict(graph_payload)
        _load_partial_model_state(model, graph_state, _GRAPH_INIT_PREFIXES, label="graph branch")


def _maybe_init_model_from_single_ckpt(args, model: nn.Module, esm: ESM2Embedder | None):
    init_ckpt = (args.init_from_ckpt or "").strip()
    if not init_ckpt:
        return
    payload = _load_checkpoint(init_ckpt)
    state = _extract_model_state_dict(payload)
    if args.model_mode == "seq":
        _load_partial_model_state(model, state, _SEQ_INIT_PREFIXES, label="seq-mode from ckpt")
        if esm is not None and isinstance(payload, dict) and "esm_state_dict" in payload:
            ret = esm.load_state_dict(payload["esm_state_dict"], strict=False)
            log(
                f"Init seq-mode ESM: missing={len(ret.missing_keys)} unexpected={len(ret.unexpected_keys)}",
                print_also=True,
            )
    elif args.model_mode == "graph":
        _load_partial_model_state(model, state, _GRAPH_INIT_PREFIXES, label="graph-mode from ckpt")
    else:
        # Hybrid mode: load all matching parameters.
        target_state = model.state_dict()
        source_state = _normalize_state_keys(state)
        copied = 0
        mismatch = 0
        for k in list(target_state.keys()):
            if k not in source_state:
                continue
            src = source_state[k]
            dst = target_state[k]
            if isinstance(dst, (UninitializedParameter, UninitializedBuffer)) or dst.shape == src.shape:
                target_state[k] = src
                copied += 1
            else:
                mismatch += 1
        model.load_state_dict(target_state, strict=False)
        log(
            f"Init hybrid from ckpt: loaded {copied} tensors (shape_mismatch={mismatch}).",
            print_also=True,
        )


def _build_model(args, device: torch.device) -> HybridGraphMamba:
    return HybridGraphMamba(
        graph_in_dim=args.graph_in_dim,
        esm_dim=args.esm_out_dim,
        graph_hidden=args.graph_hidden,
        graph_layers=args.graph_layers,
        graph_heads=args.graph_heads,
        seq_dim=args.seq_dim,
        attn_heads=args.attn_heads,
        seq_fusion=args.seq_fusion,
        graph_fusion=args.graph_fusion,
        seq_pool_mode=args.seq_pool_mode,
        graph_pool_mode=args.graph_pool_mode,
        mode=args.model_mode,
        seq_input=args.seq_input,
        graph_readout_mode=args.graph_readout_mode,
        graph_layer_fusion=args.graph_layer_fusion,
        graph_edge_mlp=args.graph_edge_mlp,
        graph_dropout=args.graph_dropout,
        graph_attn_dropout=args.graph_attn_dropout,
        graph_attn_impl=args.graph_attn_impl,
        graph_fusion_gate=args.graph_fusion_gate,
        graph_head_hidden=args.graph_head_hidden,
        graph_head_depth=args.graph_head_depth,
        graph_head_dropout=args.graph_head_dropout,
        hybrid_head_hidden=args.hybrid_head_hidden,
        hybrid_head_depth=args.hybrid_head_depth,
        hybrid_head_dropout=args.hybrid_head_dropout,
        seq_head_hidden=args.seq_head_hidden,
        seq_head_depth=args.seq_head_depth,
        seq_head_dropout=args.seq_head_dropout,
        hybrid_residual_scale=args.hybrid_residual_scale,
        graph_local_gnn_type=args.graph_local_gnn_type,
        graph_global_model_type=args.graph_global_model_type,
    ).to(device)


def _make_projection_head(in_dim: int, out_dim: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(in_dim, in_dim),
        nn.ReLU(),
        nn.Linear(in_dim, out_dim),
    )


def _cross_modal_contrastive_loss(
    seq_proj: torch.Tensor,
    graph_proj: torch.Tensor,
    temp: float,
    seq_queue: torch.Tensor | None = None,
    graph_queue: torch.Tensor | None = None,
) -> torch.Tensor:
    bsz = seq_proj.size(0)
    labels = torch.arange(bsz, device=seq_proj.device)

    graph_bank = graph_proj if graph_queue is None or graph_queue.numel() == 0 else torch.cat([graph_proj, graph_queue], dim=0)
    seq_bank = seq_proj if seq_queue is None or seq_queue.numel() == 0 else torch.cat([seq_proj, seq_queue], dim=0)

    logits_sg = (seq_proj @ graph_bank.t()) / temp
    logits_gs = (graph_proj @ seq_bank.t()) / temp

    loss_sg = F.cross_entropy(logits_sg, labels)
    loss_gs = F.cross_entropy(logits_gs, labels)
    return 0.5 * (loss_sg + loss_gs)


def _pearson_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Differentiable 1-corr loss for batch-level ranking alignment."""
    x = pred.view(-1)
    y = target.view(-1)
    if x.numel() < 2:
        return x.new_tensor(0.0)
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        return x.new_tensor(0.0)
    x = x - x.mean()
    y = y - y.mean()
    x_var = torch.sum(x * x)
    y_var = torch.sum(y * y)
    if x_var <= eps or y_var <= eps:
        return x.new_tensor(0.0)
    denom = torch.sqrt(x_var * y_var).clamp_min(eps)
    corr = torch.sum(x * y) / denom
    corr = torch.clamp(corr, min=-1.0, max=1.0)
    if not torch.isfinite(corr):
        return x.new_tensor(0.0)
    return 1.0 - corr


def _count_truncations(samples: Iterable[dict], max_len: int) -> int:
    count = 0
    for sample in samples:
        if len(sample["light_seq"]) > max_len:
            count += 1
        if len(sample["heavy_seq"]) > max_len:
            count += 1
        if len(sample["antigen_seq"]) > max_len:
            count += 1
    return count


def _compute_fold_max_len(train_set, max_len_cap: int) -> Tuple[int, int]:
    raw_max = 0
    for sample in train_set:
        raw_max = max(raw_max, len(sample["light_seq"]))
        raw_max = max(raw_max, len(sample["heavy_seq"]))
        raw_max = max(raw_max, len(sample["antigen_seq"]))
    fold_max = min(raw_max, max_len_cap)
    return fold_max, raw_max


def _seed_worker(worker_id: int):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _infer_aaindex_dim(graph_batch) -> int:
    if hasattr(graph_batch, "aaindex_dim"):
        val = graph_batch.aaindex_dim
        if torch.is_tensor(val):
            return int(val.flatten()[0].item())
        return int(val)
    x_dim = int(graph_batch.x.size(-1))
    return max(0, x_dim - 20 - 3 - 1)


def _antigen_interface_positions(graph_batch, cutoff: float) -> List[List[int]]:
    x = graph_batch.x
    pos = graph_batch.pos
    batch = graph_batch.batch
    aaindex_dim = _infer_aaindex_dim(graph_batch)
    start = 20 + aaindex_dim
    chain_onehot = x[:, start:start + 3]
    is_ag = chain_onehot[:, 2] > 0.5
    is_ab = (chain_onehot[:, 0] > 0.5) | (chain_onehot[:, 1] > 0.5)
    num_graphs = int(graph_batch.num_graphs)
    positions = []
    for g in range(num_graphs):
        idx = (batch == g).nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            positions.append([])
            continue
        ag_idx = idx[is_ag[idx]]
        ab_idx = idx[is_ab[idx]]
        if ag_idx.numel() == 0 or ab_idx.numel() == 0:
            positions.append([])
            continue
        ag_idx = ag_idx.sort().values
        dists = torch.cdist(pos[ag_idx], pos[ab_idx])
        interface_mask = (dists <= cutoff).any(dim=1)
        seq_idx = torch.arange(ag_idx.numel(), device=pos.device)
        positions.append(seq_idx[interface_mask].tolist())
    return positions


def _build_antigen_crop_masks(interface_positions, multi_specs, max_len: int, seq_lens=None):
    all_masks = []
    for positions, specs, seq_len in zip(
        interface_positions,
        multi_specs,
        seq_lens or [None] * len(multi_specs),
    ):
        if not positions:
            all_masks.append(None)
            continue
        if seq_len is not None:
            positions = [p for p in positions if int(p) < int(seq_len)]
        pos_set = set(int(p) for p in positions)
        crop_masks = []
        for (_, start, end, _) in specs:
            mask = torch.zeros((max_len,), dtype=torch.bool)
            for p in pos_set:
                if start <= p < end:
                    mask[p - start] = True
            if not mask.any():
                mask[:] = True
            crop_masks.append(mask)
        all_masks.append(torch.stack(crop_masks, dim=0))
    return all_masks


def _interface_biased_multicrops(
    seq: str,
    max_len: int,
    k: int,
    mode: str,
    seed: int,
    interface_positions: List[int] | None,
) -> List[Tuple[str, int, int]]:
    seq = seq or ""
    n = len(seq)
    if n <= max_len or k <= 1:
        if interface_positions and n > max_len:
            pos = random.Random(seed).choice(interface_positions)
            pos = max(0, min(int(pos), n - 1))
            start = max(0, min(pos - max_len // 2, n - max_len))
            end = start + max_len
            return [(seq[start:end], start, end)]
        crop, start, end = get_crop(seq, max_len, mode, seed, train=True)
        return [(crop, start, end)]

    crops = get_multicrops(seq, max_len, k, mode, seed, train=True)
    if interface_positions:
        pos = random.Random(seed + 999).choice(interface_positions)
        pos = max(0, min(int(pos), n - 1))
        start = max(0, min(pos - max_len // 2, n - max_len))
        end = start + max_len
        crops[0] = (seq[start:end], start, end)
    return crops


def _train_one_fold(
    args,
    device: torch.device,
    train_set,
    val_set,
    test_set,
    all_ids,
    seqs_map,
    esm: nn.Module | None,
    seq_embedders: dict | None,
    fold_idx: int | None = None,
    metrics_path: str = "",
    wandb_run=None,
    fold_dir: Path | None = None,
) -> Tuple[float, float]:
    fold_max_len, raw_max_len = _compute_fold_max_len(train_set, args.max_len)
    if raw_max_len > args.max_len:
        train_trunc = _count_truncations(train_set, fold_max_len)
        log(
            f"Warning: fold max length {raw_max_len} exceeds --max-len {args.max_len}; "
            f"truncating {train_trunc} train sequences.",
            print_also=True,
        )
    val_trunc = _count_truncations(val_set, fold_max_len)
    if val_trunc > 0:
        log(
            f"Info: truncating {val_trunc} val sequences to fold max length {fold_max_len}.",
            print_also=True,
        )

    aaindex = None
    if args.model_mode != "graph" and args.seq_input != "esm":
        aaindex = seq_aaindex_dict(all_ids, args.seq_path, max_len=fold_max_len, seqs=seqs_map)
    loader_gen = torch.Generator()
    loader_gen.manual_seed(args.seed)
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_batch,
        generator=loader_gen,
        worker_init_fn=_seed_worker,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_batch,
        generator=loader_gen,
        worker_init_fn=_seed_worker,
    )

    finetune_esm = args.esm_finetune_layers > 0
    esm_cache_l = None
    esm_cache_h = None
    esm_cache_ag = None
    if args.model_mode != "graph" and args.seq_input != "aa":
        if seq_embedders is None:
            raise ValueError("Sequence embedders are required for seq/hybrid modes")
        if finetune_esm:
            unique_embedders = {id(seq_embedders["light"]), id(seq_embedders["heavy"]), id(seq_embedders["antigen"])}
            if len(unique_embedders) != 1:
                raise ValueError(
                    "esm_finetune_layers > 0 is only supported when all chains share one PLM. "
                    "Set --esm-finetune-layers 0 for split antibody/antigen PLMs."
                )
        esm_cache_l = ResidueEmbedderCache(
            seq_embedders["light"],
            max_len=fold_max_len,
            use_cache=not finetune_esm,
            detach=not finetune_esm,
        )
        esm_cache_h = ResidueEmbedderCache(
            seq_embedders["heavy"],
            max_len=fold_max_len,
            use_cache=not finetune_esm,
            detach=not finetune_esm,
        )
        esm_cache_ag = ResidueEmbedderCache(
            seq_embedders["antigen"],
            max_len=fold_max_len,
            use_cache=not finetune_esm,
            detach=not finetune_esm,
        )
    model = _build_model(args, device)
    _maybe_init_model_from_single_ckpt(args, model, esm)
    _maybe_init_hybrid_from_component_ckpts(args, model, esm)
    contrastive_enabled = args.contrastive_weight > 0.0 and args.model_mode == "hybrid"
    if args.contrastive_weight > 0.0 and args.model_mode != "hybrid":
        log("Warning: contrastive loss is currently supported in hybrid mode only; disabling it.", print_also=True)
    contrastive_heads = None
    seq_queue = None
    graph_queue = None
    contrastive_steps = 0
    if contrastive_enabled:
        contrastive_heads = nn.ModuleDict(
            {
                "seq": _make_projection_head(args.seq_dim, args.contrastive_proj_dim),
                "graph": _make_projection_head(args.seq_dim, args.contrastive_proj_dim),
            }
        ).to(device)
        seq_queue = torch.empty((0, args.contrastive_proj_dim), device=device)
        graph_queue = torch.empty((0, args.contrastive_proj_dim), device=device)
        log(
            "Contrastive training enabled "
            f"(weight={args.contrastive_weight:.3f}, temp={args.contrastive_temp:.3f}, "
            f"queue={args.contrastive_queue_size}).",
            print_also=True,
        )
    param_groups = [{"params": model.parameters(), "lr": args.lr}]
    if contrastive_enabled and contrastive_heads is not None:
        param_groups.append({"params": contrastive_heads.parameters(), "lr": args.lr})
    if finetune_esm and args.model_mode != "graph":
        esm_params = [p for p in esm.parameters() if p.requires_grad]
        esm_lr = args.esm_lr if args.esm_lr is not None else args.lr * 0.1
        param_groups.append({"params": esm_params, "lr": esm_lr})
        optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
    if args.loss_fn == "huber":
        criterion = nn.SmoothL1Loss(beta=args.huber_delta)
    else:
        criterion = nn.L1Loss()

    if args.model_mode == "seq" and (args.antigen_pool_mode == "interface" or args.antigen_interface_crop):
        log(
            "Warning: antigen interface options are disabled in seq-only mode.",
            print_also=True,
        )

    if metrics_path:
        with open(metrics_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "epoch",
                "train_l1",
                "val_l1",
                "val_rmse",
                "val_mae",
                "val_r2",
                "val_pearson",
                "val_spearman",
            ])

    y_train = torch.tensor([s["y"] for s in train_set], dtype=torch.float32)
    norm_min, norm_max = compute_norm(y_train, args.target_norm)

    best_rmse = float("inf")
    best_p = float("-inf")
    best_epoch = 0
    last_rmse = 0.0
    last_p = 0.0
    best_state_dict = None
    epochs_no_improve = 0
    last_epoch = 0
    accum_steps = max(1, int(args.grad_accum_steps))
    if accum_steps > 1:
        log(f"Gradient accumulation enabled: grad-accum-steps={accum_steps}", print_also=True)
    for epoch in range(args.num_epochs):
        last_epoch = epoch + 1
        model.train()
        train_losses = []
        train_contrastive_losses = []
        logged_train_interface = False
        logged_val_interface = False
        optimizer.zero_grad(set_to_none=True)
        num_train_batches = len(train_loader)
        for batch_idx, batch in enumerate(train_loader):
            graph_batch = batch["graph_batch"].to(device) if args.model_mode != "seq" else None
            if args.model_mode == "graph":
                y = normalize_y(batch["y"].to(device), norm_min, norm_max, args.target_norm)
                pred = model(graph_batch, split="train").view(-1)
                reg_loss = criterion(pred, y)
                if not torch.isfinite(reg_loss):
                    optimizer.zero_grad(set_to_none=True)
                    continue
                loss = reg_loss
                if args.mse_loss_weight > 0:
                    mse_term = F.mse_loss(pred, y)
                    if torch.isfinite(mse_term):
                        loss = loss + args.mse_loss_weight * mse_term
                if args.pearson_loss_weight > 0:
                    p_term = _pearson_loss(pred, y)
                    if torch.isfinite(p_term):
                        loss = loss + args.pearson_loss_weight * p_term
                if not torch.isfinite(loss):
                    optimizer.zero_grad(set_to_none=True)
                    continue
                loss_to_backprop = loss / accum_steps
                loss_to_backprop.backward()
                if ((batch_idx + 1) % accum_steps == 0) or ((batch_idx + 1) == num_train_batches):
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                train_losses.append(reg_loss.item())
                continue
            crops_l = []
            crops_h = []
            ag_multi = []
            interface_positions = None
            ag_interface_masks = None
            use_interface = (args.antigen_pool_mode == "interface") and (args.model_mode != "seq")
            if use_interface:
                interface_positions = _antigen_interface_positions(graph_batch, args.interface_cutoff)
            for idx, lseq, hseq, aseq, lid, hid, aid, ag_pos in zip(
                batch["indices"],
                batch["light_seqs"],
                batch["heavy_seqs"],
                batch["antigen_seqs"],
                batch["light_ids"],
                batch["heavy_ids"],
                batch["antigen_ids"],
                interface_positions or [None] * len(batch["indices"]),
            ):
                base_seed = args.seed + epoch * 100000 + int(idx)
                l_crop = get_crop(lseq, fold_max_len, args.crop_mode_train, base_seed + 11, train=True)
                h_crop = get_crop(hseq, fold_max_len, args.crop_mode_train, base_seed + 17, train=True)
                if args.antigen_interface_crop and args.model_mode != "seq":
                    ag_crops = _interface_biased_multicrops(
                        aseq,
                        fold_max_len,
                        args.antigen_crops,
                        args.antigen_crop_mode_train,
                        base_seed + 23,
                        ag_pos,
                    )
                else:
                    ag_crops = get_multicrops(
                        aseq,
                        fold_max_len,
                        args.antigen_crops,
                        args.antigen_crop_mode_train,
                        base_seed + 23,
                        train=True,
                    )
                crops_l.append((lid, l_crop[1], l_crop[2], l_crop[0]))
                crops_h.append((hid, h_crop[1], h_crop[2], h_crop[0]))
                ag_multi.append([(aid, s, e, c) for c, s, e in ag_crops])

            if args.seq_input != "esm":
                if args.seq_input != "esm":
                    aa_l = _crop_aa_batch(aaindex, batch["light_ids"], crops_l, fold_max_len).to(device)
                    aa_h = _crop_aa_batch(aaindex, batch["heavy_ids"], crops_h, fold_max_len).to(device)
                else:
                    aa_l = aa_h = None
            else:
                aa_l = aa_h = None
            if interface_positions is not None:
                ag_interface_masks = _build_antigen_crop_masks(
                    interface_positions,
                    ag_multi,
                    fold_max_len,
                    seq_lens=[len(s) for s in batch["antigen_seqs"]],
                )
                if args.log_interface_mask and not logged_train_interface and ag_interface_masks:
                    kept = []
                    total = []
                    none_count = 0
                    total_specs = 0
                    for specs in ag_interface_masks:
                        total_specs += 1
                        if specs is None:
                            none_count += 1
                            continue
                        mask_any = None
                        for mask in specs:
                            mask_any = mask if mask_any is None else (mask_any | mask)
                        if mask_any is not None:
                            kept.append(int(mask_any.sum().item()))
                            total.append(int(mask_any.numel()))
                    kept_mean = float(np.mean(kept)) if kept else 0.0
                    total_mean = float(np.mean(total)) if total else 0.0
                    frac = (kept_mean / total_mean) if total_mean > 0 else 0.0
                    log(
                        f"Interface mask (train epoch {epoch+1}): mean kept {kept_mean:.1f}/{total_mean:.1f} "
                        f"({frac:.2%}), none {none_count}/{total_specs}",
                        print_also=True,
                    )
                    logged_train_interface = True
            if args.seq_input != "esm":
                aa_ag, aa_mask_ag = _pool_aa_multicrop(
                    aaindex,
                    batch["antigen_ids"],
                    ag_multi,
                    fold_max_len,
                    interface_masks=ag_interface_masks,
                )
                aa_ag = aa_ag.to(device)
                aa_mask_ag = aa_mask_ag.to(device)

                aa_mask_l = (aa_l.abs().sum(dim=-1) > 0)
                aa_mask_h = (aa_h.abs().sum(dim=-1) > 0)
            else:
                aa_ag = aa_mask_ag = None
                aa_mask_l = aa_mask_h = None

            if args.seq_input != "aa":
                esm_l, esm_mask_l = esm_cache_l.embed_crops(crops_l)
                esm_h, esm_mask_h = esm_cache_h.embed_crops(crops_h)
                esm_ag, esm_mask_ag = _embed_multicrops(
                    esm_cache_ag,
                    ag_multi,
                    fold_max_len,
                    interface_masks=ag_interface_masks,
                )
                esm_l = esm_l.to(device)
                esm_h = esm_h.to(device)
                esm_ag = esm_ag.to(device)
                esm_mask_l = esm_mask_l.to(device)
                esm_mask_h = esm_mask_h.to(device)
                esm_mask_ag = esm_mask_ag.to(device)
            else:
                esm_l = esm_h = esm_ag = None
                esm_mask_l = esm_mask_h = esm_mask_ag = None

            y = normalize_y(batch["y"].to(device), norm_min, norm_max, args.target_norm)

            output = model(
                graph_batch,
                aa_l, aa_h, aa_ag,
                esm_l, esm_h, esm_ag,
                aa_mask_l, aa_mask_h, aa_mask_ag,
                esm_mask_l, esm_mask_h, esm_mask_ag,
                split="train",
                return_features=contrastive_enabled,
            )
            if contrastive_enabled:
                pred, features = output
            else:
                pred = output
                features = None
            pred = pred.view(-1)
            reg_loss = criterion(pred, y)
            if not torch.isfinite(reg_loss):
                optimizer.zero_grad(set_to_none=True)
                continue
            aux_loss = reg_loss
            if args.mse_loss_weight > 0:
                mse_term = F.mse_loss(pred, y)
                if torch.isfinite(mse_term):
                    aux_loss = aux_loss + args.mse_loss_weight * mse_term
            if args.pearson_loss_weight > 0:
                p_term = _pearson_loss(pred, y)
                if torch.isfinite(p_term):
                    aux_loss = aux_loss + args.pearson_loss_weight * p_term
            if contrastive_enabled and features is not None:
                seq_repr = features["seq_repr"]
                graph_repr = features["graph_repr"]
                if seq_repr is None or graph_repr is None:
                    contrastive_loss = torch.tensor(0.0, device=device)
                else:
                    seq_proj = F.normalize(contrastive_heads["seq"](seq_repr), dim=-1)
                    graph_proj = F.normalize(contrastive_heads["graph"](graph_repr), dim=-1)
                    if contrastive_steps >= args.contrastive_warmup_steps:
                        contrastive_loss = _cross_modal_contrastive_loss(
                            seq_proj,
                            graph_proj,
                            temp=args.contrastive_temp,
                            seq_queue=seq_queue,
                            graph_queue=graph_queue,
                        )
                    else:
                        contrastive_loss = torch.tensor(0.0, device=device)
                    seq_queue = torch.cat([seq_queue, seq_proj.detach()], dim=0)
                    graph_queue = torch.cat([graph_queue, graph_proj.detach()], dim=0)
                    if seq_queue.size(0) > args.contrastive_queue_size:
                        seq_queue = seq_queue[-args.contrastive_queue_size :]
                    if graph_queue.size(0) > args.contrastive_queue_size:
                        graph_queue = graph_queue[-args.contrastive_queue_size :]
                loss = aux_loss + args.contrastive_weight * contrastive_loss
                train_contrastive_losses.append(float(contrastive_loss.detach().item()))
                contrastive_steps += 1
            else:
                loss = aux_loss
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                continue
            loss_to_backprop = loss / accum_steps
            loss_to_backprop.backward()
            if ((batch_idx + 1) % accum_steps == 0) or ((batch_idx + 1) == num_train_batches):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            train_losses.append(reg_loss.item())

        model.eval()
        val_losses = []
        preds = []
        truths = []
        with torch.no_grad():
            for batch in val_loader:
                graph_batch = batch["graph_batch"].to(device) if args.model_mode != "seq" else None
                if args.model_mode == "graph":
                    y = normalize_y(batch["y"].to(device), norm_min, norm_max, args.target_norm)
                    pred = model(graph_batch, split="val").view(-1)
                    loss = criterion(pred, y)
                    val_losses.append(loss.item())
                    preds.append(pred.detach().cpu())
                    truths.append(y.detach().cpu())
                    continue
                crops_l = []
                crops_h = []
                ag_multi = []
                interface_positions = None
                ag_interface_masks = None
                use_interface = (args.antigen_pool_mode == "interface") and (args.model_mode != "seq")
                if use_interface:
                    interface_positions = _antigen_interface_positions(graph_batch, args.interface_cutoff)
                for idx, lseq, hseq, aseq, lid, hid, aid in zip(
                    batch["indices"],
                    batch["light_seqs"],
                    batch["heavy_seqs"],
                    batch["antigen_seqs"],
                    batch["light_ids"],
                    batch["heavy_ids"],
                    batch["antigen_ids"],
                ):
                    base_seed = args.seed + int(idx)
                    l_crop = get_crop(lseq, fold_max_len, args.crop_mode_val, base_seed + 11, train=False)
                    h_crop = get_crop(hseq, fold_max_len, args.crop_mode_val, base_seed + 17, train=False)
                    ag_crops = get_multicrops(
                        aseq,
                        fold_max_len,
                        args.antigen_crops,
                        args.antigen_crop_mode_val,
                        base_seed + 23,
                        train=False,
                    )
                    crops_l.append((lid, l_crop[1], l_crop[2], l_crop[0]))
                    crops_h.append((hid, h_crop[1], h_crop[2], h_crop[0]))
                    ag_multi.append([(aid, s, e, c) for c, s, e in ag_crops])

                if args.seq_input != "esm":
                    aa_l = _crop_aa_batch(aaindex, batch["light_ids"], crops_l, fold_max_len).to(device)
                    aa_h = _crop_aa_batch(aaindex, batch["heavy_ids"], crops_h, fold_max_len).to(device)
                else:
                    aa_l = aa_h = None
                if interface_positions is not None:
                    ag_interface_masks = _build_antigen_crop_masks(
                        interface_positions,
                        ag_multi,
                        fold_max_len,
                        seq_lens=[len(s) for s in batch["antigen_seqs"]],
                    )
                    if args.log_interface_mask and not logged_val_interface and ag_interface_masks:
                        kept = []
                        total = []
                        none_count = 0
                        total_specs = 0
                        for specs in ag_interface_masks:
                            total_specs += 1
                            if specs is None:
                                none_count += 1
                                continue
                            mask_any = None
                            for mask in specs:
                                mask_any = mask if mask_any is None else (mask_any | mask)
                            if mask_any is not None:
                                kept.append(int(mask_any.sum().item()))
                                total.append(int(mask_any.numel()))
                        kept_mean = float(np.mean(kept)) if kept else 0.0
                        total_mean = float(np.mean(total)) if total else 0.0
                        frac = (kept_mean / total_mean) if total_mean > 0 else 0.0
                        log(
                            f"Interface mask (val epoch {epoch+1}): mean kept {kept_mean:.1f}/{total_mean:.1f} "
                            f"({frac:.2%}), none {none_count}/{total_specs}",
                            print_also=True,
                        )
                        logged_val_interface = True
                if args.seq_input != "esm":
                    aa_ag, aa_mask_ag = _pool_aa_multicrop(
                        aaindex,
                        batch["antigen_ids"],
                        ag_multi,
                        fold_max_len,
                        interface_masks=ag_interface_masks,
                    )
                    aa_ag = aa_ag.to(device)
                    aa_mask_ag = aa_mask_ag.to(device)

                    aa_mask_l = (aa_l.abs().sum(dim=-1) > 0)
                    aa_mask_h = (aa_h.abs().sum(dim=-1) > 0)
                else:
                    aa_ag = aa_mask_ag = None
                    aa_mask_l = aa_mask_h = None

                if args.seq_input != "aa":
                    esm_l, esm_mask_l = esm_cache_l.embed_crops(crops_l)
                    esm_h, esm_mask_h = esm_cache_h.embed_crops(crops_h)
                    esm_ag, esm_mask_ag = _embed_multicrops(
                        esm_cache_ag,
                        ag_multi,
                        fold_max_len,
                        interface_masks=ag_interface_masks,
                    )
                    esm_l = esm_l.to(device)
                    esm_h = esm_h.to(device)
                    esm_ag = esm_ag.to(device)
                    esm_mask_l = esm_mask_l.to(device)
                    esm_mask_h = esm_mask_h.to(device)
                    esm_mask_ag = esm_mask_ag.to(device)
                else:
                    esm_l = esm_h = esm_ag = None
                    esm_mask_l = esm_mask_h = esm_mask_ag = None

                y = normalize_y(batch["y"].to(device), norm_min, norm_max, args.target_norm)

                pred = model(
                    graph_batch,
                    aa_l, aa_h, aa_ag,
                    esm_l, esm_h, esm_ag,
                    aa_mask_l, aa_mask_h, aa_mask_ag,
                    esm_mask_l, esm_mask_h, esm_mask_ag,
                    split="val",
                ).view(-1)
                loss = criterion(pred, y)
                val_losses.append(loss.item())

                preds.append(pred.detach().cpu())
                truths.append(y.detach().cpu())

        pred_all = torch.cat(preds, dim=0)
        truth_all = torch.cat(truths, dim=0)
        rmse, mae, r2, p, s = eval_metrics(pred_all, truth_all, norm_min, norm_max, args.target_norm)
        last_rmse = rmse
        last_p = p
        prev_best_rmse = best_rmse
        prev_best_p = best_p
        if args.best_model_metric == "pearson":
            improved = p > (prev_best_p + args.early_stop_min_delta)
        else:
            improved = rmse < (prev_best_rmse - args.early_stop_min_delta)
        if improved:
            best_rmse = rmse
            best_p = p
            best_epoch = epoch + 1
            best_state_dict = copy.deepcopy(model.state_dict())
            if fold_dir is not None:
                _save_checkpoint(
                    fold_dir / "checkpoint_best.pt",
                    model,
                    optimizer,
                    best_epoch,
                    best_rmse,
                    best_p,
                    args,
                    fold_idx,
                    norm_min,
                    norm_max,
                    esm=esm,
                )

        if wandb_run is not None:
            prefix = f"fold{fold_idx}/" if fold_idx is not None else ""
            step_base = (fold_idx or 0) * args.num_epochs
            wandb_run.log(
                {
                    f"{prefix}train_l1": float(np.mean(train_losses)),
                    f"{prefix}val_l1": float(np.mean(val_losses)),
                    f"{prefix}val_rmse": rmse,
                    f"{prefix}val_mae": mae,
                    f"{prefix}val_r2": r2,
                    f"{prefix}val_pearson": p,
                    f"{prefix}val_spearman": s,
                },
                step=step_base + epoch + 1,
            )

        log_line = (
            f"Epoch {epoch+1}: train_l1={np.mean(train_losses):.6f} "
            f"val_l1={np.mean(val_losses):.6f} rmse={rmse:.4f} mae={mae:.4f} "
            f"r2={r2:.4f} p={p:.4f} s={s:.4f}"
        )
        if contrastive_enabled and train_contrastive_losses:
            log_line += f" train_contrastive={np.mean(train_contrastive_losses):.6f}"
        if fold_idx is not None:
            log_line = f"[fold {fold_idx}] " + log_line
        log(log_line, print_also=True)

        if metrics_path:
            with open(metrics_path, "a", newline="") as f:
                w = csv.writer(f)
                w.writerow([
                    epoch + 1,
                    np.mean(train_losses),
                    np.mean(val_losses),
                    rmse,
                    mae,
                    r2,
                    p,
                    s,
                ])

        if args.early_stop_metric == "pearson":
            es_improved = p > (prev_best_p + args.early_stop_min_delta)
        else:
            es_improved = rmse < (prev_best_rmse - args.early_stop_min_delta)
        if es_improved:
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
        if args.early_stop_patience > 0 and epochs_no_improve >= args.early_stop_patience:
            stop_line = (
                f"Early stopping triggered at epoch {epoch+1} "
                f"(patience={args.early_stop_patience}, min_delta={args.early_stop_min_delta}, "
                f"metric={args.early_stop_metric})."
            )
            if fold_idx is not None:
                stop_line = f"[fold {fold_idx}] " + stop_line
            log(stop_line, print_also=True)
            break

    best_line = (
        f"Best fold RMSE={best_rmse:.4f} Pearson={best_p:.4f} "
        f"at epoch {best_epoch} (select={args.best_model_metric})"
    )
    if best_rmse == float("inf"):
        best_rmse = last_rmse
        best_p = last_p
        best_epoch = last_epoch if last_epoch > 0 else args.num_epochs
        best_line = (
            f"Best fold RMSE={best_rmse:.4f} Pearson={best_p:.4f} "
            f"at epoch {best_epoch} (no epoch matched best-epoch-mod)"
        )
    if fold_idx is not None:
        best_line = f"[fold {fold_idx}] " + best_line
    log(best_line, print_also=True)
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
    test_rmse = None
    test_mae = None
    test_r2 = None
    test_p = None
    if test_set is not None:
        test_rmse, test_mae, test_r2, test_p, test_s = _eval_one_fold(
            args,
            device,
            train_set,
            test_set,
            all_ids,
            seqs_map,
            esm,
            seq_embedders,
            model,
        )
        test_line = (
            f"Test: rmse={test_rmse:.4f} mae={test_mae:.4f} "
            f"r2={test_r2:.4f} p={test_p:.4f} s={test_s:.4f}"
        )
        if fold_idx is not None:
            test_line = f"[fold {fold_idx}] " + test_line
        log(test_line, print_also=True)
    if wandb_run is not None:
        prefix = f"fold{fold_idx}/" if fold_idx is not None else ""
        payload = {
            f"{prefix}best_rmse": best_rmse,
            f"{prefix}best_pearson": best_p,
            f"{prefix}best_epoch": best_epoch,
            f"{prefix}fold_max_len": fold_max_len,
        }
        if test_rmse is not None:
            payload.update(
                {
                    f"{prefix}test_rmse": test_rmse,
                    f"{prefix}test_mae": test_mae,
                    f"{prefix}test_r2": test_r2,
                    f"{prefix}test_pearson": test_p,
                    f"{prefix}test_spearman": test_s,
                }
            )
        wandb_run.log(payload)
    if fold_dir is not None:
        _save_checkpoint(
            fold_dir / "checkpoint_last.pt",
            model,
            optimizer,
            last_epoch if last_epoch > 0 else args.num_epochs,
            best_rmse,
            best_p,
            args,
            fold_idx,
            norm_min,
            norm_max,
            esm=esm,
        )
        if test_rmse is not None:
            _write_json(
                fold_dir / "test_metrics.json",
                {
                    "rmse": test_rmse,
                    "mae": test_mae,
                    "r2": test_r2,
                    "pearson": test_p,
                    "spearman": test_s,
                },
            )
    return best_rmse, best_p

def _eval_one_fold(
    args,
    device: torch.device,
    train_set,
    val_set,
    all_ids,
    seqs_map,
    esm: nn.Module | None,
    seq_embedders: dict | None,
    model: HybridGraphMamba,
) -> Tuple[float, float, float, float, float]:
    fold_max_len, raw_max_len = _compute_fold_max_len(train_set, args.max_len)
    if raw_max_len > args.max_len:
        val_trunc = _count_truncations(val_set, fold_max_len)
        if val_trunc > 0:
            log(
                f"Info: truncating {val_trunc} val sequences to fold max length {fold_max_len}.",
                print_also=True,
            )

    aaindex = None
    if args.model_mode != "graph" and args.seq_input != "esm":
        aaindex = seq_aaindex_dict(all_ids, args.seq_path, max_len=fold_max_len, seqs=seqs_map)

    esm_cache_l = None
    esm_cache_h = None
    esm_cache_ag = None
    if args.model_mode != "graph" and args.seq_input != "aa":
        if seq_embedders is None:
            raise ValueError("Sequence embedders are required for seq/hybrid modes")
        esm_cache_l = ResidueEmbedderCache(
            seq_embedders["light"],
            max_len=fold_max_len,
            use_cache=True,
            detach=True,
        )
        esm_cache_h = ResidueEmbedderCache(
            seq_embedders["heavy"],
            max_len=fold_max_len,
            use_cache=True,
            detach=True,
        )
        esm_cache_ag = ResidueEmbedderCache(
            seq_embedders["antigen"],
            max_len=fold_max_len,
            use_cache=True,
            detach=True,
        )

    loader_gen = torch.Generator()
    loader_gen.manual_seed(args.seed)
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_batch,
        generator=loader_gen,
        worker_init_fn=_seed_worker,
    )

    y_train = torch.tensor([s["y"] for s in train_set], dtype=torch.float32)
    norm_min, norm_max = compute_norm(y_train, args.target_norm)

    model.eval()
    val_losses = []
    preds = []
    truths = []
    eval_indices: List[int] = []
    if args.loss_fn == "huber":
        criterion = nn.SmoothL1Loss(beta=args.huber_delta)
    else:
        criterion = nn.L1Loss()
    with torch.no_grad():
        for batch in val_loader:
            graph_batch = batch["graph_batch"].to(device) if args.model_mode != "seq" else None
            if args.model_mode == "graph":
                y = normalize_y(batch["y"].to(device), norm_min, norm_max, args.target_norm)
                pred = model(graph_batch, split="val").view(-1)
                loss = criterion(pred, y)
                val_losses.append(loss.item())
                preds.append(pred.detach().cpu())
                truths.append(y.detach().cpu())
                eval_indices.extend([int(i) for i in batch["indices"]])
                continue

            crops_l = []
            crops_h = []
            ag_multi = []
            interface_positions = None
            ag_interface_masks = None
            use_interface = (args.antigen_pool_mode == "interface") and (args.model_mode != "seq")
            if use_interface:
                interface_positions = _antigen_interface_positions(graph_batch, args.interface_cutoff)
            for idx, lseq, hseq, aseq, lid, hid, aid in zip(
                batch["indices"],
                batch["light_seqs"],
                batch["heavy_seqs"],
                batch["antigen_seqs"],
                batch["light_ids"],
                batch["heavy_ids"],
                batch["antigen_ids"],
            ):
                base_seed = args.seed + int(idx)
                l_crop = get_crop(lseq, fold_max_len, args.crop_mode_val, base_seed + 11, train=False)
                h_crop = get_crop(hseq, fold_max_len, args.crop_mode_val, base_seed + 17, train=False)
                ag_crops = get_multicrops(
                    aseq,
                    fold_max_len,
                    args.antigen_crops,
                    args.antigen_crop_mode_val,
                    base_seed + 23,
                    train=False,
                )
                crops_l.append((lid, l_crop[1], l_crop[2], l_crop[0]))
                crops_h.append((hid, h_crop[1], h_crop[2], h_crop[0]))
                ag_multi.append([(aid, s, e, c) for c, s, e in ag_crops])

            if args.seq_input != "esm":
                aa_l = _crop_aa_batch(aaindex, batch["light_ids"], crops_l, fold_max_len).to(device)
                aa_h = _crop_aa_batch(aaindex, batch["heavy_ids"], crops_h, fold_max_len).to(device)
            else:
                aa_l = aa_h = None

            if interface_positions is not None:
                ag_interface_masks = _build_antigen_crop_masks(
                    interface_positions,
                    ag_multi,
                    fold_max_len,
                    seq_lens=[len(s) for s in batch["antigen_seqs"]],
                )

            if args.seq_input != "esm":
                aa_ag, aa_mask_ag = _pool_aa_multicrop(
                    aaindex,
                    batch["antigen_ids"],
                    ag_multi,
                    fold_max_len,
                    interface_masks=ag_interface_masks,
                )
                aa_ag = aa_ag.to(device)
                aa_mask_ag = aa_mask_ag.to(device)
                aa_mask_l = (aa_l.abs().sum(dim=-1) > 0)
                aa_mask_h = (aa_h.abs().sum(dim=-1) > 0)
            else:
                aa_ag = aa_mask_ag = None
                aa_mask_l = aa_mask_h = None

            if args.seq_input != "aa":
                esm_l, esm_mask_l = esm_cache_l.embed_crops(crops_l)
                esm_h, esm_mask_h = esm_cache_h.embed_crops(crops_h)
                esm_ag, esm_mask_ag = _embed_multicrops(
                    esm_cache_ag,
                    ag_multi,
                    fold_max_len,
                    interface_masks=ag_interface_masks,
                )
                esm_l = esm_l.to(device)
                esm_h = esm_h.to(device)
                esm_ag = esm_ag.to(device)
                esm_mask_l = esm_mask_l.to(device)
                esm_mask_h = esm_mask_h.to(device)
                esm_mask_ag = esm_mask_ag.to(device)
            else:
                esm_l = esm_h = esm_ag = None
                esm_mask_l = esm_mask_h = esm_mask_ag = None

            y = normalize_y(batch["y"].to(device), norm_min, norm_max, args.target_norm)
            pred = model(
                graph_batch,
                aa_l, aa_h, aa_ag,
                esm_l, esm_h, esm_ag,
                aa_mask_l, aa_mask_h, aa_mask_ag,
                esm_mask_l, esm_mask_h, esm_mask_ag,
                split="val",
            ).view(-1)
            loss = criterion(pred, y)
            val_losses.append(loss.item())
            preds.append(pred.detach().cpu())
            truths.append(y.detach().cpu())
            eval_indices.extend([int(i) for i in batch["indices"]])

    pred_all = torch.cat(preds, dim=0)
    truth_all = torch.cat(truths, dim=0)
    rmse, mae, r2, p, s = eval_metrics(pred_all, truth_all, norm_min, norm_max, args.target_norm)
    if args.dump_preds_csv:
        pred_denorm = denormalize_y(pred_all, norm_min, norm_max, args.target_norm).cpu().numpy()
        truth_denorm = denormalize_y(truth_all, norm_min, norm_max, args.target_norm).cpu().numpy()
        if len(eval_indices) != len(pred_denorm):
            raise RuntimeError(
                f"Prediction dump size mismatch: indices={len(eval_indices)} preds={len(pred_denorm)}"
            )
        dump_path = Path(args.dump_preds_csv)
        dump_path.parent.mkdir(parents=True, exist_ok=True)
        with dump_path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["index", "y_true", "y_pred"])
            for idx, yt, yp in zip(eval_indices, truth_denorm, pred_denorm):
                w.writerow([idx, float(yt), float(yp)])
        log(f"Saved eval predictions to {dump_path}", print_also=True)
    log(
        f"Eval: val_l1={float(np.mean(val_losses)):.6f} rmse={rmse:.4f} "
        f"mae={mae:.4f} r2={r2:.4f} p={p:.4f} s={s:.4f}",
        print_also=True,
    )
    return rmse, mae, r2, p, s


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_args(parser)
    default_args = parser.parse_args([])
    cli_argv = sys.argv[1:]
    args = parser.parse_args()
    cli_args = args
    cli_device = args.device

    if args.eval_only:
        ckpt = _load_checkpoint(args.checkpoint)
        if "args" not in ckpt:
            raise ValueError("Checkpoint missing args; cannot reconstruct model.")
        args = argparse.Namespace(**ckpt["args"])
        # Backward-compatibility: old checkpoints may miss newly added CLI args.
        for k, v in vars(default_args).items():
            if not hasattr(args, k):
                setattr(args, k, v)
        # In eval-only mode, start from checkpoint training args, but allow
        # explicit CLI split/data overrides for reproducible re-evaluation.
        override_opts = {
            "--pairs": "pairs",
            "--graph-pt": "graph_pt",
            "--seq-path": "seq_path",
            "--split": "split",
            "--val-ratio": "val_ratio",
            "--test-ratio": "test_ratio",
            "--k-folds": "k_folds",
            "--fold-idx": "fold_idx",
            "--group-column": "group_column",
            "--metrics-csv": "metrics_csv",
            "--cv-summary-csv": "cv_summary_csv",
            "--dump-preds-csv": "dump_preds_csv",
            "--seed": "seed",
        }
        override_flags = {
            "--run-all-folds": "run_all_folds",
            "--no-group-split": "no_group_split",
            "--use-predefined-split": "use_predefined_split",
        }
        cli_set = set(cli_argv)
        for opt, attr in override_opts.items():
            if opt in cli_set:
                setattr(args, attr, getattr(cli_args, attr))
        for opt, attr in override_flags.items():
            if opt in cli_set:
                setattr(args, attr, True)

        args.device = cli_device
        args.eval_only = True
        if not hasattr(args, "checkpoint"):
            args.checkpoint = ""
        args.checkpoint = ckpt.get("checkpoint", "") or args.checkpoint

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=args.allow_nondeterministic)
    if args.allow_nondeterministic:
        log(
            "Warning: allow-nondeterministic is enabled; some GPU ops may be non-deterministic.",
            print_also=True,
        )
    if torch.cuda.is_available():
        cublas_cfg = os.environ.get("CUBLAS_WORKSPACE_CONFIG", "")
        if cublas_cfg not in {":4096:8", ":16:8"}:
            log(
                "Warning: deterministic mode is enabled but CUBLAS_WORKSPACE_CONFIG is not set. "
                "Set CUBLAS_WORKSPACE_CONFIG=:4096:8 (or :16:8) before running to avoid CUDA errors.",
                print_also=True,
            )

    use_cuda = (args.device > -1) and torch.cuda.is_available()
    device = torch.device(f"cuda:{args.device}" if use_cuda else "cpu")

    if args.best_epoch_mod < 1:
        raise ValueError("--best-epoch-mod must be >= 1")
    if args.interface_cutoff <= 0:
        raise ValueError("--interface-cutoff must be > 0")
    if args.contrastive_weight < 0:
        raise ValueError("--contrastive-weight must be >= 0")
    if args.contrastive_temp <= 0:
        raise ValueError("--contrastive-temp must be > 0")
    if args.contrastive_proj_dim < 8:
        raise ValueError("--contrastive-proj-dim must be >= 8")
    if args.contrastive_queue_size < 0:
        raise ValueError("--contrastive-queue-size must be >= 0")
    if args.contrastive_warmup_steps < 0:
        raise ValueError("--contrastive-warmup-steps must be >= 0")
    if args.huber_delta <= 0:
        raise ValueError("--huber-delta must be > 0")
    if args.pearson_loss_weight < 0:
        raise ValueError("--pearson-loss-weight must be >= 0")
    if args.mse_loss_weight < 0:
        raise ValueError("--mse-loss-weight must be >= 0")
    if args.hybrid_residual_scale < 0:
        raise ValueError("--hybrid-residual-scale must be >= 0")
    if args.grad_accum_steps <= 0:
        raise ValueError("--grad-accum-steps must be >= 1")
    if args.early_stop_patience < 0:
        raise ValueError("--early-stop-patience must be >= 0")
    if args.early_stop_min_delta < 0:
        raise ValueError("--early-stop-min-delta must be >= 0")

    wandb_run = None if args.eval_only else _maybe_init_wandb(args)
    run_dir = _prepare_run_dir(args)
    _write_json(run_dir / "hparams.json", vars(args))
    with open(run_dir / "command.txt", "w") as f:
        f.write(" ".join(sys.argv) + "\n")
    start_time = time.time()
    _write_json(run_dir / "run_start.json", {"start_time": datetime.now().isoformat()})

    dataset = HybridAbAgDataset(args.pairs, args.graph_pt, args.seq_path)
    total_len = len(dataset)
    def _resolve_groups(df, mode: str):
        chosen = mode
        if mode == "auto":
            if "cluster_id" in df.columns:
                chosen = "cluster_id"
            elif "pdb_id_base" in df.columns:
                chosen = "pdb_id_base"
            elif "sample_id" in df.columns:
                chosen = "sample_id"
            else:
                chosen = "light"
        if chosen == "cluster_id" and "cluster_id" in df.columns:
            vals = [str(x).strip().upper() for x in df["cluster_id"].tolist()]
        elif chosen == "pdb_id_base" and "pdb_id_base" in df.columns:
            vals = [str(x).strip().upper() for x in df["pdb_id_base"].tolist()]
        elif chosen == "sample_id" and "sample_id" in df.columns:
            vals = [str(x).strip().upper() for x in df["sample_id"].tolist()]
        else:
            chosen = "light"
            vals = [str(x).split("_", 1)[0].upper() for x in df["light"].tolist()]
        return vals, chosen

    groups, used_group_column = _resolve_groups(dataset.df, args.group_column)
    use_group_split = not args.no_group_split
    unique_groups = sorted(set(groups))
    predefined_train_idx = None
    predefined_test_idx = None
    if args.use_predefined_split:
        if "split" not in dataset.df.columns:
            raise ValueError("--use-predefined-split requested but pairs CSV has no 'split' column.")
        split_col = dataset.df["split"].astype(str).str.lower().str.strip()
        predefined_train_idx = np.where(split_col == "train")[0]
        predefined_test_idx = np.where(split_col == "test")[0]
        if len(predefined_train_idx) == 0:
            raise ValueError("No rows with split=train found in pairs CSV.")
        if len(predefined_test_idx) == 0:
            raise ValueError("No rows with split=test found in pairs CSV.")
    _write_json(
        run_dir / "data_summary.json",
        {
            "dataset_size": total_len,
            "unique_groups": len(unique_groups),
            "group_column": used_group_column,
            "split": args.split,
            "k_folds": args.k_folds,
            "val_ratio": args.val_ratio,
            "test_ratio": args.test_ratio,
            "use_predefined_split": bool(args.use_predefined_split),
            "predefined_train_size": int(len(predefined_train_idx)) if predefined_train_idx is not None else None,
            "predefined_test_size": int(len(predefined_test_idx)) if predefined_test_idx is not None else None,
        },
    )

    if args.split == "holdout" and args.val_ratio != 0.1:
        log("Warning: paper holdout uses val-ratio=0.1 (9:1 split).", print_also=True)
    if args.split == "kfold" and args.test_ratio > 0.0:
        log("Warning: --test-ratio is ignored in kfold mode.", print_also=True)

    test_set = None
    if args.split == "holdout":
        if args.use_predefined_split:
            if args.test_ratio > 0.0:
                log("Info: --test-ratio is ignored when --use-predefined-split is enabled.", print_also=True)
            train_pool_idx = np.array(predefined_train_idx, dtype=int)
            groups_arr = np.array(groups)
            full_train_mode = args.val_ratio <= 0.0
            if args.val_ratio <= 0.0:
                log(
                    "Info: --val-ratio <= 0 with predefined split; using full predefined train pool for both train/val.",
                    print_also=True,
                )
                train_idx = train_pool_idx
                train_set = torch.utils.data.Subset(dataset, train_idx.tolist())
                # Reuse train set as validation monitor to enable full-train final model runs.
                val_set = train_set
            if (not full_train_mode) and use_group_split:
                train_groups = groups_arr[train_pool_idx]
                if len(set(train_groups.tolist())) < 2:
                    log("Warning: not enough groups in predefined train split; falling back to random val split.", print_also=True)
                    use_group_split = False
                else:
                    gss_val = GroupShuffleSplit(
                        n_splits=1,
                        test_size=args.val_ratio,
                        random_state=args.seed + 1,
                    )
                    train_rel, val_rel = next(gss_val.split(train_pool_idx, groups=train_groups))
                    train_idx = train_pool_idx[train_rel]
                    val_idx = train_pool_idx[val_rel]
                    train_set = torch.utils.data.Subset(dataset, train_idx.tolist())
                    val_set = torch.utils.data.Subset(dataset, val_idx.tolist())
            if (not full_train_mode) and (not use_group_split):
                n_train_pool = len(train_pool_idx)
                n_val = max(1, int(args.val_ratio * n_train_pool))
                n_train = n_train_pool - n_val
                if n_train <= 0:
                    raise ValueError("val-ratio leaves no training samples in predefined train split.")
                pool_subset = torch.utils.data.Subset(dataset, train_pool_idx.tolist())
                generator = torch.Generator().manual_seed(args.seed)
                train_set, val_set = random_split(pool_subset, [n_train, n_val], generator=generator)
            test_set = torch.utils.data.Subset(dataset, predefined_test_idx.tolist())
        else:
            if args.val_ratio <= 0.0:
                raise ValueError("--val-ratio must be > 0 in holdout mode.")
            if args.test_ratio < 0.0:
                raise ValueError("--test-ratio must be >= 0.")
            if (args.val_ratio + args.test_ratio) >= 1.0:
                raise ValueError("val-ratio + test-ratio must be < 1.0")
            if use_group_split:
                if len(unique_groups) < 2:
                    log("Warning: not enough groups for group split; falling back to random split.", print_also=True)
                    use_group_split = False
                else:
                    indices = np.arange(total_len)
                    if args.test_ratio > 0.0:
                        gss_test = GroupShuffleSplit(
                            n_splits=1,
                            test_size=args.test_ratio,
                            random_state=args.seed,
                        )
                        trainval_idx, test_idx = next(gss_test.split(indices, groups=groups))
                        if args.val_ratio <= 0.0:
                            raise ValueError("--val-ratio must be > 0 when using test split.")
                        val_adjusted = args.val_ratio / (1.0 - args.test_ratio)
                        gss_val = GroupShuffleSplit(
                            n_splits=1,
                            test_size=val_adjusted,
                            random_state=args.seed + 1,
                        )
                        train_rel, val_rel = next(
                            gss_val.split(trainval_idx, groups=np.array(groups)[trainval_idx])
                        )
                        train_idx = trainval_idx[train_rel]
                        val_idx = trainval_idx[val_rel]
                        train_set = torch.utils.data.Subset(dataset, train_idx.tolist())
                        val_set = torch.utils.data.Subset(dataset, val_idx.tolist())
                        test_set = torch.utils.data.Subset(dataset, test_idx.tolist())
                    else:
                        gss = GroupShuffleSplit(
                            n_splits=1,
                            test_size=args.val_ratio,
                            random_state=args.seed,
                        )
                        train_idx, val_idx = next(gss.split(indices, groups=groups))
                        train_set = torch.utils.data.Subset(dataset, train_idx.tolist())
                        val_set = torch.utils.data.Subset(dataset, val_idx.tolist())
            if not use_group_split:
                n_test = int(args.test_ratio * total_len)
                n_val = max(1, int(args.val_ratio * total_len))
                n_train = total_len - n_val - n_test
                if n_train <= 0 or n_val <= 0:
                    raise ValueError("Split ratios leave no training samples.")
                splits = [n_train, n_val, n_test]
                generator = torch.Generator().manual_seed(args.seed)
                subsets = random_split(dataset, splits, generator=generator)
                train_set = subsets[0]
                val_set = subsets[1]
                test_set = subsets[2] if n_test > 0 else None
    else:
        if args.use_predefined_split:
            indices = np.random.RandomState(args.seed).permutation(predefined_train_idx).tolist()
        else:
            indices = np.random.RandomState(args.seed).permutation(total_len).tolist()
        if len(indices) < args.k_folds:
            raise ValueError("k-folds is too large for the available training data.")
        if use_group_split:
            k_groups = np.array(groups)[indices]
            if len(set(k_groups.tolist())) < args.k_folds:
                raise ValueError("Not enough groups for group k-fold split.")
            kf = GroupKFold(n_splits=args.k_folds)
            folds = list(kf.split(indices, groups=k_groups))
        else:
            kf = KFold(n_splits=args.k_folds, shuffle=True, random_state=args.seed)
            folds = list(kf.split(indices))
        if args.run_all_folds:
            pass
        else:
            if args.fold_idx < 0 or args.fold_idx >= len(folds):
                raise ValueError(f"fold-idx must be in [0, {len(folds)-1}]")
            train_idx, val_idx = folds[args.fold_idx]
            train_set = torch.utils.data.Subset(dataset, [indices[i] for i in train_idx])
            val_set = torch.utils.data.Subset(dataset, [indices[i] for i in val_idx])

    all_ids = set(dataset.df["light"]).union(dataset.df["heavy"]).union(dataset.df["antigen"])
    seqs_map = dataset.seq_map_graph if getattr(dataset, "seq_map_graph", None) else None
    if seqs_map is None or len(seqs_map) == 0:
        log("Warning: using FASTA sequences for AAindex features.", print_also=True)

    seq_embedders, esm = _build_seq_embedders(args, device)
    if args.model_mode != "graph":
        if args.ab_plm == "esm" and args.ag_plm == "esm":
            log(f"Using PLM backbone: {args.esm_model_name}", print_also=True)
        else:
            log(
                f"Using split PLMs (ab={args.ab_plm}, ag={args.ag_plm}, default-esm={args.esm_model_name}).",
                print_also=True,
            )
    if args.esm_finetune_layers > 0 and not args.eval_only:
        if esm is None:
            log("Warning: esm_finetune_layers ignored in graph-only mode.", print_also=True)
        else:
            esm.unfreeze_last_layers(args.esm_finetune_layers)
            if hasattr(esm, "esm"):
                esm.esm.train()
            log(
                f"Finetuning ESM2 last {args.esm_finetune_layers} layers "
                f"(lr={args.esm_lr if args.esm_lr is not None else args.lr * 0.1:.2e}).",
                print_also=True,
            )
    metrics_path = (args.metrics_csv or "").strip()
    if args.eval_only:
        if args.graph_attn_impl == "auto" and _checkpoint_uses_legacy_graph_pool(ckpt["model_state_dict"]):
            args.graph_attn_impl = "global"
            log(
                "Info: detected legacy graph_pool checkpoint keys; forcing --graph-attn-impl global for parity.",
                print_also=True,
            )
        model = _build_model(args, device)
        try:
            model.load_state_dict(ckpt["model_state_dict"], strict=True)
        except RuntimeError as exc:
            log(
                f"Info: strict checkpoint load failed ({exc}); retrying with compatibility mapping.",
                print_also=True,
            )
            compat_state = _compat_state_dict_keys(ckpt["model_state_dict"])
            try:
                model.load_state_dict(compat_state, strict=True)
            except RuntimeError:
                model.load_state_dict(compat_state, strict=False)
        if esm is not None:
            if "esm_state_dict" in ckpt:
                try:
                    esm.load_state_dict(ckpt["esm_state_dict"], strict=True)
                    esm.eval()
                except Exception as exc:
                    log(
                        f"Warning: failed to load esm_state_dict into current PLM ({exc}); "
                        "continuing with base PLM weights.",
                        print_also=True,
                    )
            elif args.esm_finetune_layers > 0:
                log(
                    "Warning: checkpoint has no esm_state_dict; eval-only will use base ESM2 weights "
                    "and may not match train-time test metrics.",
                    print_also=True,
                )
        if args.split == "kfold" and args.run_all_folds:
            raise ValueError("eval-only does not support --run-all-folds. Use --fold-idx.")
        eval_target = test_set if test_set is not None else val_set
        eval_target_name = "test" if test_set is not None else "val"
        log(f"Eval-only target split: {eval_target_name}", print_also=True)
        _eval_one_fold(
            args,
            device,
            train_set,
            eval_target,
            all_ids,
            seqs_map,
            esm,
            seq_embedders,
            model,
        )
        _write_json(
            run_dir / "eval_summary.json",
            {"checkpoint": args.checkpoint, "target_split": eval_target_name},
        )
        return
    if args.split == "kfold" and args.run_all_folds:
        rmse_list = []
        p_list = []
        summary_path = (args.cv_summary_csv or "").strip()
        if summary_path:
            with open(summary_path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["fold", "rmse", "pearson"])
        for fold_idx, (train_idx, val_idx) in enumerate(folds):
            fold_metrics = _fold_metrics_path(metrics_path, fold_idx)
            train_set = torch.utils.data.Subset(dataset, [indices[i] for i in train_idx])
            val_set = torch.utils.data.Subset(dataset, [indices[i] for i in val_idx])
            fold_dir = run_dir / f"fold{fold_idx}"
            rmse, p = _train_one_fold(
                args,
                device,
                train_set,
                val_set,
                None,
                all_ids,
                seqs_map,
                esm,
                seq_embedders,
                fold_idx=fold_idx,
                metrics_path=fold_metrics,
                wandb_run=wandb_run,
                fold_dir=fold_dir,
            )
            rmse_list.append(rmse)
            p_list.append(p)
            if summary_path:
                with open(summary_path, "a", newline="") as f:
                    w = csv.writer(f)
                    w.writerow([fold_idx, rmse, p])

        rmse_mean = float(np.mean(rmse_list)) if rmse_list else 0.0
        rmse_std = float(np.std(rmse_list)) if rmse_list else 0.0
        p_mean = float(np.mean(p_list)) if p_list else 0.0
        p_std = float(np.std(p_list)) if p_list else 0.0
        log(
            f"10-fold CV: rmse={rmse_mean:.4f}±{rmse_std:.4f} "
            f"pearson={p_mean:.4f}±{p_std:.4f}",
            print_also=True,
        )
        if wandb_run is not None:
            wandb_run.log(
                {
                    "cv_rmse_mean": rmse_mean,
                    "cv_rmse_std": rmse_std,
                    "cv_pearson_mean": p_mean,
                    "cv_pearson_std": p_std,
                }
            )
        _write_json(
            run_dir / "cv_summary.json",
            {
                "rmse_mean": rmse_mean,
                "rmse_std": rmse_std,
                "pearson_mean": p_mean,
                "pearson_std": p_std,
            },
        )
        if summary_path:
            with open(summary_path, "a", newline="") as f:
                w = csv.writer(f)
                w.writerow(["mean", rmse_mean, p_mean])
                w.writerow(["std", rmse_std, p_std])
    else:
        fold_dir = run_dir / "holdout"
        _train_one_fold(
            args,
            device,
            train_set,
            val_set,
            test_set,
            all_ids,
            seqs_map,
            esm,
            seq_embedders,
            fold_idx=args.fold_idx if args.split == "kfold" else None,
            metrics_path=metrics_path,
            wandb_run=wandb_run,
            fold_dir=fold_dir,
        )

    if wandb_run is not None:
        wandb_run.finish()
    end_time = time.time()
    _write_json(
        run_dir / "run_end.json",
        {
            "end_time": datetime.now().isoformat(),
            "duration_sec": end_time - start_time,
        },
    )


if __name__ == "__main__":
    main()
