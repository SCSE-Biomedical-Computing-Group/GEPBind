#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Batch

# Allow running this script from AAPred/tools while importing project modules.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Reuse exact training/eval pipeline utilities to avoid train-time mismatch.
from train_hybrid import (
    HybridAbAgDataset,
    ResidueEmbedderCache,
    _antigen_interface_positions,
    _build_antigen_crop_masks,
    _build_model,
    _build_seq_embedders,
    _compat_state_dict_keys,
    _compute_fold_max_len,
    _embed_multicrops,
    _load_checkpoint,
    add_args,
    denormalize_y,
    get_crop,
    get_multicrops,
)


@dataclass
class ModelInputs:
    graph_batch: Batch
    esm_l: torch.Tensor
    esm_h: torch.Tensor
    esm_ag: torch.Tensor
    esm_mask_l: torch.Tensor
    esm_mask_h: torch.Tensor
    esm_mask_ag: torch.Tensor


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "XAI for GEPBind winner checkpoint: full IG (sequence + graph), "
            "chain-pair interactions, and faithfulness tests."
        )
    )
    ap.add_argument("--checkpoint", required=True, help="Path to checkpoint_best.pt")
    ap.add_argument("--pairs", default="", help="Override pairs CSV path")
    ap.add_argument("--graph-pt", default="", help="Override graph .pt path")
    ap.add_argument("--seq-path", default="", help="Override FASTA path")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--ig-steps", type=int, default=32)
    ap.add_argument("--top-k", type=int, nargs="+", default=[5, 10])
    ap.add_argument("--random-repeats", type=int, default=50)
    ap.add_argument("--window-sizes", type=int, nargs="+", default=[3, 5, 7])
    ap.add_argument("--top-windows", type=int, default=5)
    ap.add_argument("--max-samples", type=int, default=0, help="0 means all test samples")
    ap.add_argument("--seed", type=int, default=6)
    ap.add_argument("--out-dir", required=True)
    return ap.parse_args()


def set_deterministic(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def load_model_and_data(cli: argparse.Namespace):
    ckpt = _load_checkpoint(cli.checkpoint)
    train_args = dict(ckpt["args"])

    # Force eval/XAI-safe settings without touching training behavior.
    train_args["eval_only"] = True
    train_args["model_mode"] = "hybrid"
    train_args["seq_input"] = "esm"

    if cli.pairs:
        train_args["pairs"] = cli.pairs
    if cli.graph_pt:
        train_args["graph_pt"] = cli.graph_pt
    if cli.seq_path:
        train_args["seq_path"] = cli.seq_path

    # Backward-compatible args restore: old checkpoints may not contain newly added CLI fields.
    parser = argparse.ArgumentParser()
    add_args(parser)
    base_args = vars(parser.parse_args([]))
    base_args.update(train_args)
    args = argparse.Namespace(**base_args)

    use_cuda = (cli.device > -1) and torch.cuda.is_available()
    device = torch.device(f"cuda:{cli.device}" if use_cuda else "cpu")

    dataset = HybridAbAgDataset(args.pairs, args.graph_pt, args.seq_path)
    if "split" not in dataset.df.columns:
        raise ValueError("Pairs CSV used for XAI must include predefined split column.")

    split_col = dataset.df["split"].astype(str).str.lower().str.strip()
    test_idx = np.where(split_col == "test")[0].tolist()
    train_idx = np.where(split_col == "train")[0].tolist()
    if not test_idx:
        raise ValueError("No test rows found after dataset filtering.")

    train_set = [dataset[i] for i in train_idx]
    fold_max_len, _ = _compute_fold_max_len(train_set, args.max_len)

    model = _build_model(args, device)
    try:
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
    except RuntimeError:
        model.load_state_dict(_compat_state_dict_keys(ckpt["model_state_dict"]), strict=False)
    model.eval()

    seq_embedders, esm_primary = _build_seq_embedders(args, device)
    if seq_embedders is None:
        raise ValueError("Hybrid XAI requires sequence embedders.")

    # Load saved sequence model weights when available.
    if "esm_state_dict" in ckpt and esm_primary is not None:
        try:
            esm_primary.load_state_dict(ckpt["esm_state_dict"], strict=False)
            esm_primary.eval()
        except Exception:
            # Keep inference going with base PLM if checkpoint state is partially incompatible.
            pass

    emb_cache_l = ResidueEmbedderCache(seq_embedders["light"], max_len=fold_max_len, use_cache=True, detach=True)
    emb_cache_h = ResidueEmbedderCache(seq_embedders["heavy"], max_len=fold_max_len, use_cache=True, detach=True)
    emb_cache_ag = ResidueEmbedderCache(seq_embedders["antigen"], max_len=fold_max_len, use_cache=True, detach=True)

    norm_min = float(ckpt.get("norm_min", 0.0))
    norm_max = float(ckpt.get("norm_max", 1.0))
    norm_method = ckpt.get("norm_method", args.target_norm)

    return args, device, dataset, test_idx, fold_max_len, model, (emb_cache_l, emb_cache_h, emb_cache_ag), norm_min, norm_max, norm_method


def build_inputs_for_sample(
    sample_idx: int,
    sample: dict,
    args,
    device: torch.device,
    fold_max_len: int,
    emb_caches,
) -> ModelInputs:
    emb_cache_l, emb_cache_h, emb_cache_ag = emb_caches

    graph_batch = Batch.from_data_list([sample["graph"]]).to(device)

    lseq = sample["light_seq"]
    hseq = sample["heavy_seq"]
    aseq = sample["antigen_seq"]

    lid = sample["light_id"]
    hid = sample["heavy_id"]
    aid = sample["antigen_id"]

    base_seed = args.seed + int(sample_idx)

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

    crops_l = [(lid, l_crop[1], l_crop[2], l_crop[0])]
    crops_h = [(hid, h_crop[1], h_crop[2], h_crop[0])]
    ag_multi = [[(aid, s, e, c) for c, s, e in ag_crops]]

    ag_interface_masks = None
    if args.antigen_pool_mode == "interface":
        positions = _antigen_interface_positions(graph_batch, args.interface_cutoff)
        ag_interface_masks = _build_antigen_crop_masks(
            positions,
            ag_multi,
            fold_max_len,
            seq_lens=[len(aseq)],
        )

    esm_l, esm_mask_l = emb_cache_l.embed_crops(crops_l)
    esm_h, esm_mask_h = emb_cache_h.embed_crops(crops_h)
    esm_ag, esm_mask_ag = _embed_multicrops(
        emb_cache_ag,
        ag_multi,
        fold_max_len,
        interface_masks=ag_interface_masks,
    )

    return ModelInputs(
        graph_batch=graph_batch,
        esm_l=esm_l.to(device),
        esm_h=esm_h.to(device),
        esm_ag=esm_ag.to(device),
        esm_mask_l=esm_mask_l.to(device),
        esm_mask_h=esm_mask_h.to(device),
        esm_mask_ag=esm_mask_ag.to(device),
    )


def predict(model, inputs: ModelInputs, split: str = "val") -> torch.Tensor:
    with torch.no_grad():
        pred = model(
            inputs.graph_batch,
            None, None, None,
            inputs.esm_l, inputs.esm_h, inputs.esm_ag,
            None, None, None,
            inputs.esm_mask_l, inputs.esm_mask_h, inputs.esm_mask_ag,
            split=split,
        ).view(-1)
    return pred


def _predict_with_custom(
    model,
    graph_batch,
    esm_l,
    esm_h,
    esm_ag,
    esm_mask_l,
    esm_mask_h,
    esm_mask_ag,
    split: str = "val",
) -> torch.Tensor:
    pred = model(
        graph_batch,
        None, None, None,
        esm_l, esm_h, esm_ag,
        None, None, None,
        esm_mask_l, esm_mask_h, esm_mask_ag,
        split=split,
    ).view(-1)
    return pred


def integrated_gradients_seq(model, inputs: ModelInputs, steps: int = 32) -> Dict[str, torch.Tensor]:
    model.eval()

    x_l = inputs.esm_l.detach()
    x_h = inputs.esm_h.detach()
    x_ag = inputs.esm_ag.detach()

    b_l = torch.zeros_like(x_l)
    b_h = torch.zeros_like(x_h)
    b_ag = torch.zeros_like(x_ag)

    sum_grad_l = torch.zeros_like(x_l)
    sum_grad_h = torch.zeros_like(x_h)
    sum_grad_ag = torch.zeros_like(x_ag)

    for s in range(1, steps + 1):
        a = float(s) / float(steps)
        in_l = (b_l + a * (x_l - b_l)).detach().requires_grad_(True)
        in_h = (b_h + a * (x_h - b_h)).detach().requires_grad_(True)
        in_ag = (b_ag + a * (x_ag - b_ag)).detach().requires_grad_(True)

        pred = _predict_with_custom(
            model,
            inputs.graph_batch,
            in_l, in_h, in_ag,
            inputs.esm_mask_l,
            inputs.esm_mask_h,
            inputs.esm_mask_ag,
            split="val",
        ).sum()

        g_l, g_h, g_ag = torch.autograd.grad(pred, [in_l, in_h, in_ag], allow_unused=False)
        sum_grad_l += g_l
        sum_grad_h += g_h
        sum_grad_ag += g_ag

    avg_grad_l = sum_grad_l / float(steps)
    avg_grad_h = sum_grad_h / float(steps)
    avg_grad_ag = sum_grad_ag / float(steps)

    ig_l = (x_l - b_l) * avg_grad_l
    ig_h = (x_h - b_h) * avg_grad_h
    ig_ag = (x_ag - b_ag) * avg_grad_ag

    return {"L": ig_l, "H": ig_h, "Ag": ig_ag}


def integrated_gradients_graph(model, inputs: ModelInputs, steps: int = 32) -> torch.Tensor:
    model.eval()

    x = inputs.graph_batch.x.detach()
    base = torch.zeros_like(x)
    sum_grad = torch.zeros_like(x)

    for s in range(1, steps + 1):
        a = float(s) / float(steps)
        x_in = (base + a * (x - base)).detach().requires_grad_(True)

        g_batch = inputs.graph_batch.clone()
        g_batch.x = x_in

        pred = _predict_with_custom(
            model,
            g_batch,
            inputs.esm_l,
            inputs.esm_h,
            inputs.esm_ag,
            inputs.esm_mask_l,
            inputs.esm_mask_h,
            inputs.esm_mask_ag,
            split="val",
        ).sum()
        (g_x,) = torch.autograd.grad(pred, [x_in], allow_unused=False)
        sum_grad += g_x

    avg_grad = sum_grad / float(steps)
    ig = (x - base) * avg_grad
    return ig


def residue_scores_from_ig(ig: torch.Tensor, mask: torch.Tensor) -> np.ndarray:
    # ig: [1, L, D], mask: [1, L]
    s = ig.abs().sum(dim=-1).squeeze(0)
    m = mask.squeeze(0).bool()
    s = s[m]
    return s.detach().cpu().numpy()


def chain_vectors_from_ig(ig_dict: Dict[str, torch.Tensor], mask_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out = {}
    for k, ig in ig_dict.items():
        m = mask_dict[k].to(dtype=ig.dtype).unsqueeze(-1)
        out[k] = (ig * m).sum(dim=1).squeeze(0)  # [D]
    return out


def pair_scores_from_chain_vectors(chain_vecs: Dict[str, torch.Tensor]) -> Dict[str, Dict[str, float]]:
    pairs = [("L", "Ag"), ("H", "Ag"), ("L", "H")]
    out = {}
    eps = 1e-12
    for a, b in pairs:
        va = chain_vecs[a]
        vb = chain_vecs[b]
        gamma = float(torch.dot(va, vb).item())
        na = float(torch.norm(va, p=2).item())
        nb = float(torch.norm(vb, p=2).item())
        nca = gamma / max(eps, na * nb * max(na, nb))
        out[f"{a}-{b}"] = {"gamma": gamma, "nca": float(nca), "norm_a": na, "norm_b": nb}
    return out


def top_windows(scores: np.ndarray, k: int, top_n: int) -> List[Tuple[int, int, float]]:
    if len(scores) < k:
        return []
    vals = []
    for s in range(0, len(scores) - k + 1):
        e = s + k
        vals.append((s, e, float(np.mean(scores[s:e]))))
    vals.sort(key=lambda t: t[2], reverse=True)
    return vals[:top_n]


def _zero_selected_positions(t: torch.Tensor, mask: torch.Tensor, pos: List[int]) -> torch.Tensor:
    out = t.clone()
    valid_idx = torch.nonzero(mask.squeeze(0), as_tuple=False).squeeze(-1)
    for p in pos:
        if p < 0 or p >= int(valid_idx.numel()):
            continue
        out[:, valid_idx[p], :] = 0.0
    return out


def _zero_entire_chain_valid(t: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    out = t.clone()
    out[:, mask.squeeze(0).bool(), :] = 0.0
    return out


def faithfulness_topk_random(
    model,
    inputs: ModelInputs,
    full_pred: float,
    chain_scores: Dict[str, np.ndarray],
    top_k_list: List[int],
    random_repeats: int,
    seed: int,
) -> List[dict]:
    rng = random.Random(seed)

    # Flatten chain scores into global ranked residue list.
    global_items = []  # (score, chain, local_pos)
    for chain in ["L", "H", "Ag"]:
        arr = chain_scores[chain]
        for i, v in enumerate(arr.tolist()):
            global_items.append((float(v), chain, int(i)))
    global_items.sort(key=lambda x: x[0], reverse=True)

    all_positions = [(c, p) for _, c, p in global_items]
    out = []

    for k in top_k_list:
        k = min(k, len(all_positions))
        top_sel = all_positions[:k]

        esm_l = inputs.esm_l
        esm_h = inputs.esm_h
        esm_ag = inputs.esm_ag

        pos_l = [p for c, p in top_sel if c == "L"]
        pos_h = [p for c, p in top_sel if c == "H"]
        pos_ag = [p for c, p in top_sel if c == "Ag"]

        top_l = _zero_selected_positions(esm_l, inputs.esm_mask_l, pos_l)
        top_h = _zero_selected_positions(esm_h, inputs.esm_mask_h, pos_h)
        top_ag = _zero_selected_positions(esm_ag, inputs.esm_mask_ag, pos_ag)

        with torch.no_grad():
            top_pred = _predict_with_custom(
                model,
                inputs.graph_batch,
                top_l,
                top_h,
                top_ag,
                inputs.esm_mask_l,
                inputs.esm_mask_h,
                inputs.esm_mask_ag,
                split="val",
            ).item()
        delta_top = abs(top_pred - full_pred)

        rand_deltas = []
        for _ in range(random_repeats):
            rsel = rng.sample(all_positions, k)
            r_l = [p for c, p in rsel if c == "L"]
            r_h = [p for c, p in rsel if c == "H"]
            r_ag = [p for c, p in rsel if c == "Ag"]

            rr_l = _zero_selected_positions(esm_l, inputs.esm_mask_l, r_l)
            rr_h = _zero_selected_positions(esm_h, inputs.esm_mask_h, r_h)
            rr_ag = _zero_selected_positions(esm_ag, inputs.esm_mask_ag, r_ag)

            with torch.no_grad():
                rp = _predict_with_custom(
                    model,
                    inputs.graph_batch,
                    rr_l,
                    rr_h,
                    rr_ag,
                    inputs.esm_mask_l,
                    inputs.esm_mask_h,
                    inputs.esm_mask_ag,
                    split="val",
                ).item()
            rand_deltas.append(abs(rp - full_pred))

        out.append(
            {
                "k": int(k),
                "delta_topk": float(delta_top),
                "delta_random_mean": float(np.mean(rand_deltas)) if rand_deltas else float("nan"),
                "delta_random_std": float(np.std(rand_deltas)) if rand_deltas else float("nan"),
                "delta_random_median": float(np.median(rand_deltas)) if rand_deltas else float("nan"),
            }
        )
    return out


def chain_pair_perturbation(model, inputs: ModelInputs, full_pred: float) -> Dict[str, float]:
    out = {}
    pair_defs = {
        "L-Ag": ("L", "Ag"),
        "H-Ag": ("H", "Ag"),
        "L-H": ("L", "H"),
    }

    for name, (a, b) in pair_defs.items():
        l = inputs.esm_l
        h = inputs.esm_h
        ag = inputs.esm_ag

        if a == "L" or b == "L":
            l = _zero_entire_chain_valid(l, inputs.esm_mask_l)
        if a == "H" or b == "H":
            h = _zero_entire_chain_valid(h, inputs.esm_mask_h)
        if a == "Ag" or b == "Ag":
            ag = _zero_entire_chain_valid(ag, inputs.esm_mask_ag)

        with torch.no_grad():
            p = _predict_with_custom(
                model,
                inputs.graph_batch,
                l,
                h,
                ag,
                inputs.esm_mask_l,
                inputs.esm_mask_h,
                inputs.esm_mask_ag,
                split="val",
            ).item()
        out[f"delta_{name}"] = float(abs(p - full_pred))
    return out


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(obj, f, indent=2)


def main() -> None:
    cli = parse_args()
    out_dir = Path(cli.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    set_deterministic(cli.seed)

    (
        args,
        device,
        dataset,
        test_idx,
        fold_max_len,
        model,
        emb_caches,
        norm_min,
        norm_max,
        norm_method,
    ) = load_model_and_data(cli)

    if cli.max_samples > 0:
        test_idx = test_idx[: cli.max_samples]

    sample_rows = []
    residue_rows = []
    window_rows = []
    pair_rows = []
    faith_rows = []

    for n, idx in enumerate(test_idx, start=1):
        sample = dataset[idx]
        inputs = build_inputs_for_sample(idx, sample, args, device, fold_max_len, emb_caches)

        full_pred_norm = predict(model, inputs, split="val").item()
        full_pred = float(denormalize_y(torch.tensor([full_pred_norm]), norm_min, norm_max, norm_method)[0].item())

        # 1) full IG: sequence + graph
        ig_seq = integrated_gradients_seq(model, inputs, steps=cli.ig_steps)
        ig_graph = integrated_gradients_graph(model, inputs, steps=cli.ig_steps)

        score_L = residue_scores_from_ig(ig_seq["L"], inputs.esm_mask_l)
        score_H = residue_scores_from_ig(ig_seq["H"], inputs.esm_mask_h)
        score_Ag = residue_scores_from_ig(ig_seq["Ag"], inputs.esm_mask_ag)
        graph_node_scores = ig_graph.abs().sum(dim=-1).detach().cpu().numpy()

        chain_scores = {"L": score_L, "H": score_H, "Ag": score_Ag}
        mask_dict = {"L": inputs.esm_mask_l, "H": inputs.esm_mask_h, "Ag": inputs.esm_mask_ag}

        # 2) cross-feature interaction decoding (chain-pair gamma / NCA)
        chain_vecs = chain_vectors_from_ig(ig_seq, mask_dict)
        pair_scores = pair_scores_from_chain_vectors(chain_vecs)

        # Additional causal chain-pair perturbation signal.
        pair_deltas = chain_pair_perturbation(model, inputs, full_pred_norm)

        # 3) faithfulness test
        faith = faithfulness_topk_random(
            model,
            inputs,
            full_pred_norm,
            chain_scores,
            top_k_list=cli.top_k,
            random_repeats=cli.random_repeats,
            seed=cli.seed + idx,
        )

        # Top windows per chain.
        for chain, arr in chain_scores.items():
            for w in cli.window_sizes:
                tops = top_windows(arr, w, cli.top_windows)
                for rank, (s, e, score) in enumerate(tops, start=1):
                    window_rows.append(
                        {
                            "index": int(idx),
                            "chain": chain,
                            "window_k": int(w),
                            "rank": int(rank),
                            "start": int(s),
                            "end": int(e),
                            "score": float(score),
                        }
                    )

        # Per-residue export.
        for chain, arr in chain_scores.items():
            for pos, score in enumerate(arr.tolist()):
                residue_rows.append(
                    {
                        "index": int(idx),
                        "chain": chain,
                        "res_pos": int(pos),
                        "ig_score": float(score),
                    }
                )

        # Per-sample summary.
        sample_row = {
            "index": int(idx),
            "pred_norm": float(full_pred_norm),
            "pred_dG": float(full_pred),
            "ig_seq_sum_L": float(np.sum(score_L)) if score_L.size else 0.0,
            "ig_seq_sum_H": float(np.sum(score_H)) if score_H.size else 0.0,
            "ig_seq_sum_Ag": float(np.sum(score_Ag)) if score_Ag.size else 0.0,
            "ig_graph_sum": float(np.sum(graph_node_scores)) if graph_node_scores.size else 0.0,
            "n_res_L": int(score_L.size),
            "n_res_H": int(score_H.size),
            "n_res_Ag": int(score_Ag.size),
            "n_nodes_graph": int(graph_node_scores.size),
            **{f"gamma_{k}": float(v["gamma"]) for k, v in pair_scores.items()},
            **{f"nca_{k}": float(v["nca"]) for k, v in pair_scores.items()},
            **pair_deltas,
        }
        sample_rows.append(sample_row)

        for k, v in pair_scores.items():
            pair_rows.append(
                {
                    "index": int(idx),
                    "pair": k,
                    "gamma": float(v["gamma"]),
                    "nca": float(v["nca"]),
                    "norm_a": float(v["norm_a"]),
                    "norm_b": float(v["norm_b"]),
                }
            )

        for fr in faith:
            faith_rows.append(
                {
                    "index": int(idx),
                    **fr,
                }
            )

        if n % 5 == 0:
            print(f"[XAI] processed {n}/{len(test_idx)} test samples")

    df_sample = pd.DataFrame(sample_rows)
    df_res = pd.DataFrame(residue_rows)
    df_win = pd.DataFrame(window_rows)
    df_pair = pd.DataFrame(pair_rows)
    df_faith = pd.DataFrame(faith_rows)

    df_sample.to_csv(out_dir / "xai_sample_summary.csv", index=False)
    df_res.to_csv(out_dir / "xai_residue_attributions.csv", index=False)
    df_win.to_csv(out_dir / "xai_top_windows.csv", index=False)
    df_pair.to_csv(out_dir / "xai_pair_interactions.csv", index=False)
    df_faith.to_csv(out_dir / "xai_faithfulness.csv", index=False)

    summary = {
        "n_samples": int(len(df_sample)),
        "pairs_mean_nca": {
            k: float(df_pair[df_pair["pair"] == k]["nca"].mean()) if len(df_pair) else float("nan")
            for k in sorted(df_pair["pair"].unique())
        } if len(df_pair) else {},
        "pair_delta_means": {
            c: float(df_sample[c].mean())
            for c in ["delta_L-Ag", "delta_H-Ag", "delta_L-H"]
            if c in df_sample.columns
        },
        "faithfulness": {
            str(int(k)): {
                "delta_topk_mean": float(df_faith[df_faith["k"] == k]["delta_topk"].mean()),
                "delta_random_mean": float(df_faith[df_faith["k"] == k]["delta_random_mean"].mean()),
            }
            for k in sorted(df_faith["k"].unique())
        } if len(df_faith) else {},
        "config": {
            "checkpoint": cli.checkpoint,
            "ig_steps": cli.ig_steps,
            "top_k": cli.top_k,
            "random_repeats": cli.random_repeats,
            "window_sizes": cli.window_sizes,
        },
    }
    save_json(out_dir / "xai_summary.json", summary)

    print(f"[DONE] wrote XAI outputs to: {out_dir}")


if __name__ == "__main__":
    main()
