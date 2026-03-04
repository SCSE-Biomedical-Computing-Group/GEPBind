import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric.nn as pygnn
from typing import Optional

from graphgps.layer.gps_layer import GPSLayer


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if mask is None:
        return x.mean(dim=1)
    mask = mask.to(dtype=x.dtype).unsqueeze(-1)
    denom = mask.sum(dim=1).clamp(min=1.0)
    return (x * mask).sum(dim=1) / denom


class AttentionPool(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: [B, L, D]
        logits = self.score(x).squeeze(-1)
        if mask is not None:
            logits = logits.masked_fill(~mask, -1e9)
        weights = torch.softmax(logits, dim=1).unsqueeze(-1)
        return (x * weights).sum(dim=1)


class DeterministicGraphAttentionPool(nn.Module):
    """Graph-level attention pooling without scatter ops (deterministic-friendly)."""

    def __init__(self, dim: int):
        super().__init__()
        self.gate = nn.Linear(dim, 1)
        self.value = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, batch_idx: torch.Tensor) -> torch.Tensor:
        if x.numel() == 0:
            return x.new_zeros((0, x.size(-1)))
        num_graphs = int(batch_idx.max().item()) + 1 if batch_idx.numel() > 0 else 0
        if num_graphs <= 0:
            return x.new_zeros((0, x.size(-1)))
        outs = []
        for gid in range(num_graphs):
            mask = batch_idx == gid
            nodes = x[mask]
            if nodes.numel() == 0:
                outs.append(x.new_zeros((x.size(-1),)))
                continue
            logits = self.gate(nodes).squeeze(-1)
            weights = torch.softmax(logits, dim=0).unsqueeze(-1)
            vals = self.value(nodes)
            pooled = (vals * weights).sum(dim=0)
            outs.append(pooled)
        return torch.stack(outs, dim=0)


def _make_mlp_head(
    in_dim: int,
    hidden_dim: int,
    depth: int = 2,
    dropout: float = 0.0,
) -> nn.Sequential:
    layers = []
    if depth <= 1:
        layers.append(nn.Linear(in_dim, 1))
        return nn.Sequential(*layers)

    cur = in_dim
    for _ in range(depth - 1):
        layers.append(nn.Linear(cur, hidden_dim))
        layers.append(nn.ReLU())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        cur = hidden_dim
    layers.append(nn.Linear(cur, 1))
    return nn.Sequential(*layers)


class GraphMambaEncoder(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 256,
        layers: int = 4,
        heads: int = 4,
        pool_mode: str = "mean",
        readout_mode: str = "legacy",
        layer_fusion: str = "last",
        use_edge_mlp: bool = False,
        local_gnn_type: str = "CustomGatedGCN",
        global_model_type: str = "Mamba_Hybrid_Degree_Noise",
        dropout: float = 0.0,
        attn_dropout: float = 0.1,
        attn_impl: str = "auto",
        layer_norm: bool = False,
        batch_norm: bool = True,
    ):
        super().__init__()
        if readout_mode not in ("legacy", "mean", "attn", "multi", "attn_dense_det"):
            raise ValueError(f"Invalid readout_mode: {readout_mode}")
        if layer_fusion not in ("last", "mean"):
            raise ValueError(f"Invalid layer_fusion: {layer_fusion}")
        if attn_impl not in ("auto", "global", "aggr"):
            raise ValueError(f"Invalid attn_impl: {attn_impl}")
        self.proj = nn.Linear(in_dim, hidden_dim)
        self.layer_fusion = layer_fusion
        if use_edge_mlp:
            self.edge_proj = nn.Sequential(
                nn.LazyLinear(hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
            )
        else:
            self.edge_proj = nn.LazyLinear(hidden_dim)
        self.pool_mode = pool_mode
        self.readout_mode = pool_mode if readout_mode == "legacy" else readout_mode
        self.graph_pool_attn = None
        if self.readout_mode in ("attn", "multi"):
            use_aggr = (
                attn_impl == "aggr" or
                (
                    attn_impl == "auto" and
                    hasattr(pygnn, "aggr") and
                    hasattr(pygnn.aggr, "AttentionalAggregation")
                )
            )
            if use_aggr:
                self.graph_pool_attn = pygnn.aggr.AttentionalAggregation(
                    gate_nn=nn.Linear(hidden_dim, 1),
                    nn=nn.Linear(hidden_dim, hidden_dim),
                )
            else:
                self.graph_pool_attn = pygnn.GlobalAttention(gate_nn=nn.Linear(hidden_dim, 1))
        elif self.readout_mode == "attn_dense_det":
            self.graph_pool_attn = DeterministicGraphAttentionPool(hidden_dim)
        self.multi_pool_proj = None
        if self.readout_mode == "multi":
            self.multi_pool_proj = nn.Sequential(
                nn.Linear(hidden_dim * 3, hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(hidden_dim),
            )
        self.layers = nn.ModuleList([
            GPSLayer(
                dim_h=hidden_dim,
                local_gnn_type=local_gnn_type,
                global_model_type=global_model_type,
                num_heads=heads,
                pna_degrees=None,
                equivstable_pe=False,
                dropout=dropout,
                attn_dropout=attn_dropout,
                layer_norm=layer_norm,
                batch_norm=batch_norm,
                bigbird_cfg=None,
            )
            for _ in range(layers)
        ])

    def forward(self, batch, split: str = "train") -> torch.Tensor:
        batch = batch.clone()
        batch.split = split
        batch.x = self.proj(batch.x)
        if getattr(batch, "edge_attr", None) is not None:
            batch.edge_attr = self.edge_proj(batch.edge_attr)
        layer_outputs = []
        for layer in self.layers:
            batch = layer(batch)
            layer_outputs.append(batch.x)

        if self.layer_fusion == "mean" and layer_outputs:
            batch.x = torch.stack(layer_outputs, dim=0).mean(dim=0)

        if self.readout_mode == "attn" and self.graph_pool_attn is not None:
            graph_emb = self.graph_pool_attn(batch.x, batch.batch)
        elif self.readout_mode == "attn_dense_det" and self.graph_pool_attn is not None:
            graph_emb = self.graph_pool_attn(batch.x, batch.batch)
        elif self.readout_mode == "multi" and self.graph_pool_attn is not None and self.multi_pool_proj is not None:
            graph_mean = pygnn.global_mean_pool(batch.x, batch.batch)
            graph_max = pygnn.global_max_pool(batch.x, batch.batch)
            graph_attn = self.graph_pool_attn(batch.x, batch.batch)
            graph_emb = self.multi_pool_proj(torch.cat([graph_mean, graph_max, graph_attn], dim=-1))
        else:
            graph_emb = pygnn.global_mean_pool(batch.x, batch.batch)
        return graph_emb


class HybridGraphMamba(nn.Module):
    def __init__(
        self,
        graph_in_dim: int,
        esm_dim: int = 768,
        aa_dim: int = 20,
        seq_dim: int = 256,
        attn_heads: int = 4,
        graph_hidden: int = 256,
        graph_layers: int = 4,
        graph_heads: int = 4,
        graph_fusion: str = "cross",
        seq_fusion: str = "cross",
        seq_pool_mode: str = "mean",
        graph_pool_mode: str = "mean",
        mode: str = "hybrid",
        seq_input: str = "both",
        graph_readout_mode: str = "legacy",
        graph_layer_fusion: str = "last",
        graph_edge_mlp: bool = False,
        graph_dropout: float = 0.0,
        graph_attn_dropout: float = 0.1,
        graph_attn_impl: str = "auto",
        graph_fusion_gate: bool = False,
        graph_head_hidden: int = 256,
        graph_head_depth: int = 2,
        graph_head_dropout: float = 0.0,
        hybrid_head_hidden: int = 256,
        hybrid_head_depth: int = 2,
        hybrid_head_dropout: float = 0.1,
        seq_head_hidden: int = 256,
        seq_head_depth: int = 2,
        seq_head_dropout: float = 0.1,
        hybrid_residual_scale: float = 0.0,
        graph_local_gnn_type: str = "CustomGatedGCN",
        graph_global_model_type: str = "Mamba_Hybrid_Degree_Noise",
    ):
        super().__init__()
        if mode not in ("hybrid", "seq", "graph"):
            raise ValueError(f"Invalid mode: {mode}")
        if seq_input not in ("both", "esm", "aa"):
            raise ValueError(f"Invalid seq_input: {seq_input}")
        self.mode = mode
        self.seq_input = seq_input
        self.seq_fusion = seq_fusion
        self.graph_fusion = graph_fusion
        self.seq_pool_mode = seq_pool_mode
        self.graph_fusion_gate = graph_fusion_gate
        self.hybrid_residual_scale = hybrid_residual_scale

        self.aa_proj = nn.Linear(aa_dim, seq_dim)
        self.esm_proj = nn.Linear(esm_dim, seq_dim)
        self.seq_concat_proj = nn.Linear(seq_dim * 2, seq_dim)
        self.seq_attn = nn.MultiheadAttention(seq_dim, attn_heads, batch_first=True)
        self.seq_ln = nn.LayerNorm(seq_dim)
        self.seq_pool = AttentionPool(seq_dim)
        self.chain_token_pool = AttentionPool(seq_dim)

        self.graph_encoder = GraphMambaEncoder(
            in_dim=graph_in_dim,
            hidden_dim=graph_hidden,
            layers=graph_layers,
            heads=graph_heads,
            pool_mode=graph_pool_mode,
            readout_mode=graph_readout_mode,
            layer_fusion=graph_layer_fusion,
            use_edge_mlp=graph_edge_mlp,
            local_gnn_type=graph_local_gnn_type,
            global_model_type=graph_global_model_type,
            dropout=graph_dropout,
            attn_dropout=graph_attn_dropout,
            attn_impl=graph_attn_impl,
        )
        self.graph_proj = nn.Linear(graph_hidden, seq_dim)
        self.graph_attn = nn.MultiheadAttention(seq_dim, attn_heads, batch_first=True)
        if self.graph_fusion_gate:
            self.graph_gate = nn.Sequential(
                nn.Linear(seq_dim * 2, seq_dim),
                nn.ReLU(),
                nn.Linear(seq_dim, seq_dim),
                nn.Sigmoid(),
            )

        self.head = _make_mlp_head(
            seq_dim * 2,
            hidden_dim=hybrid_head_hidden,
            depth=hybrid_head_depth,
            dropout=hybrid_head_dropout,
        )
        self.head_seq = _make_mlp_head(
            seq_dim,
            hidden_dim=seq_head_hidden,
            depth=seq_head_depth,
            dropout=seq_head_dropout,
        )
        self.head_graph = _make_mlp_head(
            seq_dim,
            hidden_dim=graph_head_hidden,
            depth=graph_head_depth,
            dropout=graph_head_dropout,
        )
        self.hybrid_residual_gate = nn.Sequential(
            nn.Linear(seq_dim * 2, seq_dim),
            nn.ReLU(),
            nn.Linear(seq_dim, 1),
            nn.Sigmoid(),
        )

    def fuse_seq(
        self,
        aa: torch.Tensor,
        aa_mask: torch.Tensor,
        esm: torch.Tensor,
        esm_mask: torch.Tensor,
        seq_mask: torch.Tensor,
    ) -> torch.Tensor:
        aa_proj = self.aa_proj(aa) if aa is not None else None
        esm_proj = self.esm_proj(esm) if esm is not None else None

        if self.seq_input == "aa":
            fused = aa_proj
            return fused * seq_mask.unsqueeze(-1)
        if self.seq_input == "esm":
            fused = esm_proj
            return fused * seq_mask.unsqueeze(-1)

        if self.seq_fusion == "concat":
            fused = self.seq_concat_proj(torch.cat([aa_proj, esm_proj], dim=-1))
            fused = self.seq_ln(fused)
            return fused * seq_mask.unsqueeze(-1)

        attn_out, _ = self.seq_attn(aa_proj, esm_proj, esm_proj, key_padding_mask=~esm_mask)
        fused = self.seq_ln(aa_proj + attn_out)
        return fused * seq_mask.unsqueeze(-1)

    def forward(
        self,
        graph_batch,
        aa_l=None,
        aa_h=None,
        aa_ag=None,
        esm_l=None,
        esm_h=None,
        esm_ag=None,
        aa_mask_l=None,
        aa_mask_h=None,
        aa_mask_ag=None,
        esm_mask_l=None,
        esm_mask_h=None,
        esm_mask_ag=None,
        split: str = "train",
        return_features: bool = False,
    ):
        if self.mode == "graph":
            if graph_batch is None:
                raise ValueError("graph_batch is required for graph-only mode")
            graph_emb = self.graph_encoder(graph_batch, split=split)
            graph_token = self.graph_proj(graph_emb)
            pred = self.head_graph(graph_token)
            if return_features:
                return pred, {
                    "seq_repr": None,
                    "graph_repr": graph_token,
                    "fused_repr": graph_token,
                }
            return pred

        if self.seq_input == "aa":
            mask_l = aa_mask_l
            mask_h = aa_mask_h
            mask_ag = aa_mask_ag
            esm_l = esm_h = esm_ag = None
            esm_mask_l = esm_mask_h = esm_mask_ag = None
        elif self.seq_input == "esm":
            mask_l = esm_mask_l
            mask_h = esm_mask_h
            mask_ag = esm_mask_ag
            aa_l = aa_h = aa_ag = None
            aa_mask_l = aa_mask_h = aa_mask_ag = None
        else:
            mask_l = aa_mask_l & esm_mask_l
            mask_h = aa_mask_h & esm_mask_h
            mask_ag = aa_mask_ag & esm_mask_ag

        l_seq = self.fuse_seq(aa_l, aa_mask_l, esm_l, esm_mask_l, mask_l)
        h_seq = self.fuse_seq(aa_h, aa_mask_h, esm_h, esm_mask_h, mask_h)
        ag_seq = self.fuse_seq(aa_ag, aa_mask_ag, esm_ag, esm_mask_ag, mask_ag)

        if self.seq_pool_mode == "attn":
            l_token = self.seq_pool(l_seq, mask_l)
            h_token = self.seq_pool(h_seq, mask_h)
            ag_token = self.seq_pool(ag_seq, mask_ag)
        else:
            l_token = masked_mean(l_seq, mask_l)
            h_token = masked_mean(h_seq, mask_h)
            ag_token = masked_mean(ag_seq, mask_ag)

        seq_tokens = torch.stack([l_token, h_token, ag_token], dim=1)
        # Learnable weighting over L/H/Ag branch tokens; more expressive than fixed mean.
        seq_pool = self.chain_token_pool(seq_tokens)

        if self.mode == "seq":
            pred = self.head_seq(seq_pool)
            if return_features:
                return pred, {
                    "seq_repr": seq_pool,
                    "graph_repr": None,
                    "fused_repr": seq_pool,
                }
            return pred

        graph_emb = self.graph_encoder(graph_batch, split=split)
        graph_token = self.graph_proj(graph_emb).unsqueeze(1)

        if self.graph_fusion == "concat":
            graph_vec = graph_token.squeeze(1)
            if self.graph_fusion_gate:
                gate = self.graph_gate(torch.cat([graph_vec, seq_pool], dim=-1))
                graph_vec = graph_vec * gate
            fused = torch.cat([graph_vec, seq_pool], dim=-1)
            pred = self.head(fused)
            if self.hybrid_residual_scale > 0:
                seq_pred = self.head_seq(seq_pool)
                graph_pred = self.head_graph(graph_vec)
                blend = self.hybrid_residual_gate(fused)
                base_pred = blend * seq_pred + (1.0 - blend) * graph_pred
                pred = pred + self.hybrid_residual_scale * base_pred
            if return_features:
                return pred, {
                    "seq_repr": seq_pool,
                    "graph_repr": graph_vec,
                    "fused_repr": fused,
                }
            return pred

        graph_ctx, _ = self.graph_attn(graph_token, seq_tokens, seq_tokens)
        graph_vec = graph_ctx.squeeze(1)
        if self.graph_fusion_gate:
            gate = self.graph_gate(torch.cat([graph_vec, seq_pool], dim=-1))
            graph_vec = graph_vec * gate
        fused = torch.cat([graph_vec, seq_pool], dim=-1)
        pred = self.head(fused)
        if self.hybrid_residual_scale > 0:
            seq_pred = self.head_seq(seq_pool)
            graph_pred = self.head_graph(graph_vec)
            blend = self.hybrid_residual_gate(fused)
            base_pred = blend * seq_pred + (1.0 - blend) * graph_pred
            pred = pred + self.hybrid_residual_scale * base_pred
        if return_features:
            return pred, {
                "seq_repr": seq_pool,
                "graph_repr": graph_vec,
                "fused_repr": fused,
            }
        return pred
