# linear_encoders.py
# Custom encoders for ABAG-DG (no LazyLinear; LapPE gets full emb_dim)

import torch
import torch.nn as nn
from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.register import (
    register_node_encoder, register_edge_encoder,
    node_encoder_dict, edge_encoder_dict,
)

# -----------------------------
# Node: simple linear x -> emb_dim (kept for other configs if needed)
# -----------------------------
if 'ABAGLinearNode' not in node_encoder_dict:
    @register_node_encoder('ABAGLinearNode')
    class ABAGLinearNodeEncoder(nn.Module):
        def __init__(self, emb_dim: int):
            super().__init__()
            in_dim = int(getattr(cfg.share, 'dim_in', 0))
            if in_dim <= 0:
                raise ValueError(f"[ABAGLinearNode] cfg.share.dim_in={in_dim} (expected > 0)")
            self.proj = nn.Linear(in_dim, emb_dim, bias=True)

        def forward(self, batch):
            batch.x = self.proj(batch.x.float())
            return batch


# -----------------------------
# Edge: linear edge_attr -> emb_dim
# -----------------------------
if 'ABAGLinearEdge' not in edge_encoder_dict:
    @register_edge_encoder('ABAGLinearEdge')
    class ABAGLinearEdgeEncoder(nn.Module):
        def __init__(self, emb_dim: int):
            super().__init__()
            edge_in = getattr(cfg.share, 'edge_in', None)
            if edge_in is None:
                edge_in = 16  # set cfg.share.edge_in in YAML if different
            edge_in = int(edge_in)
            if edge_in <= 0:
                raise ValueError(f"[ABAGLinearEdge] edge_in={edge_in} (expected > 0)")
            self.proj = nn.Linear(edge_in, emb_dim, bias=True)

        def forward(self, batch):
            if getattr(batch, 'edge_attr', None) is not None:
                batch.edge_attr = self.proj(batch.edge_attr.float())
            return batch


# -----------------------------
# Combo: ABAGLinearNode+LapPE  -> just call the repo's LapPE with full emb_dim
# Because LapPENodeEncoder EXPECTS emb_dim > dim_pe and does (x-proj || PE) internally.
# -----------------------------
if 'ABAGLinearNode+LapPE' not in node_encoder_dict:
    @register_node_encoder('ABABLinearNode+LapPE')  # <-- typo guard (DON'T USE)
    class _DoNotUse(nn.Module):
        def __init__(self, emb_dim: int):
            super().__init__()
            raise RuntimeError("Do not use this name.")

if 'ABAGLinearNode+LapPE' not in node_encoder_dict:
    @register_node_encoder('ABAGLinearNode+LapPE')
    class ABAGLinearNodeLapPE(nn.Module):
        def __init__(self, emb_dim: int):
            super().__init__()
            pe_dim = int(getattr(cfg.posenc_LapPE, 'dim_pe', 16))
            if emb_dim <= pe_dim:
                raise ValueError(
                    f"[ABAGLinearNode+LapPE] emb_dim ({emb_dim}) must be > posenc_LapPE.dim_pe ({pe_dim})"
                )
            LapPEEnc = node_encoder_dict['LapPE']
            # IMPORTANT: give FULL emb_dim here
            self.enc_lap = LapPEEnc(emb_dim)

        def forward(self, batch):
            # LapPE encoder will read raw batch.x and produce [emb_dim] by itself
            return self.enc_lap(batch)
