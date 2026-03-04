import pandas as pd
from pathlib import Path
import torch
from torch.utils.data import Dataset
from Bio import SeqIO
from src.utils import log


def _load_fasta_map(fasta_path: str) -> dict[str, str]:
    seqs = {}
    with open(fasta_path, "r") as fh:
        for rec in SeqIO.parse(fh, "fasta"):
            seqs[str(rec.id).strip()] = str(rec.seq).strip()
    return seqs


class HybridAbAgDataset(Dataset):
    def __init__(self, pairs_csv: str, graph_pt: str, fasta_path: str):
        self.df = pd.read_csv(pairs_csv)
        if self.df.shape[1] < 3:
            raise ValueError(f"Expected >=3 columns in {pairs_csv}, got {self.df.shape[1]}")

        # Standardize columns
        cols = [c.strip().lower() for c in self.df.columns]
        if {"light", "heavy", "antigen"} <= set(cols):
            self.df = self.df.rename(columns={
                cols[cols.index("light")]: "light",
                cols[cols.index("heavy")]: "heavy",
                cols[cols.index("antigen")]: "antigen",
            })
        else:
            self.df.columns = ["light", "heavy", "antigen"] + list(self.df.columns[3:])

        self.has_labels = "delta_g" in self.df.columns

        data_list = torch.load(graph_pt)
        graph_by_pid = {}
        for d in data_list:
            if hasattr(d, "pid"):
                graph_by_pid[str(d.pid).upper()] = d
        self.graph_by_pid = graph_by_pid

        self.seq_map = _load_fasta_map(fasta_path)
        self.seq_map_graph = {}
        self._warned_graph_seq = False
        self._warned_mismatch = False

        rows = []
        for _, row in self.df.iterrows():
            light = str(row["light"])
            heavy = str(row["heavy"])
            antigen = str(row["antigen"])
            sample_id = str(row.get("sample_id", "")).strip()
            if sample_id:
                pid = sample_id.upper()
            else:
                pid = light.split("_", 1)[0].upper()
            if pid not in graph_by_pid:
                # Backward-compatible fallback to base PDB id.
                base_pid = str(row.get("pdb_id_base", "")).strip().upper()
                if not base_pid:
                    base_pid = light.split("_", 1)[0].upper()
                if base_pid not in graph_by_pid:
                    continue
                pid = base_pid
            if pid not in graph_by_pid:
                continue
            graph = graph_by_pid[pid]
            if hasattr(graph, "seq_L") and hasattr(graph, "seq_H") and hasattr(graph, "seq_Ag"):
                self.seq_map_graph[light] = str(graph.seq_L)
                self.seq_map_graph[heavy] = str(graph.seq_H)
                self.seq_map_graph[antigen] = str(graph.seq_Ag)
            if (
                light not in self.seq_map_graph
                or heavy not in self.seq_map_graph
                or antigen not in self.seq_map_graph
            ):
                if light not in self.seq_map or heavy not in self.seq_map or antigen not in self.seq_map:
                    continue
            rows.append(row)
        self.df = pd.DataFrame(rows).reset_index(drop=True)
        self._check_alignment_once()

    def __len__(self) -> int:
        return len(self.df)

    def _infer_aaindex_dim(self, graph) -> int:
        if hasattr(graph, "aaindex_dim"):
            val = graph.aaindex_dim
            if torch.is_tensor(val):
                return int(val.flatten()[0].item())
            return int(val)
        x_dim = int(graph.x.size(-1))
        return max(0, x_dim - 20 - 3 - 1)

    def _check_alignment_once(self):
        if self._warned_mismatch or self.df.empty:
            return
        row = self.df.iloc[0]
        pid = str(row.get("sample_id", "")).strip().upper()
        if not pid:
            pid = str(row["light"]).split("_", 1)[0].upper()
        graph = self.graph_by_pid.get(pid)
        if graph is None:
            base_pid = str(row.get("pdb_id_base", "")).strip().upper()
            if not base_pid:
                base_pid = str(row["light"]).split("_", 1)[0].upper()
            graph = self.graph_by_pid.get(base_pid)
        if graph is None:
            return
        aaindex_dim = self._infer_aaindex_dim(graph)
        start = 20 + aaindex_dim
        end = start + 3
        chain_onehot = graph.x[:, start:end]
        is_l = chain_onehot[:, 0] > 0.5
        is_h = chain_onehot[:, 1] > 0.5
        is_ag = chain_onehot[:, 2] > 0.5
        seq_l = self.seq_map_graph.get(row["light"], self.seq_map.get(row["light"], ""))
        seq_h = self.seq_map_graph.get(row["heavy"], self.seq_map.get(row["heavy"], ""))
        seq_ag = self.seq_map_graph.get(row["antigen"], self.seq_map.get(row["antigen"], ""))
        if len(seq_l) != int(is_l.sum()) or len(seq_h) != int(is_h.sum()) or len(seq_ag) != int(is_ag.sum()):
            log(
                f"Warning: sequence length mismatch for {pid}: "
                f"L {len(seq_l)}/{int(is_l.sum())}, "
                f"H {len(seq_h)}/{int(is_h.sum())}, "
                f"Ag {len(seq_ag)}/{int(is_ag.sum())}",
                print_also=True,
            )
            self._warned_mismatch = True

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        light = str(row["light"])
        heavy = str(row["heavy"])
        antigen = str(row["antigen"])
        pid = str(row.get("sample_id", "")).strip().upper()
        if not pid:
            pid = light.split("_", 1)[0].upper()
        if pid not in self.graph_by_pid:
            base_pid = str(row.get("pdb_id_base", "")).strip().upper()
            if not base_pid:
                base_pid = light.split("_", 1)[0].upper()
            pid = base_pid
        graph = self.graph_by_pid[pid]
        use_graph_seq = hasattr(graph, "seq_L") and hasattr(graph, "seq_H") and hasattr(graph, "seq_Ag")
        y = float(row["delta_g"]) if self.has_labels else 0.0
        if use_graph_seq:
            light_seq = str(graph.seq_L)
            heavy_seq = str(graph.seq_H)
            antigen_seq = str(graph.seq_Ag)
        else:
            if not self._warned_graph_seq:
                log(
                    "Warning: graph sequences missing; falling back to FASTA sequences.",
                    print_also=True,
                )
                self._warned_graph_seq = True
            light_seq = self.seq_map[light]
            heavy_seq = self.seq_map[heavy]
            antigen_seq = self.seq_map[antigen]
        return {
            "index": idx,
            "light_id": light,
            "heavy_id": heavy,
            "antigen_id": antigen,
            "light_seq": light_seq,
            "heavy_seq": heavy_seq,
            "antigen_seq": antigen_seq,
            "graph": graph,
            "y": y,
        }
