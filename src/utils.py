from __future__ import print_function, division
import numpy as np
import torch
import torch.utils.data
from datetime import datetime
import csv
from Bio import SeqIO
from torch.optim import Optimizer
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from pathlib import Path
import hashlib
from typing import Optional
from sklearn.decomposition import PCA

class PairedDataset(torch.utils.data.Dataset):
    def __init__(self, lchain, hchain, antigen, label):
        self.lchain = lchain
        self.hchain = hchain
        self.antigen = antigen
        self.label = label

    def __len__(self):
        return len(self.lchain)

    def __getitem__(self, i):
        return self.lchain[i], self.hchain[i], self.antigen[i], self.label[i]

def collate_paired_sequences(args):
    x0 = [a[0] for a in args]
    x1 = [a[1] for a in args]
    x2 = [a[2] for a in args]
    y = [a[3] for a in args]
    return x0, x1, x2, torch.stack(y, 0)

def log(m, file=None, timestamped=True, print_also=False):
    curr_time = f"[{datetime.now().strftime('%Y-%m-%d-%H:%M:%S')}] "  # 代码根据timestamped参数决定是否在日志信息前面添加时间戳
    log_string = f"{curr_time if timestamped else ''}{m}"  # m是输入参数，代表要打印的日志信息
    if file is None:
        print(log_string)
    else:
        # file参数不为None，则将日志信息写入文件，并根据print_also参数决定是否同时打印到标准输出中
        print(log_string, file=file)
        if print_also:
            print(log_string)
        file.flush()  # 如果写入文件后，需要调用file.flush()方法将缓冲区中的数据刷新到磁盘上


def NormalizeData(train_tensor):
    min_val = torch.min(train_tensor)
    max_val = torch.max(train_tensor)
    # print('min,max:',min_val, max_val)
    normalized_train_tensor = (train_tensor - min_val) / (max_val - min_val)
    return normalized_train_tensor

# r2 score
def r_squared(y_true, y_pred):
    y_true = y_true.cpu().detach().numpy()  # 将张量转换为numpy数组
    y_pred = y_pred.cpu().detach().numpy()
    mean_value = np.mean(y_true)
    tss = np.sum((y_true - mean_value)**2)
    rss = np.sum((y_true - y_pred)**2)
    r_squared = 1 - rss / tss

    return r_squared

def pearsonr(y_true, y_pred):
    y_true = y_true.cpu().detach().numpy()
    y_pred = y_pred.cpu().detach().numpy()
    mean_yt = np.mean(y_true)
    mean_yp = np.mean(y_pred)

    yt_dev = y_true - mean_yt
    yp_dev = y_pred - mean_yp

    numerator = np.sum(yt_dev * yp_dev)
    denominator = np.sqrt(np.sum(yt_dev ** 2)) * np.sqrt(np.sum(yp_dev ** 2))

    correlation = numerator / denominator

    return correlation


# get embedding dictionary
def embed_dict(fastaPath, embeddingPath):
    names = [record.name for record in SeqIO.parse(fastaPath, "fasta")]

    # Load embeddings robustly:
    # - Supports files with or without a header row
    # - If the first row is exactly 0..767, treat it as a header row and drop it
    df = pd.read_csv(embeddingPath, header=None)
    if df.shape[1] < 768:
        raise ValueError(f"Expected >=768 columns in embeddings CSV, got {df.shape[1]} from {embeddingPath}")
    if df.shape[1] > 768:
        df = df.iloc[:, :768]

    first_row = df.iloc[0].to_numpy()
    if first_row.shape[0] == 768 and np.allclose(first_row, np.arange(768, dtype=first_row.dtype)):
        df = df.iloc[1:, :]

    if len(names) != len(df):
        raise ValueError(
            f"FASTA has {len(names)} sequences but embeddings file has {len(df)} rows: {embeddingPath}. "
            "Ensure the embedding rows are aligned with FASTA order."
        )

    arr = df.to_numpy(dtype=np.float32, copy=False)
    tensor = torch.from_numpy(arr)
    return dict(zip(names, tensor))

# get aaindex1 feature dictionary
def seq_aaindex_dict(protein_set, fastaPath, max_len=256, seqs=None):

    # Method expects AAindex1 features reduced to 20 dims via PCA.
    # If datasets/aaindex_pca.csv is missing, generate it once from aaindex1.csv.
    aaindex_pca_path = Path('datasets/aaindex_pca.csv')
    aaindex1_path = Path('datasets/aaindex1.csv')
    if not aaindex_pca_path.exists():
        if not aaindex1_path.exists():
            raise FileNotFoundError(
                "Missing AAindex files: expected datasets/aaindex_pca.csv or datasets/aaindex1.csv"
            )

        df_full = pd.read_csv(str(aaindex1_path), header=0)
        if 'AA' not in df_full.columns:
            raise ValueError(f"AAindex1 file missing 'AA' column: {aaindex1_path}")

        # Fit PCA on the 20 amino acids × 544 indices table.
        X = df_full.drop(columns=['AA']).to_numpy(dtype=np.float32, copy=False)
        scaler = MinMaxScaler()
        X = scaler.fit_transform(X)
        pca = PCA(n_components=20, random_state=0)
        Z = pca.fit_transform(X)

        df_pca = pd.DataFrame(Z, columns=[f"PC{i+1}" for i in range(20)])
        df_pca.insert(0, 'AA', df_full['AA'].astype(str))
        aaindex_pca_path.parent.mkdir(parents=True, exist_ok=True)
        df_pca.to_csv(str(aaindex_pca_path), index=False)

    df = pd.read_csv(str(aaindex_pca_path), header=0)
    # 选取的相关性较高的特征
    # 对除了第一列的每一列的值进行归一化
    # df = df.iloc[:, 1:]
    # df = (df - df.min()) / (df.max() - df.min())

    scaler = MinMaxScaler()
    columns_to_normalize = df.columns[1:]
    df[columns_to_normalize] = scaler.fit_transform(df[columns_to_normalize])
    # print(df)
    # feature_selected = [10, 13, 53, 55, 56, 57, 67, 70, 73, 112,
    #                     114, 130, 145, 150, 152, 209, 210, 212, 213, 214,
    #                     215, 216, 219, 220, 239, 257, 258, 260, 261, 262,
    #                     263, 264, 265, 266, 267, 268, 269, 272, 273, 275,
    #                     276, 277, 278, 279, 280, 285, 286, 287, 288, 289,
    #                     290, 291, 292, 293, 313, 315, 316, 317, 319, 338,
    #                     339, 340, 341, 343, 345, 346, 347, 348, 349, 350,
    #                     355, 360, 364, 380, 384, 386, 388, 390, 391, 396,
    #                     423, 434, 445, 446, 447, 483, 489, 509, 512, 515,
    #                     517, 518, 519, 520, 521, 522, 523, 524, 525, 526, 527, 528, 530]
    feature_selected = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19]
    # print(df.columns[19])
    for i in range(len(feature_selected)):
        feature_selected[i] = feature_selected[i]+1
    column_names = df.columns[feature_selected]  # 103
    # print(column_names)
    groups = df.groupby('AA')
    results_dict = {}  # aa对应的特征 字典
    for group_name, group in groups:
        # Keep original structure (list-of-lists) but only take the first row per AA,
        # since that is what the downstream code uses.
        row0 = group.iloc[0]
        results_dict[group_name] = row0[column_names].tolist()

    # Pre-build lookup tensors once (much faster than per-residue torch.tensor(...))
    aa_lookup = {
        aa: torch.tensor(vec, dtype=torch.float32)
        for aa, vec in results_dict.items()
    }
    # Fallback for unknown/ambiguous residues
    zero = torch.zeros(len(feature_selected), dtype=torch.float32)

    # Cache AAindex tensors on disk so we don't recompute them every fold/run.
    # Cache lives next to the FASTA (typically datasets/aaindex_cache.pt).
    cache_path = (Path(fastaPath).parent / 'aaindex_cache.pt')
    cache: dict[str, torch.Tensor]
    if cache_path.exists():
        try:
            cache = torch.load(str(cache_path), map_location='cpu')
        except Exception:
            cache = {}
    else:
        cache = {}

    def _cache_key(pid: str, m: int, seq: Optional[str] = None) -> str:
        if seq is None:
            return f"{pid}__len{m}"
        digest = hashlib.md5(seq.encode("utf-8")).hexdigest()
        return f"{pid}__len{m}__h{digest}"

    seq_dict = {}
    updated = False
    for protein_id in protein_set:
        seq_override = seqs.get(protein_id) if seqs is not None else None
        key = _cache_key(protein_id, max_len, seq_override)
        if key in cache:
            seq_dict[protein_id] = cache[key]
            continue

        # Backward compatibility: older cache files may store just protein_id -> tensor
        if seq_override is None and protein_id in cache and isinstance(cache[protein_id], torch.Tensor):
            feats = cache[protein_id]
            if feats.dim() == 2 and feats.size(1) == len(feature_selected):
                if feats.size(0) < max_len:
                    pad = zero.expand(max_len - feats.size(0), -1)
                    feats = torch.cat([feats, pad], dim=0)
                else:
                    feats = feats[:max_len]
                feats = feats.contiguous().cpu().to(dtype=torch.float32)
                seq_dict[protein_id] = feats
                cache[key] = feats
                updated = True
                continue

        if seqs is not None and protein_id in seqs:
            seq = seqs[protein_id]
        else:
            seq = id2seq(protein_id, fastaPath)
        # Build [L, 20] then pad/truncate to [max_len, 20]
        feats = torch.stack([aa_lookup.get(aa, zero) for aa in seq], dim=0)
        if feats.size(0) < max_len:
            pad = zero.expand(max_len - feats.size(0), -1)
            feats = torch.cat([feats, pad], dim=0)
        else:
            feats = feats[:max_len]

        feats = feats.contiguous().cpu().to(dtype=torch.float32)
        seq_dict[protein_id] = feats
        cache[key] = feats
        updated = True

    if updated:
        try:
            torch.save(cache, str(cache_path))
        except Exception:
            # Non-fatal: training can proceed without caching
            pass

    return seq_dict

# get sequence from id
def id2seq(aa_id, fastaPath):
    aa_id = str(aa_id).strip()
    seq_lines = []
    found = False
    with open(fastaPath) as f:
        for line in f:
            if line.startswith(">"):
                header = line[1:].strip().split()[0]
                if found:
                    break
                found = header == aa_id
                continue
            if found:
                seq_lines.append(line.strip())
    if found and seq_lines:
        return "".join(seq_lines)
    return "A"

class SAM(Optimizer):
    """Sharpness-Aware Minimization (SAM) optimizer.

    This is the standard two-step SAM update:
      1) take an ascent step to w + e(w)
      2) take a descent step from w using gradients at w + e(w)

    Usage patterns supported:
      - optimizer.first_step(zero_grad=True); optimizer.second_step(zero_grad=True)
      - optimizer.step(closure) where closure does forward+loss+backward
    """

    def __init__(self, params, base_optimizer, rho: float = 0.05, adaptive: bool = False, **kwargs):
        if rho < 0.0:
            raise ValueError(f"Invalid rho, should be non-negative: {rho}")
        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super().__init__(params, defaults)
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)

    @torch.no_grad()
    def first_step(self, zero_grad: bool = False):
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            rho = group["rho"]
            adaptive = group.get("adaptive", False)
            scale = rho / (grad_norm + 1e-12)

            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("SAM does not support sparse gradients")

                e_w = (p.abs() if adaptive else 1.0) * p.grad * scale
                p.add_(e_w)
                self.state[p]["e_w"] = e_w

        if zero_grad:
            self.zero_grad(set_to_none=True)

    @torch.no_grad()
    def second_step(self, zero_grad: bool = False):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                e_w = self.state[p].get("e_w", None)
                if e_w is None:
                    continue
                p.sub_(e_w)

        self.base_optimizer.step()

        if zero_grad:
            self.zero_grad(set_to_none=True)

    @torch.no_grad()
    def step(self, closure=None):
        if closure is None:
            raise RuntimeError("SAM requires closure, but it was not provided")

        loss = closure()
        self.first_step(zero_grad=True)
        closure()
        self.second_step(zero_grad=True)
        return loss

    def _grad_norm(self) -> torch.Tensor:
        device = self.param_groups[0]["params"][0].device
        norms = []
        for group in self.param_groups:
            adaptive = group.get("adaptive", False)
            for p in group["params"]:
                if p.grad is None:
                    continue
                if adaptive:
                    norms.append(((p.abs() * p.grad).norm(p=2)).to(device))
                else:
                    norms.append((p.grad.norm(p=2)).to(device))
        if not norms:
            return torch.zeros((), device=device)
        return torch.norm(torch.stack(norms), p=2)
