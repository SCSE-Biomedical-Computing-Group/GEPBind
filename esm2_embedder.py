import re
from typing import List, Optional, Tuple
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel, T5EncoderModel
from Bio import SeqIO
import numpy as np

class ESM2Embedder(nn.Module):
    """
    Input:  list[str] protein sequences (letters)
    Output: torch.FloatTensor [B, out_dim] (default out_dim=768)
    """
    def __init__(
        self,
        model_name: str = "facebook/esm2_t33_650M_UR50D",
        out_dim: int = 768,
        freeze_esm: bool = True,
        max_residues: int = 1022,      # residues, not counting CLS/EOS
        device: "Optional[str]" = None,
        use_cls: bool = False,
    ):
        super().__init__()
        self.max_residues = max_residues
        self.use_cls = use_cls
        self.model_name = model_name
        self.model_family = self._detect_model_family(model_name)

        # ProtT5 tokenizers are SentencePiece-based and should use slow tokenizer
        # to avoid fast-conversion failures on some transformer/tokenizers versions.
        use_fast = False if self.model_family == "prot_t5" else True
        self.tok = AutoTokenizer.from_pretrained(
            model_name,
            do_lower_case=False,
            use_fast=use_fast,
        )
        if self.model_family == "prot_t5":
            self.esm = T5EncoderModel.from_pretrained(model_name)
        else:
            self.esm = AutoModel.from_pretrained(model_name)

        hidden = self.esm.config.hidden_size  # 1280 for 650M
        self.proj = nn.Linear(hidden, out_dim)

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.to(self.device)

        if freeze_esm:
            for p in self.esm.parameters():
                p.requires_grad = False
            self.esm.eval()

    @staticmethod
    def _detect_model_family(model_name: str) -> str:
        name = model_name.lower()
        if "prot_t5" in name:
            return "prot_t5"
        if "prot_bert" in name:
            return "prot_bert"
        if "esm" in name:
            return "esm"
        return "generic"

    def _prepare_for_tokenizer(self, s: str) -> str:
        if self.model_family in {"prot_bert", "prot_t5"}:
            return " ".join(list(s))
        return s
    
    def unfreeze_last_layers(self, n: int) -> None:
        if n <= 0:
            return
        for p in self.esm.parameters():
            p.requires_grad = False
        layers = getattr(getattr(self.esm, "encoder", None), "layer", None)
        if layers is not None:
            for layer in layers[-n:]:
                for p in layer.parameters():
                    p.requires_grad = True
        # Unfreeze final layer norm if present.
        for name in ["layer_norm", "layernorm", "final_layer_norm"]:
            if hasattr(self.esm, name):
                for p in getattr(self.esm, name).parameters():
                    p.requires_grad = True
                break

    def _clean(self, s: str) -> str:
        s = s.strip().upper()
        s = re.sub(r"\s+", "", s)
        # map uncommon/ambiguous AAs to X
        s = s.replace("J", "X").replace("U", "X").replace("Z", "X").replace("O", "X").replace("B", "X")
        return s[: self.max_residues]

    def forward(self, seqs: List[str]) -> torch.Tensor:
        seqs = [self._clean(s) for s in seqs]
        seqs_tok = [self._prepare_for_tokenizer(s) for s in seqs]

        batch = self.tok(
            seqs_tok,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_residues + 2,  # allow CLS/EOS
            return_special_tokens_mask=True,
        )
        special_mask = batch.pop("special_tokens_mask").to(self.device)
        batch = {k: v.to(self.device) for k, v in batch.items()}

        if not any(p.requires_grad for p in self.esm.parameters()):
            with torch.inference_mode():
                out = self.esm(**batch)
        else:
            out = self.esm(**batch)

        x = out.last_hidden_state  # (B, T, H)

        if self.use_cls:
            pooled = x[:, 0, :]
        else:
            attn = batch["attention_mask"].to(dtype=x.dtype)  # (B, T)
            keep = attn * (1.0 - special_mask.to(dtype=x.dtype))
            keep_sum = keep.sum(dim=1, keepdim=True)
            keep = torch.where(keep_sum > 0.0, keep, attn)
            keep = keep.unsqueeze(-1)  # (B, T, 1)
            pooled = (x * keep).sum(dim=1) / keep.sum(dim=1).clamp(min=1.0)

        return self.proj(pooled)

    def forward_residue(self, seqs: List[str], max_len: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Return per-residue embeddings and a padding mask.
        Output:
          - embeddings: [B, L, out_dim]
          - mask: [B, L] (True for valid residues)
        """
        seqs = [self._clean(s) for s in seqs]
        if max_len is not None:
            seqs = [s[:max_len] for s in seqs]
        seqs_tok = [self._prepare_for_tokenizer(s) for s in seqs]

        max_res = max_len if max_len is not None else self.max_residues
        batch = self.tok(
            seqs_tok,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_res + 2,  # include CLS/EOS
            return_special_tokens_mask=True,
        )
        special_mask = batch.pop("special_tokens_mask").to(self.device)
        batch = {k: v.to(self.device) for k, v in batch.items()}

        if not any(p.requires_grad for p in self.esm.parameters()):
            with torch.inference_mode():
                out = self.esm(**batch)
        else:
            out = self.esm(**batch)

        x = out.last_hidden_state  # (B, T, H)
        attn = batch["attention_mask"]  # (B, T)
        keep = (attn > 0) & (special_mask == 0)

        # Build per-residue tensors by dropping all special tokens.
        lengths = keep.sum(dim=1).long()
        L = int(lengths.max().item()) if lengths.numel() > 0 else 0
        if max_len is not None:
            L = max_len
        if L == 0:
            emb = torch.zeros((len(seqs), 0, self.proj.out_features), device=self.device)
            mask = torch.zeros((len(seqs), 0), dtype=torch.bool, device=self.device)
            return emb, mask

        # Slice out residue tokens and pad to L.
        feats = []
        masks = []
        for i in range(len(seqs)):
            idx = torch.nonzero(keep[i], as_tuple=False).squeeze(-1)
            ln = min(int(idx.numel()), L)
            idx = idx[:ln]
            xi = x[i, idx, :] if ln > 0 else x[i, :0, :]
            if ln < L:
                pad = torch.zeros((L - ln, xi.size(-1)), device=xi.device, dtype=xi.dtype)
                xi = torch.cat([xi, pad], dim=0)
            feats.append(xi)

            mi = torch.zeros((L,), device=xi.device, dtype=torch.bool)
            mi[:ln] = True
            masks.append(mi)

        feats = torch.stack(feats, dim=0)
        masks = torch.stack(masks, dim=0)
        feats = self.proj(feats)
        return feats, masks


class AbLangResidueEmbedder(nn.Module):
    """
    AbLang wrapper that exposes forward_residue with the same interface used by training.
    """
    def __init__(
        self,
        chain: str = "heavy",
        out_dim: int = 768,
        model_folder: str = "download",
        freeze_esm: bool = True,
        max_residues: int = 1022,
        device: "Optional[str]" = None,
        use_cls: bool = False,
    ):
        super().__init__()
        if chain not in {"heavy", "light"}:
            raise ValueError("AbLang chain must be 'heavy' or 'light'.")
        try:
            import ablang
        except Exception as exc:
            raise RuntimeError(f"Failed to import ablang: {exc}") from exc

        self.max_residues = max_residues
        self.use_cls = use_cls
        # Keep AbLang on CPU for stability: CUDA path can trigger index/select failures
        # on some sequence/token edge-cases in the packaged implementation.
        self.device = torch.device("cpu")
        self.chain = chain
        self.ab = ablang.pretrained(chain=chain, model_folder=model_folder, device="cpu")
        self.ab_max_position = int(getattr(self.ab, "max_position", 128))
        if freeze_esm:
            self.ab.freeze()
        else:
            self.ab.unfreeze()

        with torch.no_grad():
            probe = self.ab(["A"], mode="rescoding", align=False)
        hidden = int(np.asarray(probe[0]).shape[-1])
        self.proj = nn.Linear(hidden, out_dim).to(self.device)

    def _clean(self, s: str) -> str:
        s = s.strip().upper()
        s = re.sub(r"\s+", "", s)
        # AbLang vocab does not include X; use '*' for unknown/ambiguous residues.
        s = s.replace("J", "*").replace("U", "*").replace("Z", "*").replace("O", "*").replace("B", "*")
        s = re.sub(r"[^ACDEFGHIKLMNPQRSTVWY*]", "*", s)
        # AbLang has an internal positional limit (~127/128 depending on chain).
        # Exceeding this causes embedding index errors.
        max_len = min(self.max_residues, self.ab_max_position)
        return s[:max_len]

    def unfreeze_last_layers(self, n: int) -> None:
        # AbLang library does not expose layer-wise unfreeze controls.
        # Switch to train mode when finetuning is requested.
        if n > 0:
            self.ab.unfreeze()

    def forward_residue(self, seqs: List[str], max_len: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        seqs = [self._clean(s) for s in seqs]
        if max_len is not None:
            seqs = [s[:max_len] for s in seqs]
        reps = self.ab(seqs, mode="rescoding", align=False)
        L = max((len(r) for r in reps), default=0)
        if max_len is not None:
            L = max_len
        if L == 0:
            emb = torch.zeros((len(seqs), 0, self.proj.out_features), device=self.device)
            mask = torch.zeros((len(seqs), 0), dtype=torch.bool, device=self.device)
            return emb, mask

        feats = []
        masks = []
        for r in reps:
            arr = torch.as_tensor(r, dtype=torch.float32, device=self.device)
            ln = min(arr.size(0), L)
            arr = arr[:ln]
            if ln < L:
                pad = torch.zeros((L - ln, arr.size(-1)), device=self.device, dtype=arr.dtype)
                arr = torch.cat([arr, pad], dim=0)
            feats.append(arr)
            m = torch.zeros((L,), device=self.device, dtype=torch.bool)
            m[:ln] = True
            masks.append(m)

        feats = torch.stack(feats, dim=0)
        masks = torch.stack(masks, dim=0)
        feats = self.proj(feats)
        return feats, masks


class AntiBERTyResidueEmbedder(nn.Module):
    """
    AntiBERTy wrapper that exposes forward_residue with the same interface used by training.
    """
    def __init__(
        self,
        out_dim: int = 768,
        freeze_esm: bool = True,
        max_residues: int = 1022,
        device: "Optional[str]" = None,
        use_cls: bool = False,
    ):
        super().__init__()
        try:
            from antiberty import AntiBERTyRunner
        except Exception as exc:
            raise RuntimeError(
                f"Failed to import antiberty. Ensure environment libs are visible (e.g., LD_LIBRARY_PATH). Error: {exc}"
            ) from exc

        self.max_residues = max_residues
        self.use_cls = use_cls
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.runner = AntiBERTyRunner()
        if freeze_esm and hasattr(self.runner, "model"):
            self.runner.model.eval()

        with torch.no_grad():
            probe = self.runner.embed(["A"], hidden_layer=-1)[0]
            hidden = int(probe.size(-1))
        self.proj = nn.Linear(hidden, out_dim).to(self.device)

    def _clean(self, s: str) -> str:
        s = s.strip().upper()
        s = re.sub(r"\s+", "", s)
        s = s.replace("J", "X").replace("U", "X").replace("Z", "X").replace("O", "X").replace("B", "X")
        return s[: self.max_residues]

    def unfreeze_last_layers(self, n: int) -> None:
        if n > 0 and hasattr(self.runner, "model"):
            self.runner.model.train()

    def forward_residue(self, seqs: List[str], max_len: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        seqs = [self._clean(s) for s in seqs]
        if max_len is not None:
            seqs = [s[:max_len] for s in seqs]

        reps = self.runner.embed(seqs, hidden_layer=-1)
        L = max((max(r.size(0) - 2, 0) for r in reps), default=0)  # strip CLS/SEP
        if max_len is not None:
            L = max_len
        if L == 0:
            emb = torch.zeros((len(seqs), 0, self.proj.out_features), device=self.device)
            mask = torch.zeros((len(seqs), 0), dtype=torch.bool, device=self.device)
            return emb, mask

        feats = []
        masks = []
        for r in reps:
            arr = r.to(self.device)
            if arr.size(0) >= 2:
                arr = arr[1:-1]  # drop CLS/SEP
            else:
                arr = arr[:0]
            ln = min(arr.size(0), L)
            arr = arr[:ln]
            if ln < L:
                pad = torch.zeros((L - ln, arr.size(-1)), device=self.device, dtype=arr.dtype)
                arr = torch.cat([arr, pad], dim=0)
            feats.append(arr)
            m = torch.zeros((L,), device=self.device, dtype=torch.bool)
            m[:ln] = True
            masks.append(m)

        feats = torch.stack(feats, dim=0)
        masks = torch.stack(masks, dim=0)
        feats = self.proj(feats)
        return feats, masks
    
def parse_fasta(fasta_path: str) -> tuple[list[str], list[str]]:
    names, seqs = [], []
    for record in SeqIO.parse(fasta_path, "fasta"):
        # keep record.name to match your original script behavior
        names.append(record.name)
        seqs.append(str(record.seq))
    return names, seqs
