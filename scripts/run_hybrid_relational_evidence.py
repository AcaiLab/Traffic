import argparse
import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from run_large_scale_framework_benchmark import TYPE_WITH_BG, VEHICLE_TYPES
from run_large_scale_foundation_framework import label_arrays, load_view, catalog_lookup
from run_segment_foundation_transformer import cap_indices, extract_segment_view, segment_cache_path
from run_unified_relational_benchmark import resolve_device


VARIANT_ALIASES = {
    "proposed_class_gated_multires_mtl": "hybrid_gated_adapter_class_gate_attnpool",
    "proposed_cgmr_mtl": "hybrid_gated_adapter_class_gate_attnpool",
}


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def expand_variant(variant: str) -> str:
    return VARIANT_ALIASES.get(variant, variant)


def canonical_variant(variant: str) -> str:
    base = expand_variant(variant)
    changed = True
    suffixes = (
        "_no_consistency",
        "_no_aux",
        "_no_gate",
        "_balanced_type",
        "_attnpool",
        "_hierarchy_first",
        "_class_gate",
    )
    while changed:
        changed = False
        for suffix in suffixes:
            if base.endswith(suffix):
                base = base[: -len(suffix)]
                changed = True
    return base


def is_hybrid_variant(variant: str) -> bool:
    return canonical_variant(variant).startswith("hybrid")


def is_hierarchy_first_variant(variant: str) -> bool:
    return "_hierarchy_first" in expand_variant(variant)


def is_balanced_type_variant(variant: str) -> bool:
    return "_balanced_type" in expand_variant(variant)


def is_attention_pool_variant(variant: str) -> bool:
    return "_attnpool" in expand_variant(variant)


def is_class_gate_variant(variant: str) -> bool:
    return "_class_gate" in expand_variant(variant)


def load_npz(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(path)
    data = np.load(path, allow_pickle=True)
    return {key: data[key] for key in data.files}


def primary_feature_file(embed_dir: Path, view: str, dataset: str, split: str) -> Path:
    if dataset in {"melaudis", "idmt"}:
        name = {"melaudis": "MELAUDIS", "idmt": "IDMT"}[dataset]
        return embed_dir / f"{view}_{name}_detection_{split}_full.npz"
    return embed_dir / f"{view}_{dataset}_relational_{split}_full.npz"


def load_clip_view(embed_dir: Path, dataset: str, scope: str):
    if dataset in {"melaudis", "idmt"}:
        ast_train = load_npz(primary_feature_file(embed_dir, "ast", dataset, "train"))
        ast_test = load_npz(primary_feature_file(embed_dir, "ast", dataset, "test"))
        clap_train = load_npz(primary_feature_file(embed_dir, "clap", dataset, "train"))
        clap_test = load_npz(primary_feature_file(embed_dir, "clap", dataset, "test"))
        if list(ast_train["paths"]) != list(clap_train["paths"]) or list(ast_test["paths"]) != list(clap_test["paths"]):
            raise ValueError(f"AST/CLAP path mismatch for {dataset}")
        return (
            np.hstack([ast_train["features"], clap_train["features"]]).astype(np.float32),
            np.asarray(ast_train["paths"], dtype=str),
            ast_train["labels"].astype(str),
            np.hstack([ast_test["features"], clap_test["features"]]).astype(np.float32),
            np.asarray(ast_test["paths"], dtype=str),
            ast_test["labels"].astype(str),
        )
    return load_view(embed_dir, "ast_clap", dataset, scope)


def active_type_mask(type_y: np.ndarray) -> np.ndarray:
    mask = np.zeros(len(TYPE_WITH_BG), dtype=bool)
    mask[0] = True
    mask[np.unique(type_y[type_y >= 0])] = True
    return mask


def apply_class_mask(logits: torch.Tensor, active_mask: torch.Tensor) -> torch.Tensor:
    inactive = ~active_mask
    if bool(inactive.any()):
        logits = logits.clone()
        logits[:, inactive] = -1.0e4
    return logits


def class_weights(labels: np.ndarray, classes: int, device: torch.device, active_mask: np.ndarray | None = None) -> torch.Tensor:
    obs = labels[labels >= 0]
    counts = np.bincount(obs, minlength=classes).astype(np.float32)
    weights = np.ones(classes, dtype=np.float32)
    active = np.arange(classes) if active_mask is None else np.where(active_mask)[0]
    total = counts[active].sum()
    weights[active] = total / np.maximum(len(active) * counts[active], 1.0)
    return torch.from_numpy(weights).float().to(device)


def class_counts(labels: np.ndarray, classes: int, device: torch.device, active_mask: np.ndarray | None = None) -> torch.Tensor:
    obs = labels[labels >= 0]
    counts = np.bincount(obs, minlength=classes).astype(np.float32)
    if active_mask is not None:
        inactive = ~active_mask
        counts[inactive] = 0.0
    counts = np.maximum(counts, 1.0)
    return torch.from_numpy(counts).float().to(device)


def split_fit_val(det: np.ndarray, type_y: np.ndarray, val_fraction: float, seed: int):
    idx = np.arange(len(det))
    if val_fraction <= 0 or len(idx) < 8:
        return idx, np.empty(0, dtype=np.int64)
    strata = np.array([f"{d}_{t}" for d, t in zip(det, type_y)])
    _, counts = np.unique(strata, return_counts=True)
    stratify = strata if len(counts) > 1 and int(counts.min()) >= 2 else det
    fit_idx, val_idx = train_test_split(idx, test_size=val_fraction, random_state=seed, stratify=stratify)
    return np.asarray(fit_idx), np.asarray(val_idx)


def focal_ce(logits: torch.Tensor, target: torch.Tensor, weights: torch.Tensor, gamma: float) -> torch.Tensor:
    log_probs = F.log_softmax(logits, dim=1)
    row = torch.arange(target.shape[0], device=target.device)
    nll = -log_probs[row, target]
    pt = log_probs.exp()[row, target].clamp_min(1.0e-8)
    return (nll * weights[target] * (1.0 - pt).pow(gamma)).mean()


def balanced_softmax_focal_ce(logits: torch.Tensor, target: torch.Tensor, counts: torch.Tensor, gamma: float) -> torch.Tensor:
    adjusted = logits + counts.clamp_min(1.0).log().unsqueeze(0)
    weights = torch.ones_like(counts)
    return focal_ce(adjusted, target, weights, gamma)


def type_ce(logits: torch.Tensor, target: torch.Tensor, weights: torch.Tensor, counts: torch.Tensor, args, variant: str) -> torch.Tensor:
    if is_balanced_type_variant(variant):
        return balanced_softmax_focal_ce(logits, target, counts, args.focal_gamma)
    return focal_ce(logits, target, weights, args.focal_gamma)


def supcon_loss(z: torch.Tensor, labels: torch.Tensor, temperature: float) -> torch.Tensor:
    z = F.normalize(z, dim=1)
    logits = (z @ z.T) / temperature
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    eye = torch.eye(z.shape[0], dtype=torch.bool, device=z.device)
    same = labels[:, None].eq(labels[None, :]) & ~eye
    if not bool(same.any()):
        return torch.zeros((), device=z.device)
    log_prob = logits - torch.logsumexp(logits.masked_fill(eye, -1.0e9), dim=1, keepdim=True)
    per_row = -(log_prob * same.float()).sum(dim=1) / same.float().sum(dim=1).clamp_min(1.0)
    return per_row[same.any(dim=1)].mean()


class ClipBranch(nn.Module):
    def __init__(self, in_dim: int, hidden: int, bottleneck: int, dropout: float, use_adapter: bool):
        super().__init__()
        self.use_adapter = use_adapter
        self.in_norm = nn.LayerNorm(in_dim)
        self.input = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout))
        self.adapter = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, bottleneck),
            nn.GELU(),
            nn.Linear(bottleneck, hidden),
        )
        self.adapter_scale = nn.Parameter(torch.tensor(0.1 if use_adapter else 0.0))
        self.post = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.decoder = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, in_dim))
        if not use_adapter:
            self.adapter_scale.requires_grad_(False)
            for param in self.adapter.parameters():
                param.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.input(self.in_norm(x))
        if self.use_adapter:
            h = h + self.adapter_scale * self.adapter(h)
        h = self.post(h)
        return h, self.decoder(h)


class SegmentBranch(nn.Module):
    def __init__(
        self,
        ast_dim: int,
        clap_dim: int,
        d_model: int,
        hidden: int,
        heads: int,
        layers: int,
        dropout: float,
        pooling: str = "cls",
    ):
        super().__init__()
        self.pooling = pooling
        self.ast_proj = nn.Sequential(nn.LayerNorm(ast_dim), nn.Linear(ast_dim, d_model))
        self.clap_proj = nn.Sequential(nn.LayerNorm(clap_dim), nn.Linear(clap_dim, d_model))
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.attn = (
            nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model // 2), nn.Tanh(), nn.Linear(d_model // 2, 1))
            if pooling == "attention"
            else None
        )
        self.out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, hidden), nn.GELU(), nn.Dropout(dropout))

    def forward(self, ast_seq: torch.Tensor, clap_seq: torch.Tensor) -> torch.Tensor:
        tokens = torch.cat([self.ast_proj(ast_seq), self.clap_proj(clap_seq)], dim=1)
        if self.pooling == "attention":
            if self.attn is None:
                raise RuntimeError("Attention pooling requested without an attention module")
            encoded = self.encoder(tokens)
            weights = torch.softmax(self.attn(encoded), dim=1)
            pooled = torch.sum(weights * encoded, dim=1)
        else:
            cls = self.cls.expand(tokens.shape[0], -1, -1)
            encoded = self.encoder(torch.cat([cls, tokens], dim=1))
            pooled = encoded[:, 0]
        return self.out(pooled)


class FeatureMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class OneHeadHierarchyNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int, dropout: float, active_mask: np.ndarray):
        super().__init__()
        self.register_buffer("active_mask", torch.from_numpy(active_mask.astype(bool)))
        self.net = FeatureMLP(in_dim, len(TYPE_WITH_BG), hidden, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return apply_class_mask(self.net(x), self.active_mask)


class HybridRelationalEvidenceNet(nn.Module):
    def __init__(
        self,
        clip_dim: int,
        ast_dim: int,
        clap_dim: int,
        hidden: int,
        bottleneck: int,
        d_model: int,
        heads: int,
        layers: int,
        dropout: float,
        variant: str,
        active_mask: np.ndarray,
    ):
        super().__init__()
        self.variant = variant
        self.effective_variant = expand_variant(variant)
        self.base_variant = canonical_variant(self.effective_variant)
        self.use_clip = self.base_variant in {"clip_mtl", "clip_adapter_mtl", "hybrid_gated", "hybrid_gated_adapter"}
        self.use_segment = self.base_variant in {"segment_transformer", "hybrid_gated", "hybrid_gated_adapter"}
        self.use_adapter = self.base_variant in {"clip_adapter_mtl", "hybrid_gated_adapter"}
        self.use_class_gate = is_class_gate_variant(self.effective_variant)
        self.register_buffer("active_mask", torch.from_numpy(active_mask.astype(bool)))
        self.clip = ClipBranch(clip_dim, hidden, bottleneck, dropout, self.use_adapter)
        segment_pooling = "attention" if is_attention_pool_variant(self.effective_variant) else "cls"
        self.segment = SegmentBranch(ast_dim, clap_dim, d_model, hidden, heads, layers, dropout, segment_pooling)
        self.gate = nn.Sequential(
            nn.LayerNorm(hidden * 4),
            nn.Linear(hidden * 4, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1 + len(TYPE_WITH_BG) if self.use_class_gate else 2),
        )
        self.det_head = nn.Linear(hidden, 2)
        self.type_head = nn.Linear(hidden, len(TYPE_WITH_BG))
        self.evidence_head = nn.Linear(hidden, len(TYPE_WITH_BG))
        self.clip_det_aux = nn.Linear(hidden, 2)
        self.clip_type_aux = nn.Linear(hidden, len(TYPE_WITH_BG))
        self.seg_det_aux = nn.Linear(hidden, 2)
        self.seg_type_aux = nn.Linear(hidden, len(TYPE_WITH_BG))
        self.proj = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, bottleneck))
        if not self.use_clip:
            for param in self.clip.parameters():
                param.requires_grad_(False)
        if not self.use_segment:
            for param in self.segment.parameters():
                param.requires_grad_(False)
        if not is_hybrid_variant(self.effective_variant):
            for module in [self.gate, self.clip_det_aux, self.clip_type_aux, self.seg_det_aux, self.seg_type_aux, self.proj]:
                for param in module.parameters():
                    param.requires_grad_(False)

    def forward(self, clip_x: torch.Tensor, ast_seq: torch.Tensor, clap_seq: torch.Tensor) -> dict[str, torch.Tensor]:
        clip_h, recon = self.clip(clip_x)
        seg_h = self.segment(ast_seq, clap_seq)
        if self.base_variant in {"clip_mtl", "clip_adapter_mtl"}:
            fused_det = fused_type = clip_h
            gate = torch.zeros(clip_x.shape[0], 2, device=clip_x.device)
        elif self.base_variant == "segment_transformer":
            fused_det = fused_type = seg_h
            gate = torch.ones(clip_x.shape[0], 2, device=clip_x.device)
        else:
            if self.effective_variant.endswith("_no_gate"):
                gate = torch.full((clip_x.shape[0], 2), 0.5, device=clip_x.device)
            elif self.use_class_gate:
                gate_input = torch.cat([clip_h, seg_h, (clip_h - seg_h).abs(), clip_h * seg_h], dim=1)
                raw_gate = torch.sigmoid(self.gate(gate_input))
                det_gate = raw_gate[:, :1]
                type_gate = raw_gate[:, 1:]
                clip_det_logits = self.clip_det_aux(clip_h)
                seg_det_logits = self.seg_det_aux(seg_h)
                clip_type_logits = apply_class_mask(self.clip_type_aux(clip_h), self.active_mask)
                seg_type_logits = apply_class_mask(self.seg_type_aux(seg_h), self.active_mask)
                det_logits = (1.0 - det_gate) * clip_det_logits + det_gate * seg_det_logits
                type_logits = apply_class_mask((1.0 - type_gate) * clip_type_logits + type_gate * seg_type_logits, self.active_mask)
                type_gate_mean = type_gate[:, self.active_mask].mean(dim=1, keepdim=True)
                fused_type = (1.0 - type_gate_mean) * clip_h + type_gate_mean * seg_h
                evidence = apply_class_mask(self.evidence_head(fused_type), self.active_mask)
                return {
                    "det": det_logits,
                    "type": type_logits,
                    "evidence": evidence,
                    "clip_det": clip_det_logits,
                    "clip_type": clip_type_logits,
                    "seg_det": seg_det_logits,
                    "seg_type": seg_type_logits,
                    "proj": self.proj(fused_type),
                    "recon": recon,
                    "gate": torch.cat([det_gate, type_gate_mean], dim=1),
                }
            else:
                gate_input = torch.cat([clip_h, seg_h, (clip_h - seg_h).abs(), clip_h * seg_h], dim=1)
                gate = torch.sigmoid(self.gate(gate_input))
            fused_det = (1.0 - gate[:, :1]) * clip_h + gate[:, :1] * seg_h
            fused_type = (1.0 - gate[:, 1:2]) * clip_h + gate[:, 1:2] * seg_h
        type_logits = apply_class_mask(self.type_head(fused_type), self.active_mask)
        evidence = apply_class_mask(self.evidence_head(fused_type), self.active_mask)
        return {
            "det": self.det_head(fused_det),
            "type": type_logits,
            "evidence": evidence,
            "clip_det": self.clip_det_aux(clip_h),
            "clip_type": apply_class_mask(self.clip_type_aux(clip_h), self.active_mask),
            "seg_det": self.seg_det_aux(seg_h),
            "seg_type": apply_class_mask(self.seg_type_aux(seg_h), self.active_mask),
            "proj": self.proj(fused_type),
            "recon": recon,
            "gate": gate,
        }


def model_loss(out, clip_x, det_y, type_y, det_weights, type_weights, type_counts, args, variant: str):
    known = type_y.ge(0)
    type_probs_for_det = torch.softmax(out["type"], dim=1)
    type_vehicle = 1.0 - type_probs_for_det[:, 0]
    if is_hierarchy_first_variant(variant):
        det_loss = F.binary_cross_entropy(type_vehicle.clamp(1.0e-6, 1.0 - 1.0e-6), det_y.float())
    else:
        det_loss = focal_ce(out["det"], det_y, det_weights, args.focal_gamma)
    type_loss = (
        type_ce(out["type"][known], type_y[known], type_weights, type_counts, args, variant)
        if known.any()
        else torch.zeros((), device=clip_x.device)
    )
    evidence_loss = (
        type_ce(out["evidence"][known], type_y[known], type_weights, type_counts, args, variant)
        if known.any()
        else torch.zeros((), device=clip_x.device)
    )
    det_vehicle = type_vehicle if is_hierarchy_first_variant(variant) else torch.softmax(out["det"], dim=1)[:, 1]
    evidence_vehicle = 1.0 - torch.softmax(out["evidence"], dim=1)[:, 0]
    loss = (
        det_loss
        + args.type_loss_weight * type_loss
        + args.evidence_supervision_weight * evidence_loss
    )
    if not variant.endswith("_no_consistency"):
        loss = loss + args.consistency_weight * torch.mean((det_vehicle - type_vehicle) ** 2)
        loss = loss + args.evidence_consistency_weight * torch.mean((det_vehicle - evidence_vehicle) ** 2)
    if is_hybrid_variant(variant) and not variant.endswith("_no_aux"):
        loss = loss + args.aux_loss_weight * (
            focal_ce(out["clip_det"], det_y, det_weights, args.focal_gamma)
            + focal_ce(out["seg_det"], det_y, det_weights, args.focal_gamma)
        )
        if known.any():
            loss = loss + args.aux_loss_weight * (
                type_ce(out["clip_type"][known], type_y[known], type_weights, type_counts, args, variant)
                + type_ce(out["seg_type"][known], type_y[known], type_weights, type_counts, args, variant)
            )
        contrast_labels = torch.where(type_y.ge(0), type_y, det_y + len(TYPE_WITH_BG))
        loss = loss + args.supcon_weight * supcon_loss(out["proj"], contrast_labels, args.supcon_temperature)
    if "adapter" in canonical_variant(variant):
        loss = loss + args.recon_weight * F.mse_loss(out["recon"], clip_x)
    return loss


def hierarchy_loss(logits, det_y, type_y, type_weights, type_counts, args, variant: str, use_coarse_loss: bool):
    known = type_y.ge(0)
    pieces = []
    if known.any():
        pieces.append(type_ce(logits[known], type_y[known], type_weights, type_counts, args, variant))
    partial_vehicle = type_y.lt(0) & det_y.eq(1)
    if partial_vehicle.any():
        probs = torch.softmax(logits[partial_vehicle], dim=1)
        vehicle_prob = probs[:, 1:].sum(dim=1).clamp_min(1.0e-8)
        pieces.append((-torch.log(vehicle_prob)).mean())
    if use_coarse_loss:
        vehicle_prob = (1.0 - torch.softmax(logits, dim=1)[:, 0]).clamp(1.0e-6, 1.0 - 1.0e-6)
        pieces.append(args.hierarchy_det_weight * F.binary_cross_entropy(vehicle_prob, det_y.float()))
    if not pieces:
        return torch.zeros((), device=logits.device)
    return sum(pieces)


@torch.no_grad()
def collect(model, clip_x, ast_seq, clap_seq, args, device):
    model.eval()
    det_probs, type_probs, gates = [], [], []
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(clip_x.astype(np.float32)),
            torch.from_numpy(ast_seq.astype(np.float32)),
            torch.from_numpy(clap_seq.astype(np.float32)),
        ),
        batch_size=args.batch_size,
        shuffle=False,
    )
    for clip_b, ast_b, clap_b in loader:
        out = model(clip_b.to(device), ast_b.to(device), clap_b.to(device))
        det_probs.append(torch.softmax(out["det"], dim=1).cpu().numpy())
        type_probs.append(torch.softmax(out["type"], dim=1).cpu().numpy())
        gates.append(out["gate"].cpu().numpy())
    return np.vstack(det_probs), np.vstack(type_probs), np.vstack(gates)


def validation_score(model, data, idx, args, device):
    clip_x, ast_seq, clap_seq, det, type_y, vehicle_type = data
    det_probs, type_probs, _ = collect(model, clip_x[idx], ast_seq[idx], clap_seq[idx], args, device)
    scores = []
    if len(np.unique(det[idx])) >= 2:
        if is_hierarchy_first_variant(model.variant):
            det_pred = (1.0 - type_probs[:, 0] >= 0.5).astype(int)
        else:
            det_pred = det_probs.argmax(axis=1)
        scores.append(balanced_accuracy_score(det[idx], det_pred))
    mask = vehicle_type[idx] >= 0
    if mask.any() and len(np.unique(vehicle_type[idx][mask])) >= 2:
        scores.append(balanced_accuracy_score(vehicle_type[idx][mask], np.argmax(type_probs[mask, 1:], axis=1)))
    return float(np.mean(scores)) if scores else float("-inf")


def fit_model(variant, train_data, args, device, seed):
    clip_x, ast_seq, clap_seq, det, type_y, vehicle_type = train_data
    active_mask = active_type_mask(type_y)
    model = HybridRelationalEvidenceNet(
        clip_x.shape[1],
        ast_seq.shape[2],
        clap_seq.shape[2],
        args.hidden_dim,
        args.bottleneck_dim,
        args.d_model,
        args.heads,
        args.layers,
        args.dropout,
        variant,
        active_mask,
    ).to(device)
    fit_idx, val_idx = split_fit_val(det, type_y, args.validation_fraction, seed)
    det_weights = class_weights(det[fit_idx], 2, device)
    type_weights = class_weights(type_y[fit_idx], len(TYPE_WITH_BG), device, active_mask)
    type_counts = class_counts(type_y[fit_idx], len(TYPE_WITH_BG), device, active_mask)
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(clip_x[fit_idx].astype(np.float32)),
            torch.from_numpy(ast_seq[fit_idx].astype(np.float32)),
            torch.from_numpy(clap_seq[fit_idx].astype(np.float32)),
            torch.from_numpy(det[fit_idx].astype(np.int64)),
            torch.from_numpy(type_y[fit_idx].astype(np.int64)),
        ),
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_state = None
    best_score = float("-inf")
    stale = 0
    for epoch in range(args.epochs):
        model.train()
        for clip_b, ast_b, clap_b, det_b, type_b in loader:
            clip_b = clip_b.to(device)
            out = model(clip_b, ast_b.to(device), clap_b.to(device))
            loss = model_loss(
                out,
                clip_b,
                det_b.long().to(device),
                type_b.long().to(device),
                det_weights,
                type_weights,
                type_counts,
                args,
                variant,
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        if len(val_idx):
            score = validation_score(model, train_data, val_idx, args, device)
            if score > best_score:
                best_score = score
                best_state = copy.deepcopy(model.state_dict())
                stale = 0
            else:
                stale += 1
                if args.early_stopping_patience and stale >= args.early_stopping_patience:
                    break
        elif epoch == args.epochs - 1:
            best_state = copy.deepcopy(model.state_dict())
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def split_indices_for_labels(labels: np.ndarray, val_fraction: float, seed: int):
    idx = np.arange(len(labels))
    if val_fraction <= 0 or len(idx) < 8:
        return idx, np.empty(0, dtype=np.int64)
    _, counts = np.unique(labels, return_counts=True)
    stratify = labels if len(counts) > 1 and int(counts.min()) >= 2 else None
    fit_idx, val_idx = train_test_split(idx, test_size=val_fraction, random_state=seed, stratify=stratify)
    return np.asarray(fit_idx), np.asarray(val_idx)


def fit_feature_mlp(x: np.ndarray, y: np.ndarray, classes: int, args, device, seed):
    fit_idx, val_idx = split_indices_for_labels(y, args.validation_fraction, seed)
    model = FeatureMLP(x.shape[1], classes, args.hidden_dim, args.dropout).to(device)
    weights = class_weights(y[fit_idx], classes, device)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x[fit_idx].astype(np.float32)), torch.from_numpy(y[fit_idx].astype(np.int64))),
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_state = None
    best_score = float("-inf")
    stale = 0
    for epoch in range(args.epochs):
        model.train()
        for x_b, y_b in loader:
            logits = model(x_b.to(device))
            loss = focal_ce(logits, y_b.long().to(device), weights, args.focal_gamma)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if len(val_idx):
            pred = predict_feature_mlp(model, x[val_idx], args, device)
            score = balanced_accuracy_score(y[val_idx], pred) if len(np.unique(y[val_idx])) >= 2 else accuracy_score(y[val_idx], pred)
            if score > best_score:
                best_score = score
                best_state = copy.deepcopy(model.state_dict())
                stale = 0
            else:
                stale += 1
                if args.early_stopping_patience and stale >= args.early_stopping_patience:
                    break
        elif epoch == args.epochs - 1:
            best_state = copy.deepcopy(model.state_dict())
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def predict_feature_mlp(model, x: np.ndarray, args, device) -> np.ndarray:
    model.eval()
    preds = []
    loader = DataLoader(TensorDataset(torch.from_numpy(x.astype(np.float32))), batch_size=args.batch_size, shuffle=False)
    for (x_b,) in loader:
        preds.append(model(x_b.to(device)).argmax(dim=1).cpu().numpy())
    return np.concatenate(preds)


@torch.no_grad()
def collect_hierarchy(model, x: np.ndarray, args, device) -> np.ndarray:
    model.eval()
    probs = []
    loader = DataLoader(TensorDataset(torch.from_numpy(x.astype(np.float32))), batch_size=args.batch_size, shuffle=False)
    for (x_b,) in loader:
        probs.append(torch.softmax(model(x_b.to(device)), dim=1).cpu().numpy())
    return np.vstack(probs)


def hierarchy_validation_score(model, data, idx, args, device):
    clip_x, _ast_seq, _clap_seq, det, _type_y, vehicle_type = data
    probs = collect_hierarchy(model, clip_x[idx], args, device)
    det_pred = (1.0 - probs[:, 0] >= 0.5).astype(int)
    scores = []
    if len(np.unique(det[idx])) >= 2:
        scores.append(balanced_accuracy_score(det[idx], det_pred))
    mask = vehicle_type[idx] >= 0
    if mask.any() and len(np.unique(vehicle_type[idx][mask])) >= 2:
        scores.append(balanced_accuracy_score(vehicle_type[idx][mask], np.argmax(probs[mask, 1:], axis=1)))
    return float(np.mean(scores)) if scores else float("-inf")


def fit_hierarchy_model(variant, train_data, args, device, seed):
    clip_x, _ast_seq, _clap_seq, det, type_y, _vehicle_type = train_data
    active_mask = active_type_mask(type_y)
    model = OneHeadHierarchyNet(clip_x.shape[1], args.hidden_dim, args.dropout, active_mask).to(device)
    fit_idx, val_idx = split_fit_val(det, type_y, args.validation_fraction, seed)
    type_weights = class_weights(type_y[fit_idx], len(TYPE_WITH_BG), device, active_mask)
    type_counts = class_counts(type_y[fit_idx], len(TYPE_WITH_BG), device, active_mask)
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(clip_x[fit_idx].astype(np.float32)),
            torch.from_numpy(det[fit_idx].astype(np.int64)),
            torch.from_numpy(type_y[fit_idx].astype(np.int64)),
        ),
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_state = None
    best_score = float("-inf")
    stale = 0
    use_coarse = canonical_variant(variant) == "one_head_marginal_aux"
    for epoch in range(args.epochs):
        model.train()
        for clip_b, det_b, type_b in loader:
            clip_b = clip_b.to(device)
            logits = model(clip_b)
            loss = hierarchy_loss(logits, det_b.long().to(device), type_b.long().to(device), type_weights, type_counts, args, variant, use_coarse)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if len(val_idx):
            score = hierarchy_validation_score(model, train_data, val_idx, args, device)
            if score > best_score:
                best_score = score
                best_state = copy.deepcopy(model.state_dict())
                stale = 0
            else:
                stale += 1
                if args.early_stopping_patience and stale >= args.early_stopping_patience:
                    break
        elif epoch == args.epochs - 1:
            best_state = copy.deepcopy(model.state_dict())
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def result_rows_single_task(dataset, variant, seed, det_model, type_model, train_data, test_data, args, device):
    clip_test, _ast_test, _clap_test, det_test, _type_test, vehicle_type_test = test_data
    train_det = train_data[3]
    train_vehicle_type = train_data[5]
    params = parameter_count(det_model) + parameter_count(type_model)
    det_pred = predict_feature_mlp(det_model, clip_test, args, device)
    if len(np.unique(det_test)) >= 2:
        yield {
            "dataset": dataset,
            "task": "detection",
            "model": variant,
            "seed": seed,
            "train_rows": len(train_det),
            "test_rows": len(det_test),
            "parameters": params,
            **metrics(det_test, det_pred),
        }
    type_mask = vehicle_type_test >= 0
    if type_mask.any() and len(np.unique(vehicle_type_test[type_mask])) >= 2:
        type_pred = predict_feature_mlp(type_model, clip_test[type_mask], args, device)
        yield {
            "dataset": dataset,
            "task": "vehicle_type",
            "model": variant,
            "seed": seed,
            "train_rows": int((train_vehicle_type >= 0).sum()),
            "test_rows": int(type_mask.sum()),
            "parameters": params,
            **metrics(vehicle_type_test[type_mask], type_pred),
        }


def result_rows_hierarchy(dataset, variant, seed, model, train_data, test_data, args, device):
    clip_test, _ast_test, _clap_test, det_test, _type_test, vehicle_type_test = test_data
    probs = collect_hierarchy(model, clip_test, args, device)
    params = parameter_count(model)
    det_pred = (1.0 - probs[:, 0] >= 0.5).astype(int)
    if len(np.unique(det_test)) >= 2:
        yield {
            "dataset": dataset,
            "task": "detection",
            "model": variant,
            "seed": seed,
            "train_rows": len(train_data[3]),
            "test_rows": len(det_test),
            "parameters": params,
            **metrics(det_test, det_pred),
        }
    type_mask = vehicle_type_test >= 0
    if type_mask.any() and len(np.unique(vehicle_type_test[type_mask])) >= 2:
        type_pred = np.argmax(probs[type_mask, 1:], axis=1)
        yield {
            "dataset": dataset,
            "task": "vehicle_type",
            "model": variant,
            "seed": seed,
            "train_rows": int((train_data[5] >= 0).sum()),
            "test_rows": int(type_mask.sum()),
            "parameters": params,
            **metrics(vehicle_type_test[type_mask], type_pred),
        }


def sklearn_estimator(variant: str, args, seed: int):
    if variant in {"logistic_regression", "linear_probe"}:
        return LogisticRegression(
            max_iter=args.logistic_max_iter,
            class_weight="balanced",
            random_state=seed,
            solver="lbfgs",
        )
    if variant == "random_forest":
        return RandomForestClassifier(
            n_estimators=args.rf_trees,
            max_depth=args.rf_max_depth,
            min_samples_leaf=args.rf_min_samples_leaf,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        )
    raise ValueError(f"Unknown sklearn variant: {variant}")


def result_rows_sklearn(dataset, variant, seed, train_data, test_data, args):
    clip_train, _ast_train, _clap_train, det_train, _type_train, vehicle_type_train = train_data
    clip_test, _ast_test, _clap_test, det_test, _type_test, vehicle_type_test = test_data
    det_est = sklearn_estimator(variant, args, seed)
    det_est.fit(clip_train, det_train)
    det_pred = det_est.predict(clip_test)
    params = getattr(det_est, "n_features_in_", clip_train.shape[1])
    if len(np.unique(det_test)) >= 2:
        yield {
            "dataset": dataset,
            "task": "detection",
            "model": variant,
            "seed": seed,
            "train_rows": len(det_train),
            "test_rows": len(det_test),
            "parameters": params,
            **metrics(det_test, det_pred),
        }
    train_mask = vehicle_type_train >= 0
    test_mask = vehicle_type_test >= 0
    if train_mask.any() and test_mask.any() and len(np.unique(vehicle_type_test[test_mask])) >= 2:
        type_est = sklearn_estimator(variant, args, seed)
        type_est.fit(clip_train[train_mask], vehicle_type_train[train_mask])
        type_pred = type_est.predict(clip_test[test_mask])
        yield {
            "dataset": dataset,
            "task": "vehicle_type",
            "model": variant,
            "seed": seed,
            "train_rows": int(train_mask.sum()),
            "test_rows": int(test_mask.sum()),
            "parameters": params,
            **metrics(vehicle_type_test[test_mask], type_pred),
        }


def load_or_extract_segment_cache(args, dataset: str, split: str, cap: int | None, expected_paths: np.ndarray, embed_device: torch.device):
    ast_path = segment_cache_path(args, "ast", dataset, split, cap)
    clap_path = segment_cache_path(args, "clap", dataset, split, cap)
    if ast_path.exists() and clap_path.exists() and not args.refresh_embeddings:
        ast = np.load(ast_path, allow_pickle=True)
        clap = np.load(clap_path, allow_pickle=True)
        if list(ast["paths"].astype(str)) == list(expected_paths.astype(str)) and list(clap["paths"].astype(str)) == list(
            expected_paths.astype(str)
        ):
            return ast["features"].astype(np.float32), clap["features"].astype(np.float32)
    ast_features = extract_segment_view(expected_paths, args, "ast", dataset, split, cap, embed_device)
    clap_features = extract_segment_view(expected_paths, args, "clap", dataset, split, cap, embed_device)
    return ast_features.astype(np.float32), clap_features.astype(np.float32)


def standardize_views(clip_train, clip_test, ast_train, ast_test, clap_train, clap_test):
    clip_scaler = StandardScaler()
    clip_train = clip_scaler.fit_transform(clip_train).astype(np.float32)
    clip_test = clip_scaler.transform(clip_test).astype(np.float32)
    ast_shape = ast_train.shape
    clap_shape = clap_train.shape
    ast_scaler = StandardScaler()
    clap_scaler = StandardScaler()
    ast_train = ast_scaler.fit_transform(ast_train.reshape(len(ast_train), -1)).astype(np.float32).reshape(ast_shape)
    ast_test = ast_scaler.transform(ast_test.reshape(len(ast_test), -1)).astype(np.float32).reshape(ast_test.shape)
    clap_train = clap_scaler.fit_transform(clap_train.reshape(len(clap_train), -1)).astype(np.float32).reshape(clap_shape)
    clap_test = clap_scaler.transform(clap_test.reshape(len(clap_test), -1)).astype(np.float32).reshape(clap_test.shape)
    return clip_train, clip_test, ast_train, ast_test, clap_train, clap_test


def prepare_dataset(dataset: str, catalog: pd.DataFrame, args, embed_device: torch.device):
    clip = load_clip_view(args.clip_embed_dir, dataset, args.embedding_scope)
    lookup = catalog_lookup(catalog, dataset)
    det_train, type_train, vehicle_type_train = label_arrays(clip[1], clip[2], lookup)
    det_test, type_test, vehicle_type_test = label_arrays(clip[4], clip[5], lookup)
    train_idx = cap_indices(det_train, type_train, args.train_cap, args.sample_seed)
    test_idx = cap_indices(det_test, type_test, args.test_cap, args.sample_seed + 1)
    train_paths = clip[1][train_idx]
    test_paths = clip[4][test_idx]
    ast_train, clap_train = load_or_extract_segment_cache(args, dataset, "train", args.train_cap, train_paths, embed_device)
    ast_test, clap_test = load_or_extract_segment_cache(args, dataset, "test", args.test_cap, test_paths, embed_device)
    clip_train = clip[0][train_idx].astype(np.float32)
    clip_test = clip[3][test_idx].astype(np.float32)
    clip_train, clip_test, ast_train, ast_test, clap_train, clap_test = standardize_views(
        clip_train, clip_test, ast_train, ast_test, clap_train, clap_test
    )
    return (
        (clip_train, ast_train, clap_train, det_train[train_idx], type_train[train_idx], vehicle_type_train[train_idx]),
        (clip_test, ast_test, clap_test, det_test[test_idx], type_test[test_idx], vehicle_type_test[test_idx]),
    )


def result_rows(dataset, variant, seed, model, train_data, test_data, args, device):
    clip_test, ast_test, clap_test, det_test, _type_test, vehicle_type_test = test_data
    det_probs, type_probs, gates = collect(model, clip_test, ast_test, clap_test, args, device)
    params = parameter_count(model)
    if len(np.unique(det_test)) >= 2:
        if is_hierarchy_first_variant(variant):
            det_pred = (1.0 - type_probs[:, 0] >= 0.5).astype(int)
        else:
            det_pred = det_probs.argmax(axis=1)
        yield {
            "dataset": dataset,
            "task": "detection",
            "model": variant,
            "seed": seed,
            "train_rows": len(train_data[3]),
            "test_rows": len(det_test),
            "parameters": params,
            **metrics(det_test, det_pred),
        }
    type_mask = vehicle_type_test >= 0
    if type_mask.any() and len(np.unique(vehicle_type_test[type_mask])) >= 2:
        yield {
            "dataset": dataset,
            "task": "vehicle_type",
            "model": variant,
            "seed": seed,
            "train_rows": int((train_data[5] >= 0).sum()),
            "test_rows": int(type_mask.sum()),
            "parameters": params,
            **metrics(vehicle_type_test[type_mask], np.argmax(type_probs[type_mask, 1:], axis=1)),
        }
    if is_hybrid_variant(variant):
        gate_mean = gates.mean(axis=0)
        yield {
            "dataset": dataset,
            "task": "gate_detection_segment_weight",
            "model": variant,
            "seed": seed,
            "train_rows": len(train_data[3]),
            "test_rows": len(det_test),
            "parameters": params,
            "accuracy": float(gate_mean[0]),
            "balanced_accuracy": float(gate_mean[0]),
            "macro_f1": float(gate_mean[0]),
        }
        yield {
            "dataset": dataset,
            "task": "gate_type_segment_weight",
            "model": variant,
            "seed": seed,
            "train_rows": len(train_data[3]),
            "test_rows": len(det_test),
            "parameters": params,
            "accuracy": float(gate_mean[1]),
            "balanced_accuracy": float(gate_mean[1]),
            "macro_f1": float(gate_mean[1]),
        }


def run_dataset(dataset: str, seed: int, catalog: pd.DataFrame, args, device: torch.device, embed_device: torch.device):
    train_data, test_data = prepare_dataset(dataset, catalog, args, embed_device)
    for variant in args.variants:
        if variant in {"logistic_regression", "linear_probe", "random_forest"}:
            yield from result_rows_sklearn(dataset, variant, seed, train_data, test_data, args)
        elif variant == "single_task_mlp":
            det_model = fit_feature_mlp(train_data[0], train_data[3], 2, args, device, seed)
            train_type_mask = train_data[5] >= 0
            type_model = fit_feature_mlp(
                train_data[0][train_type_mask],
                train_data[5][train_type_mask],
                len(VEHICLE_TYPES),
                args,
                device,
                seed,
            )
            yield from result_rows_single_task(dataset, variant, seed, det_model, type_model, train_data, test_data, args, device)
        elif canonical_variant(variant) in {"one_head_marginal", "one_head_marginal_aux"}:
            model = fit_hierarchy_model(variant, train_data, args, device, seed)
            yield from result_rows_hierarchy(dataset, variant, seed, model, train_data, test_data, args, device)
        else:
            model = fit_model(variant, train_data, args, device, seed)
            yield from result_rows(dataset, variant, seed, model, train_data, test_data, args, device)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=Path("data/metadata/unified_traffic_catalog_v2.csv"))
    parser.add_argument("--clip-embed-dir", type=Path, default=Path("data/metadata/foundation_embeddings"))
    parser.add_argument("--segment-embed-dir", type=Path, default=Path("data/metadata/foundation_segment_embeddings"))
    parser.add_argument("--embedding-scope", default="full")
    parser.add_argument("--datasets", nargs="+", default=["melaudis", "idmt", "mvd", "mvda"])
    parser.add_argument(
        "--variants",
        nargs="+",
        default=[
            "logistic_regression",
            "random_forest",
            "single_task_mlp",
            "one_head_marginal",
            "one_head_marginal_aux",
            "clip_mtl",
            "clip_adapter_mtl",
            "segment_transformer",
            "segment_transformer_attnpool",
            "hybrid_gated_adapter",
            "hybrid_gated_adapter_attnpool",
            "hybrid_gated_adapter_class_gate",
            "proposed_class_gated_multires_mtl",
        ],
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--sample-seed", type=int, default=17)
    parser.add_argument("--train-cap", type=int, default=1500)
    parser.add_argument("--test-cap", type=int, default=800)
    parser.add_argument("--segments", type=int, default=4)
    parser.add_argument("--duration", type=float, default=2.0)
    parser.add_argument("--sample-rate", type=int, default=None)
    parser.add_argument("--embedding-batch-size", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--bottleneck-dim", type=int, default=64)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--early-stopping-patience", type=int, default=8)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--type-loss-weight", type=float, default=1.0)
    parser.add_argument("--evidence-supervision-weight", type=float, default=0.25)
    parser.add_argument("--consistency-weight", type=float, default=0.20)
    parser.add_argument("--evidence-consistency-weight", type=float, default=0.10)
    parser.add_argument("--aux-loss-weight", type=float, default=0.20)
    parser.add_argument("--supcon-weight", type=float, default=0.02)
    parser.add_argument("--supcon-temperature", type=float, default=0.15)
    parser.add_argument("--recon-weight", type=float, default=0.01)
    parser.add_argument("--hierarchy-det-weight", type=float, default=0.5)
    parser.add_argument("--logistic-max-iter", type=int, default=2000)
    parser.add_argument("--rf-trees", type=int, default=300)
    parser.add_argument("--rf-max-depth", type=int, default=None)
    parser.add_argument("--rf-min-samples-leaf", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--embedding-device", default="cpu")
    parser.add_argument("--ast-model-id", default=None)
    parser.add_argument("--clap-model-id", default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--refresh-embeddings", action="store_true")
    args = parser.parse_args()

    catalog = pd.read_csv(args.catalog, low_memory=False)
    device = resolve_device(args.device)
    embed_device = resolve_device(args.embedding_device)
    print(f"Using device: {device}; embedding device: {embed_device}")
    for seed in args.seeds:
        seed_all(seed)
        for dataset in args.datasets:
            for row in run_dataset(dataset, seed, catalog, args, device, embed_device):
                if row["task"].startswith("gate_"):
                    continue
                print(
                    f"{row['dataset']:10s} {row['task']:30s} {row['model']:45s} "
                    f"seed={row['seed']} accuracy={row['accuracy']:.4f} "
                    f"balanced_accuracy={row['balanced_accuracy']:.4f} "
                    f"macro_f1={row['macro_f1']:.4f}",
                    flush=True,
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
