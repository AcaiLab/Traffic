import argparse
import copy
import csv
import random
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from transformers import AutoModel, AutoProcessor

from run_large_scale_framework_benchmark import TYPE_WITH_BG, VEHICLE_TYPES, scaled
from run_large_scale_foundation_framework import label_arrays, load_view, catalog_lookup


MODEL_ALIASES = {
    "ast": "MIT/ast-finetuned-audioset-10-10-0.4593",
    "clap": "laion/clap-htsat-unfused",
}


def resolve_device(device: str) -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def infer_sample_rate(processor, fallback: int) -> int:
    feature_extractor = getattr(processor, "feature_extractor", processor)
    return int(getattr(feature_extractor, "sampling_rate", fallback))


def batch_embeddings(audios, processor, model, model_kind: str, sample_rate: int, device: torch.device):
    if model_kind == "clap":
        inputs = processor(audio=audios, sampling_rate=sample_rate, return_tensors="pt", padding=True)
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.inference_mode():
            features = model.get_audio_features(**inputs)
    else:
        inputs = processor(audios, sampling_rate=sample_rate, return_tensors="pt", padding=True)
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.inference_mode():
            output = model(**inputs)
            features = output.pooler_output if getattr(output, "pooler_output", None) is not None else output.last_hidden_state.mean(dim=1)
    features = features.detach().cpu().numpy().astype(np.float32)
    return features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1.0e-12)


def apply_class_mask(logits: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return logits
    return logits.masked_fill(~mask.unsqueeze(0), torch.finfo(logits.dtype).min)


RESULT_FIELDS = [
    "dataset",
    "feature_view",
    "task",
    "model",
    "seed",
    "train_rows",
    "test_rows",
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
]


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def append(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow({field: row.get(field, "") for field in RESULT_FIELDS})


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def result_row(dataset: str, task: str, seed: int, train_rows: int, y_true: np.ndarray, y_pred: np.ndarray):
    return {
        "dataset": dataset,
        "feature_view": "segment_ast_clap",
        "task": task,
        "model": "segment_foundation_cross_attention",
        "seed": seed,
        "train_rows": int(train_rows),
        "test_rows": int(len(y_true)),
        **metrics(y_true, y_pred),
    }


def active_class_mask(type_train: np.ndarray) -> np.ndarray:
    mask = np.zeros(len(TYPE_WITH_BG), dtype=bool)
    observed = np.unique(type_train[type_train >= 0])
    if len(observed) == 0:
        mask[:] = True
    else:
        mask[observed] = True
    return mask


def class_weights(labels: np.ndarray, classes: int, device: torch.device) -> torch.Tensor:
    obs = labels[labels >= 0]
    counts = np.bincount(obs, minlength=classes).astype(np.float32)
    weights = counts.sum() / np.maximum(classes * counts, 1.0)
    return torch.from_numpy(weights).float().to(device)


def weighted_loss(logits: torch.Tensor, target: torch.Tensor, weights: torch.Tensor, gamma: float, mode: str) -> torch.Tensor:
    log_probs = F.log_softmax(logits, dim=1)
    row = torch.arange(target.shape[0], device=target.device)
    nll = -log_probs[row, target]
    loss = nll * weights[target]
    if mode == "cb_focal":
        pt = log_probs.exp()[row, target].clamp_min(1.0e-8)
        loss = loss * (1.0 - pt).pow(gamma)
    elif mode != "weighted_ce":
        raise ValueError(mode)
    return loss.mean()


def train_val_indices(det: np.ndarray, type_y: np.ndarray, val_fraction: float, seed: int):
    idx = np.arange(len(det))
    if val_fraction <= 0 or len(idx) < 8:
        return idx, np.empty(0, dtype=np.int64)
    strata = np.array([f"{d}_{t}" for d, t in zip(det, type_y)])
    _, counts = np.unique(strata, return_counts=True)
    stratify = strata if len(counts) > 1 and int(counts.min()) >= 2 else None
    return train_test_split(idx, test_size=val_fraction, random_state=seed, stratify=stratify)


def cap_indices(det: np.ndarray, type_y: np.ndarray, cap: int | None, seed: int) -> np.ndarray:
    idx = np.arange(len(det))
    if not cap or cap >= len(idx):
        return idx
    strata = np.array([f"{d}_{t}" for d, t in zip(det, type_y)])
    _, counts = np.unique(strata, return_counts=True)
    stratify = strata if len(counts) > 1 and int(counts.min()) >= 2 else None
    _, sample = train_test_split(idx, test_size=cap, random_state=seed, stratify=stratify)
    return np.asarray(sample)


def load_clip(path: str, sample_rate: int, duration: float) -> np.ndarray:
    y, _ = librosa.load(path, sr=sample_rate, mono=True, duration=duration)
    target = int(sample_rate * duration)
    if len(y) < target:
        y = np.pad(y, (0, target - len(y)))
    else:
        y = y[:target]
    return y.astype(np.float32)


def segment_audio(y: np.ndarray, segments: int) -> list[np.ndarray]:
    return [part.astype(np.float32) for part in np.array_split(y, segments)]


def segment_cache_path(args, model_kind: str, dataset: str, split: str, cap: int | None) -> Path:
    cap_name = "full" if not cap else f"cap{cap}"
    return args.segment_embed_dir / f"{model_kind}_{dataset}_{split}_seg{args.segments}_{cap_name}_seed{args.sample_seed}.npz"


def extract_segment_view(paths: np.ndarray, args, model_kind: str, dataset: str, split: str, cap: int | None, device: torch.device):
    cache = segment_cache_path(args, model_kind, dataset, split, cap)
    if cache.exists() and not args.refresh_embeddings:
        cached = np.load(cache, allow_pickle=True)
        if list(cached["paths"].astype(str)) == list(paths.astype(str)):
            return cached["features"].astype(np.float32)

    model_id = args.ast_model_id if model_kind == "ast" else args.clap_model_id
    model_id = model_id or MODEL_ALIASES[model_kind]
    processor = AutoProcessor.from_pretrained(model_id, local_files_only=args.local_files_only)
    model = AutoModel.from_pretrained(model_id, local_files_only=args.local_files_only).to(device)
    model.eval()
    sample_rate = args.sample_rate or infer_sample_rate(processor, fallback=16000)
    rows = []
    for start in tqdm(range(0, len(paths), args.embedding_batch_size), desc=f"{model_kind} {dataset} {split} segments"):
        batch_paths = paths[start : start + args.embedding_batch_size]
        flat_audio = []
        for path in batch_paths:
            flat_audio.extend(segment_audio(load_clip(str(path), sample_rate, args.duration), args.segments))
        flat_features = batch_embeddings(flat_audio, processor, model, model_kind, sample_rate, device)
        rows.append(flat_features.reshape(len(batch_paths), args.segments, -1))
    features = np.concatenate(rows, axis=0).astype(np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache,
        features=features,
        paths=np.array(paths, dtype=object),
        model=model_kind,
        model_id=model_id,
        segments=args.segments,
        duration=args.duration,
        sample_rate=sample_rate,
    )
    return features


class SegmentFoundationCrossAttention(nn.Module):
    def __init__(self, ast_dim: int, clap_dim: int, d_model: int, heads: int, layers: int, dropout: float):
        super().__init__()
        self.ast_proj = nn.Sequential(nn.LayerNorm(ast_dim), nn.Linear(ast_dim, d_model))
        self.clap_proj = nn.Sequential(nn.LayerNorm(clap_dim), nn.Linear(clap_dim, d_model))
        self.query = nn.Parameter(torch.randn(1, 1 + len(TYPE_WITH_BG), d_model) * 0.02)
        self.cross = nn.MultiheadAttention(d_model, heads, dropout=dropout, batch_first=True)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.norm = nn.LayerNorm(d_model)
        self.det_head = nn.Linear(d_model, 2)
        self.evidence_scalar = nn.Linear(d_model, 1)
        self.type_refine = nn.Linear(d_model, 1)

    def forward(self, ast_seq: torch.Tensor, clap_seq: torch.Tensor):
        source = torch.cat([self.ast_proj(ast_seq), self.clap_proj(clap_seq)], dim=1)
        queries = self.query.expand(ast_seq.shape[0], -1, -1)
        attended, _ = self.cross(queries, source, source)
        tokens = self.encoder(self.norm(attended + queries))
        det_token = tokens[:, 0]
        class_tokens = tokens[:, 1 : 1 + len(TYPE_WITH_BG)]
        det_logits = self.det_head(det_token)
        evidence = self.evidence_scalar(class_tokens).squeeze(-1)
        type_logits = evidence + self.type_refine(class_tokens).squeeze(-1)
        return det_logits, type_logits, evidence


def train_loss(det_logits, type_logits, evidence, det_y, type_y, det_weights, type_weights, class_mask, args):
    type_logits = apply_class_mask(type_logits, class_mask)
    evidence = apply_class_mask(evidence, class_mask)
    det_loss = weighted_loss(det_logits, det_y, det_weights, args.focal_gamma, args.loss_mode)
    type_mask = type_y >= 0
    if type_mask.any():
        type_loss = weighted_loss(type_logits[type_mask], type_y[type_mask], type_weights, args.focal_gamma, args.loss_mode)
        evidence_loss = weighted_loss(evidence[type_mask], type_y[type_mask], type_weights, args.focal_gamma, args.loss_mode)
    else:
        type_loss = torch.zeros((), device=det_logits.device)
        evidence_loss = torch.zeros((), device=det_logits.device)
    det_vehicle = torch.softmax(det_logits, dim=1)[:, 1]
    type_vehicle = 1.0 - torch.softmax(type_logits, dim=1)[:, 0]
    evidence_vehicle = 1.0 - torch.softmax(evidence, dim=1)[:, 0]
    return (
        det_loss
        + args.type_loss_weight * type_loss
        + args.consistency_weight * torch.mean((det_vehicle - type_vehicle) ** 2)
        + args.evidence_weight * torch.mean((det_vehicle - evidence_vehicle) ** 2)
        + args.evidence_supervision_weight * evidence_loss
    )


@torch.no_grad()
def collect(model, ast: np.ndarray, clap: np.ndarray, class_mask_np: np.ndarray, args, device: torch.device):
    model.eval()
    mask_t = torch.from_numpy(class_mask_np).to(device)
    det_probs = []
    type_probs = []
    ast_t = torch.from_numpy(ast.astype(np.float32))
    clap_t = torch.from_numpy(clap.astype(np.float32))
    for ast_b, clap_b in DataLoader(TensorDataset(ast_t, clap_t), batch_size=args.batch_size, shuffle=False):
        det_logits, type_logits, _ = model(ast_b.to(device), clap_b.to(device))
        type_logits = apply_class_mask(type_logits, mask_t)
        det_probs.append(torch.softmax(det_logits, dim=1).cpu().numpy())
        type_probs.append(torch.softmax(type_logits, dim=1).cpu().numpy())
    return np.vstack(det_probs), np.vstack(type_probs)


def val_score(model, ast, clap, det, type_y, class_mask_np, args, device):
    det_probs, type_probs = collect(model, ast, clap, class_mask_np, args, device)
    scores = []
    if len(np.unique(det)) >= 2:
        scores.append(balanced_accuracy_score(det, det_probs.argmax(axis=1)))
    mask = type_y >= 0
    if mask.any() and len(np.unique(type_y[mask])) >= 2:
        scores.append(balanced_accuracy_score(type_y[mask], type_probs[mask].argmax(axis=1)))
    return float(np.mean(scores)) if scores else float("-inf")


def fit_model(ast_train, clap_train, det_train, type_train, args, device, seed):
    model = SegmentFoundationCrossAttention(
        ast_train.shape[-1], clap_train.shape[-1], args.d_model, args.heads, args.layers, args.dropout
    ).to(device)
    train_idx, val_idx = train_val_indices(det_train, type_train, args.validation_fraction, seed)
    ast_fit, clap_fit = ast_train[train_idx], clap_train[train_idx]
    det_fit, type_fit = det_train[train_idx], type_train[train_idx]
    class_mask_np = active_class_mask(type_fit)
    class_mask_t = torch.from_numpy(class_mask_np).to(device)
    det_weights = class_weights(det_fit, 2, device)
    type_weights = class_weights(type_fit, len(TYPE_WITH_BG), device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(ast_fit.astype(np.float32)),
            torch.from_numpy(clap_fit.astype(np.float32)),
            torch.from_numpy(det_fit.astype(np.int64)),
            torch.from_numpy(type_fit.astype(np.int64)),
        ),
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    best_state = None
    best_score = float("-inf")
    stale = 0
    for epoch in range(args.epochs):
        model.train()
        for ast_b, clap_b, det_b, type_b in loader:
            opt.zero_grad()
            det_logits, type_logits, evidence = model(ast_b.to(device), clap_b.to(device))
            loss = train_loss(
                det_logits,
                type_logits,
                evidence,
                det_b.long().to(device),
                type_b.long().to(device),
                det_weights,
                type_weights,
                class_mask_t,
                args,
            )
            loss.backward()
            opt.step()
        if len(val_idx):
            score = val_score(model, ast_train[val_idx], clap_train[val_idx], det_train[val_idx], type_train[val_idx], class_mask_np, args, device)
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
    return model, class_mask_np


def prepare_dataset(dataset: str, catalog: pd.DataFrame, args, embed_device: torch.device):
    ast = load_view(args.clip_embed_dir, "ast", dataset, args.embedding_scope)
    clap = load_view(args.clip_embed_dir, "clap", dataset, args.embedding_scope)
    if list(ast[1]) != list(clap[1]) or list(ast[4]) != list(clap[4]):
        raise ValueError(f"AST/CLAP paths do not align for {dataset}")
    lookup = catalog_lookup(catalog, dataset)
    det_train, type_train, vehicle_type_train = label_arrays(ast[1], ast[2], lookup)
    det_test, type_test, vehicle_type_test = label_arrays(ast[4], ast[5], lookup)
    train_idx = cap_indices(det_train, type_train, args.train_cap, args.sample_seed)
    test_idx = cap_indices(det_test, type_test, args.test_cap, args.sample_seed + 1)
    train_paths = ast[1][train_idx]
    test_paths = ast[4][test_idx]
    ast_train = extract_segment_view(train_paths, args, "ast", dataset, "train", args.train_cap, embed_device)
    clap_train = extract_segment_view(train_paths, args, "clap", dataset, "train", args.train_cap, embed_device)
    ast_test = extract_segment_view(test_paths, args, "ast", dataset, "test", args.test_cap, embed_device)
    clap_test = extract_segment_view(test_paths, args, "clap", dataset, "test", args.test_cap, embed_device)
    return (
        ast_train,
        clap_train,
        det_train[train_idx],
        type_train[train_idx],
        ast_test,
        clap_test,
        det_test[test_idx],
        type_test[test_idx],
        vehicle_type_test[test_idx],
    )


def run_dataset(dataset: str, seed: int, catalog: pd.DataFrame, args, train_device: torch.device, embed_device: torch.device):
    data = prepare_dataset(dataset, catalog, args, embed_device)
    ast_train, clap_train, det_train, type_train, ast_test, clap_test, det_test, type_test, vehicle_type_test = data
    ast_train, ast_test = scaled(ast_train.reshape(len(ast_train), -1), ast_test.reshape(len(ast_test), -1))
    clap_train, clap_test = scaled(clap_train.reshape(len(clap_train), -1), clap_test.reshape(len(clap_test), -1))
    ast_train = ast_train.reshape(len(det_train), args.segments, -1)
    ast_test = ast_test.reshape(len(det_test), args.segments, -1)
    clap_train = clap_train.reshape(len(det_train), args.segments, -1)
    clap_test = clap_test.reshape(len(det_test), args.segments, -1)
    model, class_mask_np = fit_model(ast_train, clap_train, det_train, type_train, args, train_device, seed)
    det_probs, type_probs = collect(model, ast_test, clap_test, class_mask_np, args, train_device)
    if "detection" in args.tasks and len(np.unique(det_test)) >= 2:
        yield result_row(dataset, "detection", seed, len(det_train), det_test, det_probs.argmax(axis=1))
    type_mask = vehicle_type_test >= 0
    if "vehicle_type" in args.tasks and type_mask.any() and len(np.unique(vehicle_type_test[type_mask])) >= 2:
        pred = np.argmax(type_probs[type_mask, 1:], axis=1)
        yield result_row(dataset, "vehicle_type", seed, len(det_train), vehicle_type_test[type_mask], pred)
