import argparse
import csv
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from run_large_scale_framework_benchmark import TYPE_WITH_BG, VEHICLE_TYPES
from run_large_scale_foundation_framework import label_arrays, catalog_lookup


FIELDS = [
    "dataset",
    "task",
    "model",
    "seed",
    "train_rows",
    "test_rows",
    "parameters",
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
]


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(device: str) -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def append(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow({field: row.get(field, "") for field in FIELDS})


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def result_row(dataset, task, model, seed, train_rows, test_rows, params, y_true, y_pred):
    return {
        "dataset": dataset,
        "task": task,
        "model": model,
        "seed": int(seed),
        "train_rows": int(train_rows),
        "test_rows": int(test_rows),
        "parameters": int(params),
        **metrics(y_true, y_pred),
    }


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_npz(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(path)
    data = np.load(path, allow_pickle=True)
    return {key: data[key] for key in data.files}


def feature_file(embed_dir: Path, view: str, dataset: str, split: str) -> Path:
    if dataset in {"melaudis", "idmt"}:
        name = {"melaudis": "MELAUDIS", "idmt": "IDMT"}[dataset]
        return embed_dir / f"{view}_{name}_detection_{split}_full.npz"
    return embed_dir / f"{view}_{dataset}_relational_{split}_full.npz"


def load_ast_clap(embed_dir: Path, dataset: str):
    ast_train = load_npz(feature_file(embed_dir, "ast", dataset, "train"))
    ast_test = load_npz(feature_file(embed_dir, "ast", dataset, "test"))
    clap_train = load_npz(feature_file(embed_dir, "clap", dataset, "train"))
    clap_test = load_npz(feature_file(embed_dir, "clap", dataset, "test"))
    if list(ast_train["paths"]) != list(clap_train["paths"]) or list(ast_test["paths"]) != list(clap_test["paths"]):
        raise ValueError(f"AST/CLAP path mismatch for {dataset}")
    x_train = np.hstack([ast_train["features"], clap_train["features"]]).astype(np.float32)
    x_test = np.hstack([ast_test["features"], clap_test["features"]]).astype(np.float32)
    return (
        x_train,
        np.asarray(ast_train["paths"], dtype=str),
        ast_train["labels"].astype(str),
        x_test,
        np.asarray(ast_test["paths"], dtype=str),
        ast_test["labels"].astype(str),
    )


def tensor_loader(x: np.ndarray, *ys: np.ndarray, batch_size: int, shuffle: bool, seed: int):
    tensors = [torch.from_numpy(x.astype(np.float32))]
    tensors.extend(torch.from_numpy(y) for y in ys)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle, generator=generator)


def active_type_mask(type_train: np.ndarray) -> np.ndarray:
    mask = np.zeros(len(TYPE_WITH_BG), dtype=bool)
    mask[0] = True
    observed = np.unique(type_train[type_train >= 0])
    mask[observed] = True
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
    if active_mask is None:
        active = np.arange(classes)
    else:
        active = np.where(active_mask)[0]
    total = counts[active].sum()
    weights[active] = total / np.maximum(len(active) * counts[active], 1.0)
    return torch.from_numpy(weights).float().to(device)


class SingleTaskMLP(nn.Module):
    def __init__(self, in_dim: int, classes: int, hidden: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, classes),
        )

    def forward(self, x):
        return self.net(x)


class RelationalNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int, dropout: float, variant: str, active_mask: np.ndarray):
        super().__init__()
        self.variant = variant
        self.register_buffer("active_mask", torch.from_numpy(active_mask.astype(bool)))
        self.shared = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.use_evidence = variant in {
            "evidence_no_consistency",
            "aux_evidence_no_concat",
            "full_relational_fixed",
            "evidence_concat_supervised",
        }
        self.use_concat = variant in {
            "evidence_no_consistency",
            "full_relational_fixed",
            "evidence_concat_supervised",
        }
        self.evidence = nn.Linear(hidden, len(TYPE_WITH_BG)) if self.use_evidence else None
        head_dim = hidden + len(TYPE_WITH_BG) if self.use_concat else hidden
        self.det_head = nn.Linear(head_dim, 2)
        self.type_head = nn.Linear(head_dim, len(TYPE_WITH_BG))

    def mask_logits(self, logits: torch.Tensor) -> torch.Tensor:
        return apply_class_mask(logits, self.active_mask)

    def forward(self, x: torch.Tensor):
        h = self.shared(x)
        evidence = self.evidence(h) if self.evidence is not None else None
        if evidence is not None:
            evidence = self.mask_logits(evidence)
        z = torch.cat([h, evidence], dim=1) if self.use_concat and evidence is not None else h
        return self.det_head(z), self.mask_logits(self.type_head(z)), evidence


class ExactMarginalNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int, dropout: float, active_mask: np.ndarray):
        super().__init__()
        self.register_buffer("active_mask", torch.from_numpy(active_mask.astype(bool)))
        self.net = SingleTaskMLP(in_dim, len(TYPE_WITH_BG), hidden, dropout)

    def forward(self, x):
        return apply_class_mask(self.net(x), self.active_mask)


def fit_single_mlp(x_train, y_train, classes, args, device, seed):
    model = SingleTaskMLP(x_train.shape[1], classes, args.hidden_dim, args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    weights = class_weights(y_train, classes, device) if args.class_balance_loss else None
    loader = tensor_loader(x_train, y_train.astype(np.int64), batch_size=args.batch_size, shuffle=True, seed=seed)
    for _ in range(args.epochs):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.long().to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb, weight=weights)
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def predict_single_mlp(model, x, args, device):
    model.eval()
    preds = []
    for (xb,) in tensor_loader(x, batch_size=args.batch_size, shuffle=False, seed=0):
        preds.append(torch.argmax(model(xb.to(device)), dim=1).cpu().numpy())
    return np.concatenate(preds)


def variant_cfg(variant: str) -> dict[str, bool]:
    return {
        "shared_mtl": dict(consistency=False, evidence_consistency=False, evidence_supervision=False),
        "consistency_mtl": dict(consistency=True, evidence_consistency=False, evidence_supervision=False),
        "evidence_no_consistency": dict(consistency=False, evidence_consistency=False, evidence_supervision=False),
        "aux_evidence_no_concat": dict(consistency=False, evidence_consistency=False, evidence_supervision=True),
        "evidence_concat_supervised": dict(consistency=False, evidence_consistency=False, evidence_supervision=True),
        "full_relational_fixed": dict(consistency=True, evidence_consistency=True, evidence_supervision=True),
    }[variant]


def positive_marginal_loss(type_logits: torch.Tensor, det_y: torch.Tensor, type_y: torch.Tensor, active_mask: torch.Tensor):
    coarse = det_y.eq(1) & type_y.lt(0)
    if not coarse.any():
        return torch.zeros((), device=type_logits.device)
    vehicle_cols = torch.where(active_mask[1:])[0] + 1
    log_probs = F.log_softmax(type_logits[coarse], dim=1)
    return -torch.logsumexp(log_probs[:, vehicle_cols], dim=1).mean()


def fit_relational(x_train, det_train, type_train, active_mask, variant, args, device, seed):
    cfg = variant_cfg(variant)
    model = RelationalNet(x_train.shape[1], args.hidden_dim, args.dropout, variant, active_mask).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    det_weights = class_weights(det_train, 2, device) if args.class_balance_loss else None
    type_weights = class_weights(type_train, len(TYPE_WITH_BG), device, active_mask) if args.class_balance_loss else None
    loader = tensor_loader(x_train, det_train, type_train, batch_size=args.batch_size, shuffle=True, seed=seed)
    for _ in range(args.epochs):
        model.train()
        for xb, det_y, type_y in loader:
            xb = xb.to(device)
            det_y = det_y.long().to(device)
            type_y = type_y.long().to(device)
            opt.zero_grad()
            det_logits, type_logits, evidence = model(xb)
            det_loss = F.cross_entropy(det_logits, det_y, weight=det_weights)
            known = type_y.ge(0)
            type_loss = F.cross_entropy(type_logits[known], type_y[known], weight=type_weights) if known.any() else torch.zeros((), device=device)
            partial = positive_marginal_loss(type_logits, det_y, type_y, model.active_mask)
            det_vehicle = torch.softmax(det_logits, dim=1)[:, 1]
            type_vehicle = 1.0 - torch.softmax(type_logits, dim=1)[:, 0]
            consistency = torch.mean((det_vehicle - type_vehicle) ** 2) if cfg["consistency"] else torch.zeros((), device=device)
            evidence_consistency = torch.zeros((), device=device)
            evidence_loss = torch.zeros((), device=device)
            if evidence is not None:
                evidence_vehicle = 1.0 - torch.softmax(evidence, dim=1)[:, 0]
                if cfg["evidence_consistency"]:
                    evidence_consistency = torch.mean((det_vehicle - evidence_vehicle) ** 2)
                if cfg["evidence_supervision"] and known.any():
                    evidence_loss = F.cross_entropy(evidence[known], type_y[known], weight=type_weights)
                    evidence_loss = evidence_loss + positive_marginal_loss(evidence, det_y, type_y, model.active_mask)
            loss = (
                det_loss
                + args.type_loss_weight * type_loss
                + args.partial_loss_weight * partial
                + args.consistency_weight * consistency
                + args.evidence_weight * evidence_consistency
                + args.evidence_supervision_weight * evidence_loss
            )
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def collect_relational(model, x, args, device):
    model.eval()
    det_probs, type_probs = [], []
    for (xb,) in tensor_loader(x, batch_size=args.batch_size, shuffle=False, seed=0):
        det_logits, type_logits, _ = model(xb.to(device))
        det_probs.append(torch.softmax(det_logits, dim=1).cpu().numpy())
        type_probs.append(torch.softmax(type_logits, dim=1).cpu().numpy())
    return np.vstack(det_probs), np.vstack(type_probs)


def fit_exact_marginal(x_train, det_train, type_train, active_mask, args, device, seed):
    model = ExactMarginalNet(x_train.shape[1], args.hidden_dim, args.dropout, active_mask).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    type_weights = class_weights(type_train, len(TYPE_WITH_BG), device, active_mask) if args.class_balance_loss else None
    loader = tensor_loader(x_train, det_train, type_train, batch_size=args.batch_size, shuffle=True, seed=seed)
    for _ in range(args.epochs):
        model.train()
        for xb, det_y, type_y in loader:
            xb = xb.to(device)
            det_y = det_y.long().to(device)
            type_y = type_y.long().to(device)
            opt.zero_grad()
            logits = model(xb)
            known = type_y.ge(0)
            loss = F.cross_entropy(logits[known], type_y[known], weight=type_weights) if known.any() else torch.zeros((), device=device)
            vehicle_prob = (1.0 - torch.softmax(logits, dim=1)[:, 0]).clamp(1.0e-6, 1.0 - 1.0e-6)
            loss = loss + args.partial_loss_weight * positive_marginal_loss(logits, det_y, type_y, model.active_mask)
            loss = loss + args.coarse_loss_weight * F.binary_cross_entropy(vehicle_prob, det_y.float())
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def collect_exact(model, x, args, device):
    model.eval()
    type_probs = []
    for (xb,) in tensor_loader(x, batch_size=args.batch_size, shuffle=False, seed=0):
        logits = model(xb.to(device))
        type_probs.append(torch.softmax(logits, dim=1).cpu().numpy())
    type_probs = np.vstack(type_probs)
    det_probs = np.vstack([type_probs[:, 0], 1.0 - type_probs[:, 0]]).T
    return det_probs, type_probs


def sklearn_baselines(x_train, y_train, x_test, seed, rf_trees):
    logreg = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2500, class_weight="balanced", random_state=seed),
    )
    logreg.fit(x_train, y_train)
    yield "logistic_regression", 0, logreg.predict(x_test)
    rf = RandomForestClassifier(
        n_estimators=rf_trees,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=-1,
    )
    rf.fit(x_train, y_train)
    yield f"random_forest_{rf_trees}", 0, rf.predict(x_test)
