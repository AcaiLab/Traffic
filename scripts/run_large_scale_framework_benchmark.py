import argparse
import csv
import hashlib
import random
import zipfile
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
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from train_baseline import load_audio_features


VEHICLE_TYPES = ["car", "truck", "bus", "motorcycle"]
TYPE_WITH_BG = ["background", *VEHICLE_TYPES]
FIELDS = [
    "dataset",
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


def resolve_device(device: str) -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def stable_name(values: list[str], *parts: object) -> str:
    text = "|".join([*map(str, parts), *values])
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:14]


def append(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow({field: row.get(field, "") for field in FIELDS})


def metric_row(dataset: str, task: str, model: str, seed: int, train_rows: int, y_true, y_pred) -> dict[str, object]:
    return {
        "dataset": dataset,
        "task": task,
        "model": model,
        "seed": seed,
        "train_rows": int(train_rows),
        "test_rows": int(len(y_true)),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def feature_matrix(df: pd.DataFrame, cache_path: Path, sample_rate: int, n_mels: int, refresh: bool) -> np.ndarray:
    paths = df["path"].astype(str).tolist()
    if cache_path.exists() and not refresh:
        try:
            cached = np.load(cache_path, allow_pickle=True)
            if list(cached["paths"]) == paths:
                return cached["features"].astype(np.float32)
        except (OSError, ValueError, zipfile.BadZipFile):
            cache_path.unlink(missing_ok=True)

    feats = []
    for path in tqdm(paths, desc=f"Features {cache_path.stem}"):
        feats.append(load_audio_features(path, sample_rate, n_mels))
    matrix = np.vstack(feats).astype(np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, paths=np.array(paths, dtype=object), features=matrix)
    return matrix


def stratified_cap(df: pd.DataFrame, label_col: str, cap: int | None, seed: int) -> pd.DataFrame:
    if not cap or len(df) <= cap:
        return df.reset_index(drop=True)
    groups = list(df.groupby(label_col, sort=False, dropna=False))
    per_group = max(cap // max(len(groups), 1), 1)
    samples = []
    remaining = cap
    for _, group in groups:
        n = min(len(group), per_group, remaining)
        if n > 0:
            samples.append(group.sample(n=n, random_state=seed))
            remaining -= n
    if remaining > 0:
        used = pd.concat(samples) if samples else df.iloc[0:0]
        rest = df.drop(index=used.index, errors="ignore")
        if len(rest):
            samples.append(rest.sample(n=min(remaining, len(rest)), random_state=seed + 17))
    return pd.concat(samples, ignore_index=True).reset_index(drop=True)


def dataset_rows(catalog: pd.DataFrame, dataset: str, use_val_as_test: bool = False) -> pd.DataFrame:
    data = catalog[(catalog["dataset"].eq(dataset)) & catalog["exists"].astype(bool)].copy()
    if use_val_as_test:
        data.loc[data["split"].eq("val"), "split"] = "test"
    return data[data["split"].isin(["train", "test"])].reset_index(drop=True)


def direct_task_frames(data: pd.DataFrame, task: str, train_cap: int | None, test_cap: int | None, seed: int):
    if task == "detection":
        work = data[data["vehicle_present"].notna()].copy()
        work["_target"] = work["vehicle_present"].astype(int)
        work["_label"] = work["_target"].astype(str)
    elif task == "vehicle_type":
        work = data[data["vehicle_type"].isin(VEHICLE_TYPES)].copy()
        label_to_id = {label: idx for idx, label in enumerate(VEHICLE_TYPES)}
        work["_target"] = work["vehicle_type"].map(label_to_id).astype(int)
        work["_label"] = work["vehicle_type"].astype(str)
    else:
        raise ValueError(task)
    train = stratified_cap(work[work["split"].eq("train")], "_label", train_cap, seed)
    test = stratified_cap(work[work["split"].eq("test")], "_label", test_cap, seed + 101)
    return train, test


def structured_frames(data: pd.DataFrame, train_cap: int | None, test_cap: int | None, seed: int):
    work = data[data["vehicle_present"].notna()].copy()
    type_to_id = {label: idx for idx, label in enumerate(TYPE_WITH_BG)}
    work["_det"] = work["vehicle_present"].astype(int)
    work["_type"] = -1
    work.loc[work["_det"].eq(0), "_type"] = type_to_id["background"]
    type_mask = work["vehicle_type"].isin(VEHICLE_TYPES)
    work.loc[type_mask, "_type"] = work.loc[type_mask, "vehicle_type"].map(type_to_id).astype(int)
    work["_label"] = work["_det"].astype(str) + "_" + work["_type"].astype(str)
    train = stratified_cap(work[work["split"].eq("train")], "_label", train_cap, seed)
    test = stratified_cap(work[work["split"].eq("test")], "_label", test_cap, seed + 211)
    return train, test


def sklearn_baselines(x_train, y_train, x_test, seed: int, rf_trees: int):
    logreg = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2500, class_weight="balanced", random_state=seed),
    )
    logreg.fit(x_train, y_train)
    yield "logistic_regression", logreg.predict(x_test)
    rf = RandomForestClassifier(
        n_estimators=rf_trees,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=-1,
    )
    rf.fit(x_train, y_train)
    yield f"random_forest_{rf_trees}", rf.predict(x_test)


def tensor_loader(x: np.ndarray, *ys: np.ndarray, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    tensors = [torch.from_numpy(x.astype(np.float32))]
    tensors.extend(torch.from_numpy(y) for y in ys)
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle, generator=gen)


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


class RelationalTrafficNet(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden: int,
        dropout: float,
        use_evidence: bool,
        use_evidence_concat: bool = True,
    ):
        super().__init__()
        self.use_evidence = use_evidence
        self.use_evidence_concat = use_evidence_concat
        self.shared = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.evidence = nn.Linear(hidden, len(TYPE_WITH_BG)) if use_evidence else None
        head_dim = hidden + len(TYPE_WITH_BG) if use_evidence and use_evidence_concat else hidden
        self.det_head = nn.Linear(head_dim, 2)
        self.type_head = nn.Linear(head_dim, len(TYPE_WITH_BG))

    def forward(self, x):
        h = self.shared(x)
        evidence = self.evidence(h) if self.evidence is not None else None
        z = torch.cat([h, evidence], dim=1) if evidence is not None and self.use_evidence_concat else h
        return self.det_head(z), self.type_head(z), evidence


def fit_single_mlp(x_train, y_train, args, device: torch.device, seed: int, classes: int) -> SingleTaskMLP:
    model = SingleTaskMLP(x_train.shape[1], classes, args.hidden_dim, args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    dl = tensor_loader(x_train, y_train.astype(np.int64), batch_size=args.batch_size, shuffle=True, seed=seed)
    for _ in range(args.epochs):
        model.train()
        for xb, yb in dl:
            xb = xb.to(device)
            yb = yb.long().to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def predict_single_mlp(model: SingleTaskMLP, x: np.ndarray, args, device: torch.device) -> np.ndarray:
    model.eval()
    preds = []
    for (xb,) in tensor_loader(x, batch_size=args.batch_size, shuffle=False, seed=0):
        preds.append(torch.argmax(model(xb.to(device)), dim=1).cpu().numpy())
    return np.concatenate(preds)


def relational_variant_config(variant: str) -> dict[str, bool]:
    if variant == "shared_mtl":
        return {
            "use_evidence": False,
            "use_evidence_concat": False,
            "use_consistency": False,
            "use_evidence_supervision": False,
        }
    if variant == "evidence_mtl":
        return {
            "use_evidence": True,
            "use_evidence_concat": True,
            "use_consistency": False,
            "use_evidence_supervision": False,
        }
    if variant == "consistency_mtl":
        return {
            "use_evidence": True,
            "use_evidence_concat": False,
            "use_consistency": True,
            "use_evidence_supervision": False,
        }
    if variant == "full_relational":
        return {
            "use_evidence": True,
            "use_evidence_concat": True,
            "use_consistency": True,
            "use_evidence_supervision": False,
        }
    if variant == "supervised_evidence":
        return {
            "use_evidence": True,
            "use_evidence_concat": True,
            "use_consistency": True,
            "use_evidence_supervision": True,
        }
    raise ValueError(f"Unknown relational variant: {variant}")


def fit_relational(x_train, det_train, type_train, args, device: torch.device, seed: int, variant: str):
    cfg = relational_variant_config(variant)
    model = RelationalTrafficNet(
        x_train.shape[1],
        args.hidden_dim,
        args.dropout,
        cfg["use_evidence"],
        cfg["use_evidence_concat"],
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    ce = nn.CrossEntropyLoss(reduction="none")
    det_counts = np.bincount(det_train, minlength=2).astype(np.float32)
    det_weights = det_counts.sum() / np.maximum(2.0 * det_counts, 1.0)
    type_obs = type_train[type_train >= 0]
    type_counts = np.bincount(type_obs, minlength=len(TYPE_WITH_BG)).astype(np.float32)
    type_weights = type_counts.sum() / np.maximum(len(TYPE_WITH_BG) * type_counts, 1.0)
    if not getattr(args, "class_balance_loss", True):
        det_weights[:] = 1.0
        type_weights[:] = 1.0
    det_weights_t = torch.from_numpy(det_weights).float().to(device)
    type_weights_t = torch.from_numpy(type_weights).float().to(device)
    dl = tensor_loader(x_train, det_train, type_train, batch_size=args.batch_size, shuffle=True, seed=seed)
    for _ in range(args.epochs):
        model.train()
        for xb, det_y, type_y in dl:
            xb = xb.to(device)
            det_y = det_y.long().to(device)
            type_y = type_y.long().to(device)
            opt.zero_grad()
            det_logits, type_logits, evidence = model(xb)
            det_loss = (ce(det_logits, det_y) * det_weights_t[det_y]).mean()
            type_mask = type_y.ge(0)
            if type_mask.any():
                type_loss = (ce(type_logits[type_mask], type_y[type_mask]) * type_weights_t[type_y[type_mask]]).mean()
            else:
                type_loss = torch.zeros((), device=device)
            det_vehicle = torch.softmax(det_logits, dim=1)[:, 1]
            type_vehicle = 1.0 - torch.softmax(type_logits, dim=1)[:, 0]
            consistency = torch.mean((det_vehicle - type_vehicle) ** 2) if cfg["use_consistency"] else torch.zeros((), device=device)
            evidence_consistency = torch.zeros((), device=device)
            if cfg["use_consistency"] and evidence is not None:
                evidence_vehicle = 1.0 - torch.softmax(evidence, dim=1)[:, 0]
                evidence_consistency = torch.mean((det_vehicle - evidence_vehicle) ** 2)
            if cfg["use_evidence_supervision"] and evidence is not None and type_mask.any():
                evidence_loss = (ce(evidence[type_mask], type_y[type_mask]) * type_weights_t[type_y[type_mask]]).mean()
            else:
                evidence_loss = torch.zeros((), device=device)
            loss = (
                det_loss
                + args.type_loss_weight * type_loss
                + args.consistency_weight * consistency
                + args.evidence_weight * evidence_consistency
                + getattr(args, "evidence_supervision_weight", 1.0) * evidence_loss
            )
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def predict_relational(model: RelationalTrafficNet, x: np.ndarray, task: str, args, device: torch.device) -> np.ndarray:
    model.eval()
    preds = []
    for (xb,) in tensor_loader(x, batch_size=args.batch_size, shuffle=False, seed=0):
        det_logits, type_logits, _ = model(xb.to(device))
        if task == "detection":
            pred = torch.argmax(det_logits, dim=1)
        elif task == "vehicle_type":
            pred = torch.argmax(type_logits[:, 1:], dim=1)
        else:
            raise ValueError(task)
        preds.append(pred.cpu().numpy())
    return np.concatenate(preds)


@torch.no_grad()
def collect_relational_outputs(model: RelationalTrafficNet, x: np.ndarray, args, device: torch.device):
    model.eval()
    det_probs = []
    type_probs = []
    evidence_probs = []
    for (xb,) in tensor_loader(x, batch_size=args.batch_size, shuffle=False, seed=0):
        det_logits, type_logits, evidence = model(xb.to(device))
        det_probs.append(torch.softmax(det_logits, dim=1).cpu().numpy())
        type_probs.append(torch.softmax(type_logits, dim=1).cpu().numpy())
        if evidence is not None:
            evidence_probs.append(torch.softmax(evidence, dim=1).cpu().numpy())
    return {
        "det_probs": np.vstack(det_probs),
        "type_probs": np.vstack(type_probs),
        "evidence_probs": np.vstack(evidence_probs) if evidence_probs else None,
    }


def scaled(train_x: np.ndarray, test_x: np.ndarray):
    scaler = StandardScaler()
    return scaler.fit_transform(train_x).astype(np.float32), scaler.transform(test_x).astype(np.float32)


def run_dataset(dataset: str, catalog: pd.DataFrame, args, device: torch.device, seed: int):
    data = dataset_rows(catalog, dataset, use_val_as_test=args.use_val_as_test)
    if data.empty:
        return
    for task in args.tasks:
        train_df, test_df = direct_task_frames(data, task, args.train_cap, args.test_cap, seed)
        if train_df.empty or test_df.empty or train_df["_target"].nunique() < 2 or test_df["_target"].nunique() < 2:
            continue
        key = stable_name(train_df["path"].astype(str).tolist() + test_df["path"].astype(str).tolist(), dataset, task, seed)
        x_train = feature_matrix(train_df, args.cache_dir / f"{dataset}_{task}_{seed}_{key}_train.npz", args.sample_rate, args.n_mels, args.refresh)
        x_test = feature_matrix(test_df, args.cache_dir / f"{dataset}_{task}_{seed}_{key}_test.npz", args.sample_rate, args.n_mels, args.refresh)
        y_train = train_df["_target"].to_numpy(dtype=np.int64)
        y_test = test_df["_target"].to_numpy(dtype=np.int64)
        for model_name, pred in sklearn_baselines(x_train, y_train, x_test, seed, args.rf_trees):
            yield metric_row(dataset, task, model_name, seed, len(train_df), y_test, pred)
        x_train_s, x_test_s = scaled(x_train, x_test)
        mlp = fit_single_mlp(x_train_s, y_train, args, device, seed, int(np.max(y_train)) + 1)
        pred = predict_single_mlp(mlp, x_test_s, args, device)
        yield metric_row(dataset, task, "single_task_mlp", seed, len(train_df), y_test, pred)

    train_df, test_df = structured_frames(data, args.train_cap, args.test_cap, seed)
    if train_df.empty or test_df.empty:
        return
    key = stable_name(train_df["path"].astype(str).tolist() + test_df["path"].astype(str).tolist(), dataset, "relational", seed)
    x_train = feature_matrix(train_df, args.cache_dir / f"{dataset}_relational_{seed}_{key}_train.npz", args.sample_rate, args.n_mels, args.refresh)
    x_test = feature_matrix(test_df, args.cache_dir / f"{dataset}_relational_{seed}_{key}_test.npz", args.sample_rate, args.n_mels, args.refresh)
    x_train_s, x_test_s = scaled(x_train, x_test)
    det_train = train_df["_det"].to_numpy(dtype=np.int64)
    type_train = train_df["_type"].to_numpy(dtype=np.int64)
    det_test = test_df["_det"].to_numpy(dtype=np.int64)
    type_test = test_df["_type"].to_numpy(dtype=np.int64)
    for variant in args.variants:
        model = fit_relational(x_train_s, det_train, type_train, args, device, seed, variant)
        if "detection" in args.tasks and len(np.unique(det_test)) >= 2:
            pred = predict_relational(model, x_test_s, "detection", args, device)
            yield metric_row(dataset, "detection", variant, seed, len(train_df), det_test, pred)
        if "vehicle_type" in args.tasks:
            type_mask = type_test > 0
            if type_mask.any() and len(np.unique(type_test[type_mask])) >= 2:
                y_true = type_test[type_mask] - 1
                pred = predict_relational(model, x_test_s[type_mask], "vehicle_type", args, device)
                yield metric_row(dataset, "vehicle_type", variant, seed, len(train_df), y_true, pred)
