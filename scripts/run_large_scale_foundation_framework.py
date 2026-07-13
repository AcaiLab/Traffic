import argparse
import csv
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from run_large_scale_framework_benchmark import (
    VEHICLE_TYPES,
    TYPE_WITH_BG,
    collect_relational_outputs,
    fit_relational,
    fit_single_mlp,
    predict_single_mlp,
    scaled,
    sklearn_baselines,
)


FIELDS = [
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
DIAGNOSTIC_FIELDS = [
    "dataset",
    "feature_view",
    "variant",
    "seed",
    "diagnostic",
    "class_name",
    "value",
    "n",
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


def append_diagnostics(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=DIAGNOSTIC_FIELDS)
        if not exists:
            writer.writeheader()
        for row_data in rows:
            writer.writerow({field: row_data.get(field, "") for field in DIAGNOSTIC_FIELDS})


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def row(
    dataset: str,
    view: str,
    task: str,
    model: str,
    seed: int,
    train_rows: int,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, object]:
    return {
        "dataset": dataset,
        "feature_view": view,
        "task": task,
        "model": model,
        "seed": seed,
        "train_rows": int(train_rows),
        "test_rows": int(len(y_true)),
        **metrics(y_true, y_pred),
    }


def emb_file(embed_dir: Path, view: str, dataset: str, split: str, scope: str) -> Path:
    return embed_dir / f"{view}_{dataset}_relational_{split}_{scope}.npz"


def load_npz(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(path)
    z = np.load(path, allow_pickle=True)
    return {key: z[key] for key in z.files}


def load_view(embed_dir: Path, view: str, dataset: str, scope: str):
    if view in {"ast", "clap"}:
        train = load_npz(emb_file(embed_dir, view, dataset, "train", scope))
        test = load_npz(emb_file(embed_dir, view, dataset, "test", scope))
        return (
            train["features"].astype(np.float32),
            np.array(train["paths"], dtype=str),
            train["labels"].astype(str),
            test["features"].astype(np.float32),
            np.array(test["paths"], dtype=str),
            test["labels"].astype(str),
        )
    if view == "ast_clap":
        ast = load_view(embed_dir, "ast", dataset, scope)
        clap = load_view(embed_dir, "clap", dataset, scope)
        if list(ast[1]) != list(clap[1]) or list(ast[4]) != list(clap[4]):
            raise ValueError(f"AST/CLAP path mismatch for {dataset}")
        return (
            np.hstack([ast[0], clap[0]]).astype(np.float32),
            ast[1],
            ast[2],
            np.hstack([ast[3], clap[3]]).astype(np.float32),
            ast[4],
            ast[5],
        )
    raise ValueError(view)


def catalog_lookup(catalog: pd.DataFrame, dataset: str) -> dict[str, dict[str, object]]:
    data = catalog[catalog["dataset"].astype(str).eq(dataset)].copy()
    data["path"] = data["path"].astype(str)
    return data.set_index("path").to_dict("index")


def label_arrays(paths: np.ndarray, det_labels: np.ndarray, lookup: dict[str, dict[str, object]]):
    det = det_labels.astype(float).astype(np.int64)
    type_to_id = {label: idx for idx, label in enumerate(TYPE_WITH_BG)}
    vehicle_to_id = {label: idx for idx, label in enumerate(VEHICLE_TYPES)}
    type_ids = np.full(len(paths), -1, dtype=np.int64)
    vehicle_type_ids = np.full(len(paths), -1, dtype=np.int64)
    for idx, path in enumerate(paths):
        row_data = lookup.get(str(path), {})
        vt = row_data.get("vehicle_type")
        vt = None if pd.isna(vt) else str(vt)
        if det[idx] == 0:
            type_ids[idx] = type_to_id["background"]
        elif vt in type_to_id:
            type_ids[idx] = type_to_id[vt]
            vehicle_type_ids[idx] = vehicle_to_id[vt]
    return det, type_ids, vehicle_type_ids


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, bins: int = 10) -> float:
    if len(y_true) == 0:
        return float("nan")
    pred = np.argmax(probs, axis=1)
    conf = np.max(probs, axis=1)
    correct = pred == y_true
    ece = 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi == 1.0:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        if not np.any(mask):
            continue
        ece += float(mask.mean()) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    return ece


def safe_mean(values: np.ndarray) -> float:
    return float(np.mean(values)) if len(values) else float("nan")


def diagnostic_rows(
    dataset: str,
    view: str,
    variant: str,
    seed: int,
    det_test: np.ndarray,
    type_test: np.ndarray,
    vehicle_type_test: np.ndarray,
    outputs: dict[str, np.ndarray | None],
) -> list[dict[str, object]]:
    det_probs = outputs["det_probs"]
    type_probs = outputs["type_probs"]
    evidence_probs = outputs["evidence_probs"]
    det_vehicle = det_probs[:, 1]
    type_vehicle = 1.0 - type_probs[:, 0]
    type_argmax = np.argmax(type_probs, axis=1)
    rows = [
        {
            "dataset": dataset,
            "feature_view": view,
            "variant": variant,
            "seed": seed,
            "diagnostic": "det_type_abs_gap_mean",
            "class_name": "all",
            "value": float(np.mean(np.abs(det_vehicle - type_vehicle))),
            "n": len(det_test),
        },
        {
            "dataset": dataset,
            "feature_view": view,
            "variant": variant,
            "seed": seed,
            "diagnostic": "type_vehicle_when_background_mean",
            "class_name": "background",
            "value": safe_mean(type_vehicle[det_test == 0]),
            "n": int(np.sum(det_test == 0)),
        },
        {
            "dataset": dataset,
            "feature_view": view,
            "variant": variant,
            "seed": seed,
            "diagnostic": "nonbackground_type_on_background_rate",
            "class_name": "background",
            "value": safe_mean((type_argmax[det_test == 0] != 0).astype(float)),
            "n": int(np.sum(det_test == 0)),
        },
        {
            "dataset": dataset,
            "feature_view": view,
            "variant": variant,
            "seed": seed,
            "diagnostic": "det_ece",
            "class_name": "all",
            "value": expected_calibration_error(det_test, det_probs),
            "n": len(det_test),
        },
    ]
    type_mask = vehicle_type_test >= 0
    if np.any(type_mask):
        rows.append(
            {
                "dataset": dataset,
                "feature_view": view,
                "variant": variant,
                "seed": seed,
                "diagnostic": "vehicle_type_ece",
                "class_name": "vehicle_type",
                "value": expected_calibration_error(vehicle_type_test[type_mask], type_probs[type_mask, 1:]),
                "n": int(type_mask.sum()),
            }
        )
    if evidence_probs is not None:
        evidence_vehicle = 1.0 - evidence_probs[:, 0]
        rows.append(
            {
                "dataset": dataset,
                "feature_view": view,
                "variant": variant,
                "seed": seed,
                "diagnostic": "det_evidence_abs_gap_mean",
                "class_name": "all",
                "value": float(np.mean(np.abs(det_vehicle - evidence_vehicle))),
                "n": len(det_test),
            }
        )
        for class_id, class_name in enumerate(TYPE_WITH_BG):
            mask = type_test == class_id
            if not np.any(mask):
                continue
            true_prob = evidence_probs[mask, class_id]
            other = np.delete(evidence_probs[mask], class_id, axis=1)
            rows.append(
                {
                    "dataset": dataset,
                    "feature_view": view,
                    "variant": variant,
                    "seed": seed,
                    "diagnostic": "evidence_true_minus_max_other_mean",
                    "class_name": class_name,
                    "value": float(np.mean(true_prob - np.max(other, axis=1))),
                    "n": int(mask.sum()),
                }
            )
            for prob_id, prob_name in enumerate(TYPE_WITH_BG):
                rows.append(
                    {
                        "dataset": dataset,
                        "feature_view": view,
                        "variant": variant,
                        "seed": seed,
                        "diagnostic": f"evidence_prob_{prob_name}_mean",
                        "class_name": class_name,
                        "value": float(np.mean(evidence_probs[mask, prob_id])),
                        "n": int(mask.sum()),
                    }
                )
    return rows


def run_one(dataset: str, view: str, seed: int, catalog: pd.DataFrame, args, device: torch.device):
    x_train, train_paths, train_det_raw, x_test, test_paths, test_det_raw = load_view(
        args.embed_dir, view, dataset, args.embedding_scope
    )
    lookup = catalog_lookup(catalog, dataset)
    det_train, type_train, vehicle_type_train = label_arrays(train_paths, train_det_raw, lookup)
    det_test, type_test, vehicle_type_test = label_arrays(test_paths, test_det_raw, lookup)

    if "detection" in args.tasks and len(np.unique(det_train)) >= 2 and len(np.unique(det_test)) >= 2:
        for model_name, pred in sklearn_baselines(x_train, det_train, x_test, seed, args.rf_trees):
            yield row(dataset, view, "detection", model_name, seed, len(det_train), det_test, pred)
        x_train_s, x_test_s = scaled(x_train, x_test)
        mlp = fit_single_mlp(x_train_s, det_train, args, device, seed, 2)
        pred = predict_single_mlp(mlp, x_test_s, args, device)
        yield row(dataset, view, "detection", "single_task_mlp", seed, len(det_train), det_test, pred)

    train_type_mask = vehicle_type_train >= 0
    test_type_mask = vehicle_type_test >= 0
    if (
        "vehicle_type" in args.tasks
        and train_type_mask.any()
        and test_type_mask.any()
        and len(np.unique(vehicle_type_train[train_type_mask])) >= 2
        and len(np.unique(vehicle_type_test[test_type_mask])) >= 2
    ):
        y_train = vehicle_type_train[train_type_mask]
        y_test = vehicle_type_test[test_type_mask]
        for model_name, pred in sklearn_baselines(
            x_train[train_type_mask], y_train, x_test[test_type_mask], seed, args.rf_trees
        ):
            yield row(dataset, view, "vehicle_type", model_name, seed, int(train_type_mask.sum()), y_test, pred)
        x_train_s, x_test_s = scaled(x_train[train_type_mask], x_test[test_type_mask])
        mlp = fit_single_mlp(
            x_train_s,
            y_train,
            args,
            device,
            seed,
            len(VEHICLE_TYPES),
        )
        pred = predict_single_mlp(mlp, x_test_s, args, device)
        yield row(dataset, view, "vehicle_type", "single_task_mlp", seed, int(train_type_mask.sum()), y_test, pred)

    x_train_s, x_test_s = scaled(x_train, x_test)
    for variant in args.variants:
        if len(np.unique(det_train)) < 2 and not train_type_mask.any():
            continue
        model = fit_relational(x_train_s, det_train, type_train, args, device, seed, variant)
        outputs = collect_relational_outputs(model, x_test_s, args, device)
        if args.diagnostics_out:
            append_diagnostics(
                args.diagnostics_out,
                diagnostic_rows(dataset, view, variant, seed, det_test, type_test, vehicle_type_test, outputs),
            )
        if "detection" in args.tasks and len(np.unique(det_test)) >= 2:
            pred = np.argmax(outputs["det_probs"], axis=1)
            yield row(dataset, view, "detection", variant, seed, len(det_train), det_test, pred)
        if "vehicle_type" in args.tasks and test_type_mask.any() and len(np.unique(vehicle_type_test[test_type_mask])) >= 2:
            pred = np.argmax(outputs["type_probs"][test_type_mask, 1:], axis=1)
            yield row(
                dataset,
                view,
                "vehicle_type",
                variant,
                seed,
                len(det_train),
                vehicle_type_test[test_type_mask],
                pred,
            )
