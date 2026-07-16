from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from melaudis_classification_common import (
    DEFAULT_DATA_ROOT,
    DEFAULT_METADATA,
    TASK_SPECS,
    MelaudisAudioDataset,
    MulticlassFocalLoss,
    MultilabelFocalLoss,
    build_model,
    count_distribution,
    load_task_rows,
    multiclass_metrics,
    multiclass_weights,
    multilabel_metrics,
    multilabel_positive_weights,
    set_seed,
    split_rows,
    stratified_smoke_subset,
    tune_multilabel_thresholds,
    write_json,
)


DEFAULT_OUTPUT_DIR = Path("artifacts/models/melaudis_classification")


def make_loader(
    rows: list[dict[str, str]],
    *,
    task_name: str,
    data_root: Path,
    sample_rate: int,
    duration_seconds: float,
    amplitude_mode: str,
    training: bool,
    batch_size: int,
    num_workers: int,
    use_cuda: bool,
) -> tuple[MelaudisAudioDataset, DataLoader]:
    dataset = MelaudisAudioDataset(
        rows,
        task_name=task_name,
        data_root=data_root,
        sample_rate=sample_rate,
        duration_seconds=duration_seconds,
        amplitude_mode=amplitude_mode,
        training=training,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=training,
        num_workers=num_workers,
        pin_memory=use_cuda,
        persistent_workers=num_workers > 0,
    )
    return dataset, loader


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_function: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_examples = 0
    for waveforms, targets, _ in loader:
        waveforms = waveforms.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(waveforms, augment=True)
        loss = loss_function(logits, targets)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        batch_size = targets.shape[0]
        total_loss += float(loss.item()) * batch_size
        total_examples += batch_size
    return total_loss / max(total_examples, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    loss_function: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total_examples = 0
    targets_all: list[np.ndarray] = []
    logits_all: list[np.ndarray] = []
    indices_all: list[np.ndarray] = []
    for waveforms, targets, indices in loader:
        waveforms = waveforms.to(device, non_blocking=True)
        targets_device = targets.to(device, non_blocking=True)
        logits = model(waveforms)
        loss = loss_function(logits, targets_device)
        batch_size = targets.shape[0]
        total_loss += float(loss.item()) * batch_size
        total_examples += batch_size
        targets_all.append(targets.numpy())
        logits_all.append(logits.cpu().numpy())
        indices_all.append(indices.numpy())
    return (
        total_loss / max(total_examples, 1),
        np.concatenate(targets_all),
        np.concatenate(logits_all),
        np.concatenate(indices_all),
    )


def probabilities_from_logits(logits: np.ndarray, kind: str) -> np.ndarray:
    if kind == "multiclass":
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        return exp / exp.sum(axis=1, keepdims=True)
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))


def validation_score(
    targets: np.ndarray,
    probabilities: np.ndarray,
    task_name: str,
) -> tuple[float, dict[str, object]]:
    spec = TASK_SPECS[task_name]
    if spec.kind == "multiclass":
        metrics = multiclass_metrics(targets.astype(np.int64), probabilities, spec.classes)
        return float(metrics["macro_f1"]), metrics
    thresholds = np.full(len(spec.classes), 0.5, dtype=np.float64)
    metrics = multilabel_metrics(
        targets.astype(np.int64),
        probabilities,
        spec.classes,
        thresholds,
    )
    score_value = metrics["mean_average_precision"]
    score = float(score_value) if score_value is not None else float(metrics["macro_f1"])
    return score, metrics


def save_predictions(
    path: Path,
    *,
    rows: list[dict[str, str]],
    indices: np.ndarray,
    targets: np.ndarray,
    probabilities: np.ndarray,
    task_name: str,
    thresholds: np.ndarray | None,
) -> None:
    spec = TASK_SPECS[task_name]
    path.parent.mkdir(parents=True, exist_ok=True)
    common = ["filename", "relpath", "recording_group", "recording_split", "count_label"]
    if spec.kind == "multiclass":
        fieldnames = common + ["true_label", "predicted_label"] + [
            f"prob_{name}" for name in spec.classes
        ]
    else:
        fieldnames = common.copy()
        for name in spec.classes:
            fieldnames.extend([f"true_{name}", f"prob_{name}", f"pred_{name}"])

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row_index, target, probability in zip(indices, targets, probabilities, strict=True):
            source = rows[int(row_index)]
            output: dict[str, object] = {
                "filename": source["filename"],
                "relpath": source["relpath"],
                "recording_group": source["recording_group"],
                "recording_split": source["recording_split"],
                "count_label": source["count_label"],
            }
            if spec.kind == "multiclass":
                true_index = int(target)
                predicted_index = int(np.argmax(probability))
                output["true_label"] = spec.classes[true_index]
                output["predicted_label"] = spec.classes[predicted_index]
                for index, name in enumerate(spec.classes):
                    output[f"prob_{name}"] = f"{float(probability[index]):.8f}"
            else:
                assert thresholds is not None
                for index, name in enumerate(spec.classes):
                    output[f"true_{name}"] = int(target[index])
                    output[f"prob_{name}"] = f"{float(probability[index]):.8f}"
                    output[f"pred_{name}"] = int(probability[index] >= thresholds[index])
            writer.writerow(output)


def save_group_metrics(
    path: Path,
    *,
    rows: list[dict[str, str]],
    indices: np.ndarray,
    targets: np.ndarray,
    probabilities: np.ndarray,
    task_name: str,
    thresholds: np.ndarray | None,
) -> None:
    spec = TASK_SPECS[task_name]
    groups: dict[str, list[int]] = {}
    for position, row_index in enumerate(indices):
        group = rows[int(row_index)]["recording_group"]
        groups.setdefault(group, []).append(position)

    records: list[dict[str, object]] = []
    for group, positions in sorted(groups.items()):
        selected_targets = targets[positions]
        selected_probabilities = probabilities[positions]
        if spec.kind == "multiclass":
            predictions = selected_probabilities.argmax(axis=1)
            record = {
                "recording_group": group,
                "examples": len(positions),
                "accuracy": float((predictions == selected_targets).mean()),
                "macro_f1": float(
                    f1_score(
                        selected_targets,
                        predictions,
                        labels=np.arange(len(spec.classes)),
                        average="macro",
                        zero_division=0,
                    )
                ),
            }
        else:
            assert thresholds is not None
            predictions = (
                selected_probabilities >= thresholds.reshape(1, -1)
            ).astype(np.int64)
            record = {
                "recording_group": group,
                "examples": len(positions),
                "micro_f1": float(
                    f1_score(selected_targets, predictions, average="micro", zero_division=0)
                ),
                "macro_f1": float(
                    f1_score(selected_targets, predictions, average="macro", zero_division=0)
                ),
            }
        records.append(record)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def build_loss(
    *,
    task_name: str,
    loss_name: str,
    train_rows: list[dict[str, str]],
    class_weighting: str,
    positive_weighting: str,
    focal_gamma: float,
    label_smoothing: float,
    device: torch.device,
) -> tuple[nn.Module, dict[str, float]]:
    spec = TASK_SPECS[task_name]
    if spec.kind == "multiclass":
        weights = multiclass_weights(
            train_rows,
            len(spec.classes),
            class_weighting,
        ).to(device)
        metadata = {name: float(weights[index].item()) for index, name in enumerate(spec.classes)}
        if loss_name == "cross_entropy":
            return (
                nn.CrossEntropyLoss(weight=weights, label_smoothing=label_smoothing),
                metadata,
            )
        if loss_name == "focal":
            return (
                MulticlassFocalLoss(
                    class_weights=weights,
                    gamma=focal_gamma,
                    label_smoothing=label_smoothing,
                ),
                metadata,
            )
        raise ValueError("Multiclass tasks require cross_entropy or focal loss")

    weights = multilabel_positive_weights(train_rows, positive_weighting).to(device)
    metadata = {name: float(weights[index].item()) for index, name in enumerate(spec.classes)}
    if loss_name == "bce":
        return nn.BCEWithLogitsLoss(pos_weight=weights), metadata
    if loss_name == "focal_bce":
        return MultilabelFocalLoss(pos_weight=weights, gamma=focal_gamma), metadata
    raise ValueError("Multilabel tasks require bce or focal_bce loss")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train a defensible MELAUDIS traffic-status or vehicle-type classifier."
    )
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--task", choices=tuple(TASK_SPECS), required=True)
    parser.add_argument("--architecture", choices=("cnn", "crnn"), default="cnn")
    parser.add_argument(
        "--loss",
        choices=("cross_entropy", "focal", "bce", "focal_bce"),
        required=True,
    )
    parser.add_argument(
        "--class-weighting",
        choices=("none", "inverse_frequency", "sqrt_inverse_frequency"),
        default="sqrt_inverse_frequency",
    )
    parser.add_argument(
        "--positive-weighting",
        choices=("none", "sqrt", "full"),
        default="sqrt",
    )
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--amplitude-mode", choices=("rms", "center_only"), default="rms")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--sample-rate", type=int, default=16_000)
    parser.add_argument("--duration-seconds", type=float, default=2.0)
    parser.add_argument("--n-mels", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--early-stopping-patience", type=int, default=5)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    spec = TASK_SPECS[args.task]
    use_cuda = torch.cuda.is_available() and not args.cpu
    device = torch.device("cuda" if use_cuda else "cpu")
    print(f"Task: {args.task} ({spec.kind})")
    print(f"Architecture: {args.architecture}; loss: {args.loss}")
    print("Device:", device)
    if use_cuda:
        print("GPU:", torch.cuda.get_device_name(0))

    splits = split_rows(load_task_rows(args.metadata, args.task))
    if args.smoke_test:
        splits["train"] = stratified_smoke_subset(
            splits["train"], args.task, per_class=32, seed=args.seed
        )
        splits["val"] = stratified_smoke_subset(
            splits["val"], args.task, per_class=24, seed=args.seed + 1
        )
        args.epochs = 1

    for split in ("train", "val", "test"):
        print(
            f"{split}: {len(splits[split])} rows; "
            f"distribution={count_distribution(splits[split], args.task)}"
        )

    train_dataset, train_loader = make_loader(
        splits["train"],
        task_name=args.task,
        data_root=args.data_root,
        sample_rate=args.sample_rate,
        duration_seconds=args.duration_seconds,
        amplitude_mode=args.amplitude_mode,
        training=True,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_cuda=use_cuda,
    )
    _, val_loader = make_loader(
        splits["val"],
        task_name=args.task,
        data_root=args.data_root,
        sample_rate=args.sample_rate,
        duration_seconds=args.duration_seconds,
        amplitude_mode=args.amplitude_mode,
        training=False,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_cuda=use_cuda,
    )

    model = build_model(
        args.architecture,
        sample_rate=args.sample_rate,
        n_mels=args.n_mels,
        outputs=len(spec.classes),
    ).to(device)
    loss_function, loss_weights = build_loss(
        task_name=args.task,
        loss_name=args.loss,
        train_rows=splits["train"],
        class_weighting=args.class_weighting,
        positive_weighting=args.positive_weighting,
        focal_gamma=args.focal_gamma,
        label_smoothing=args.label_smoothing,
        device=device,
    )
    print("Loss weights:", {key: round(value, 4) for key, value in loss_weights.items()})

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=1,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "best_state_dict.pt"
    history: list[dict[str, float | int]] = []
    best_score = -math.inf
    best_epoch = 0
    epochs_without_improvement = 0
    started = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, loss_function, device)
        val_loss, val_targets, val_logits, _ = evaluate(
            model, val_loader, loss_function, device
        )
        val_probabilities = probabilities_from_logits(val_logits, spec.kind)
        score, val_metrics_epoch = validation_score(
            val_targets, val_probabilities, args.task
        )
        scheduler.step(score)
        learning_rate = float(optimizer.param_groups[0]["lr"])
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "validation_selection_score": score,
                "learning_rate": learning_rate,
            }
        )
        metric_name = "macro_f1" if spec.kind == "multiclass" else "mAP"
        print(
            f"Epoch {epoch:02d}/{args.epochs}: train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} val_{metric_name}={score:.4f} "
            f"lr={learning_rate:.2e}"
        )
        if score > best_score + 1e-5:
            best_score = score
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= args.early_stopping_patience:
            print(f"Early stopping after {epoch} epochs.")
            break

    model.load_state_dict(
        torch.load(checkpoint_path, map_location=device, weights_only=True)
    )
    val_loss, val_targets, val_logits, val_indices = evaluate(
        model, val_loader, loss_function, device
    )
    val_probabilities = probabilities_from_logits(val_logits, spec.kind)

    if spec.kind == "multiclass":
        thresholds = None
        validation_metrics = multiclass_metrics(
            val_targets.astype(np.int64), val_probabilities, spec.classes
        )
    else:
        thresholds = tune_multilabel_thresholds(
            val_targets.astype(np.int64), val_probabilities
        )
        validation_metrics = multilabel_metrics(
            val_targets.astype(np.int64),
            val_probabilities,
            spec.classes,
            thresholds,
        )
    validation_metrics["loss"] = val_loss

    save_predictions(
        args.output_dir / "val_predictions.csv",
        rows=splits["val"],
        indices=val_indices,
        targets=val_targets,
        probabilities=val_probabilities,
        task_name=args.task,
        thresholds=thresholds,
    )
    save_group_metrics(
        args.output_dir / "val_group_metrics.csv",
        rows=splits["val"],
        indices=val_indices,
        targets=val_targets,
        probabilities=val_probabilities,
        task_name=args.task,
        thresholds=thresholds,
    )

    results: dict[str, object] = {
        "task": args.task,
        "kind": spec.kind,
        "description": spec.description,
        "classes": list(spec.classes),
        "architecture": args.architecture,
        "loss": args.loss,
        "class_weighting": args.class_weighting,
        "positive_weighting": args.positive_weighting,
        "loss_weights": loss_weights,
        "amplitude_mode": args.amplitude_mode,
        "checkpoint_selection_metric": (
            "validation_macro_f1" if spec.kind == "multiclass" else "validation_mean_average_precision"
        ),
        "best_validation_selection_score": best_score,
        "best_epoch": best_epoch,
        "seed": args.seed,
        "metadata": str(args.metadata),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if use_cuda else None,
        "elapsed_seconds": time.perf_counter() - started,
        "split_sizes": {split: len(rows) for split, rows in splits.items()},
        "split_distributions": {
            split: count_distribution(rows, args.task) for split, rows in splits.items()
        },
        "validation": validation_metrics,
        "smoke_test": args.smoke_test,
    }

    if not args.smoke_test:
        _, test_loader = make_loader(
            splits["test"],
            task_name=args.task,
            data_root=args.data_root,
            sample_rate=args.sample_rate,
            duration_seconds=args.duration_seconds,
            amplitude_mode=args.amplitude_mode,
            training=False,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            use_cuda=use_cuda,
        )
        test_loss, test_targets, test_logits, test_indices = evaluate(
            model, test_loader, loss_function, device
        )
        test_probabilities = probabilities_from_logits(test_logits, spec.kind)
        if spec.kind == "multiclass":
            test_metrics = multiclass_metrics(
                test_targets.astype(np.int64), test_probabilities, spec.classes
            )
        else:
            assert thresholds is not None
            test_metrics = multilabel_metrics(
                test_targets.astype(np.int64),
                test_probabilities,
                spec.classes,
                thresholds,
            )
        test_metrics["loss"] = test_loss
        results["test"] = test_metrics
        save_predictions(
            args.output_dir / "test_predictions.csv",
            rows=splits["test"],
            indices=test_indices,
            targets=test_targets,
            probabilities=test_probabilities,
            task_name=args.task,
            thresholds=thresholds,
        )
        save_group_metrics(
            args.output_dir / "test_group_metrics.csv",
            rows=splits["test"],
            indices=test_indices,
            targets=test_targets,
            probabilities=test_probabilities,
            task_name=args.task,
            thresholds=thresholds,
        )
    else:
        print("Smoke test complete; test partition was not evaluated.")

    write_json(args.output_dir / "history.json", history)
    write_json(args.output_dir / "metrics.json", results)
    print(f"Saved outputs to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
