from __future__ import annotations

import argparse
import csv
import json
import math
import random
import wave
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchaudio
from torch.utils.data import DataLoader, Dataset


DEFAULT_METADATA_PATH = Path("data/metadata/melaudis_recording_splits.csv")
DEFAULT_DATA_ROOT = Path("data/extracted")
DEFAULT_OUTPUT_DIR = Path("artifacts/models/melaudis_binary_cnn")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_metadata(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")

        required = {
            "filename",
            "relpath",
            "path",
            "vehicle_present",
            "recording_group",
            "recording_split",
        }
        missing = required.difference(reader.fieldnames)
        if missing:
            raise ValueError(
                "Missing required columns: " + ", ".join(sorted(missing))
            )

        rows = [row for row in reader if row["vehicle_present"] in {"0", "1"}]

    if not rows:
        raise ValueError(f"No binary-labeled rows found in {path}")
    return rows


def resolve_audio_path(row: dict[str, str], data_root: Path) -> Path:
    candidates: list[Path] = []
    if row.get("path", "").strip():
        candidates.append(Path(row["path"].strip()))
    if row.get("relpath", "").strip():
        candidates.append(data_root / Path(row["relpath"].strip()))

    for candidate in candidates:
        if candidate.exists():
            return candidate

    if candidates:
        return candidates[0]
    raise ValueError(f"No usable path for {row.get('filename', '<unknown>')}")


def load_pcm16_wave(path: Path) -> tuple[torch.Tensor, int]:
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        sample_rate = handle.getframerate()
        sample_width = handle.getsampwidth()
        frame_count = handle.getnframes()
        compression = handle.getcomptype()
        payload = handle.readframes(frame_count)

    if compression != "NONE":
        raise ValueError(f"Compressed WAV is unsupported: {path}")
    if sample_width != 2:
        raise ValueError(f"Expected 16-bit PCM, got {sample_width} bytes: {path}")
    if channels < 1:
        raise ValueError(f"Invalid channel count {channels}: {path}")

    audio = np.frombuffer(payload, dtype="<i2").astype(np.float32)
    if audio.size % channels != 0:
        raise ValueError(f"PCM payload does not align to channels: {path}")

    mono = audio.reshape(-1, channels).mean(axis=1) / 32768.0
    return torch.from_numpy(mono.copy()), sample_rate


def normalize_waveform(waveform: torch.Tensor) -> torch.Tensor:
    waveform = waveform - waveform.mean()
    rms = waveform.square().mean().sqrt()
    if rms > 1e-5:
        waveform = waveform * (0.1 / rms)
    return waveform.clamp(-1.0, 1.0)


def fit_length(
    waveform: torch.Tensor,
    target_samples: int,
    *,
    training: bool,
) -> torch.Tensor:
    length = waveform.numel()

    if length < target_samples:
        missing = target_samples - length
        left = random.randint(0, missing) if training else missing // 2
        return nn.functional.pad(waveform, (left, missing - left))

    if length > target_samples:
        extra = length - target_samples
        start = random.randint(0, extra) if training else extra // 2
        return waveform[start : start + target_samples]

    return waveform


class MelaudisBinaryDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, str]],
        *,
        data_root: Path,
        target_sample_rate: int,
        duration_seconds: float,
        training: bool,
    ) -> None:
        self.rows = rows
        self.data_root = data_root
        self.target_sample_rate = target_sample_rate
        self.target_samples = round(target_sample_rate * duration_seconds)
        self.training = training

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        row = self.rows[index]
        path = resolve_audio_path(row, self.data_root)
        waveform, sample_rate = load_pcm16_wave(path)

        if sample_rate != self.target_sample_rate:
            waveform = torchaudio.functional.resample(
                waveform,
                orig_freq=sample_rate,
                new_freq=self.target_sample_rate,
            )

        waveform = fit_length(
            waveform,
            self.target_samples,
            training=self.training,
        )
        waveform = normalize_waveform(waveform)

        if self.training:
            max_shift = round(0.1 * self.target_sample_rate)
            waveform = torch.roll(
                waveform,
                shifts=random.randint(-max_shift, max_shift),
            )

        label = torch.tensor(float(row["vehicle_present"]), dtype=torch.float32)
        return waveform.unsqueeze(0), label, index


class LogMelFrontend(nn.Module):
    def __init__(self, sample_rate: int, n_mels: int) -> None:
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=1024,
            win_length=400,
            hop_length=160,
            f_min=50.0,
            f_max=sample_rate / 2,
            n_mels=n_mels,
            power=2.0,
        )
        self.to_db = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=80.0)
        self.frequency_mask = torchaudio.transforms.FrequencyMasking(
            freq_mask_param=8,
            iid_masks=True,
        )
        self.time_mask = torchaudio.transforms.TimeMasking(
            time_mask_param=20,
            iid_masks=True,
        )

    def forward(self, waveform: torch.Tensor, *, augment: bool) -> torch.Tensor:
        features = self.to_db(self.mel(waveform))
        mean = features.mean(dim=(-2, -1), keepdim=True)
        std = features.std(dim=(-2, -1), keepdim=True).clamp_min(1e-5)
        features = (features - mean) / std

        if augment:
            features = self.frequency_mask(features)
            features = self.time_mask(features)

        return features


class BinaryAudioCNN(nn.Module):
    def __init__(self, sample_rate: int, n_mels: int) -> None:
        super().__init__()
        self.frontend = LogMelFrontend(sample_rate, n_mels)
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(128, 1),
        )

    def forward(self, waveform: torch.Tensor, *, augment: bool = False) -> torch.Tensor:
        features = self.frontend(waveform, augment=augment)
        return self.classifier(self.encoder(features)).squeeze(1)


def split_rows(
    rows: list[dict[str, str]],
) -> dict[str, list[dict[str, str]]]:
    splits = {"train": [], "val": [], "test": []}
    for row in rows:
        split = row["recording_split"]
        if split not in splits:
            raise ValueError(f"Unexpected recording_split={split!r}")
        splits[split].append(row)

    for split, values in splits.items():
        if not values:
            raise ValueError(f"No rows found for split {split}")
    return splits


def stratified_limit(
    rows: list[dict[str, str]],
    limit: int,
    *,
    seed: int,
) -> list[dict[str, str]]:
    if limit <= 0 or limit >= len(rows):
        return rows

    by_label = {
        label: [row for row in rows if row["vehicle_present"] == label]
        for label in ("0", "1")
    }
    rng = random.Random(seed)
    for values in by_label.values():
        rng.shuffle(values)

    negative_limit = min(len(by_label["0"]), limit // 2)
    positive_limit = min(len(by_label["1"]), limit - negative_limit)
    selected = (
        by_label["0"][:negative_limit]
        + by_label["1"][:positive_limit]
    )

    if len(selected) < limit:
        selected_ids = {id(row) for row in selected}
        remaining = [row for row in rows if id(row) not in selected_ids]
        rng.shuffle(remaining)
        selected.extend(remaining[: limit - len(selected)])

    rng.shuffle(selected)
    return selected


def make_loader(
    rows: list[dict[str, str]],
    *,
    data_root: Path,
    sample_rate: int,
    duration_seconds: float,
    training: bool,
    batch_size: int,
    num_workers: int,
    use_cuda: bool,
) -> tuple[MelaudisBinaryDataset, DataLoader]:
    dataset = MelaudisBinaryDataset(
        rows,
        data_root=data_root,
        target_sample_rate=sample_rate,
        duration_seconds=duration_seconds,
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


def binary_roc_auc(labels: np.ndarray, probabilities: np.ndarray) -> float:
    labels = labels.astype(np.int64)
    positives = int(labels.sum())
    negatives = int(labels.size - positives)
    if positives == 0 or negatives == 0:
        return float("nan")

    order = np.argsort(probabilities)
    sorted_probabilities = probabilities[order]
    ranks = np.empty(labels.size, dtype=np.float64)
    start = 0

    while start < labels.size:
        end = start + 1
        while (
            end < labels.size
            and sorted_probabilities[end] == sorted_probabilities[start]
        ):
            end += 1
        ranks[order[start:end]] = ((start + 1) + end) / 2.0
        start = end

    positive_rank_sum = ranks[labels == 1].sum()
    return float(
        (
            positive_rank_sum
            - positives * (positives + 1) / 2
        )
        / (positives * negatives)
    )


def classification_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    predictions = (probabilities >= threshold).astype(np.int64)
    labels = labels.astype(np.int64)

    tp = int(((predictions == 1) & (labels == 1)).sum())
    tn = int(((predictions == 0) & (labels == 0)).sum())
    fp = int(((predictions == 1) & (labels == 0)).sum())
    fn = int(((predictions == 0) & (labels == 1)).sum())

    recall = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    precision = tp / max(tp + fp, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)

    return {
        "threshold": float(threshold),
        "accuracy": float((tp + tn) / max(labels.size, 1)),
        "balanced_accuracy": float((recall + specificity) / 2),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
        "roc_auc": binary_roc_auc(labels, probabilities),
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
    }


def choose_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> tuple[float, dict[str, float | int]]:
    best_threshold = 0.5
    best_metrics = classification_metrics(labels, probabilities, best_threshold)
    best_key = (
        float(best_metrics["balanced_accuracy"]),
        float(best_metrics["f1"]),
        -abs(best_threshold - 0.5),
    )

    for threshold in np.linspace(0.01, 0.99, 99):
        metrics = classification_metrics(labels, probabilities, float(threshold))
        key = (
            float(metrics["balanced_accuracy"]),
            float(metrics["f1"]),
            -abs(float(threshold) - 0.5),
        )
        if key > best_key:
            best_key = key
            best_threshold = float(threshold)
            best_metrics = metrics

    return best_threshold, best_metrics


def run_training_epoch(
    model: BinaryAudioCNN,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_function: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_examples = 0

    for waveforms, labels, _ in loader:
        waveforms = waveforms.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(waveforms, augment=True)
        loss = loss_function(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss += float(loss.item()) * labels.size(0)
        total_examples += labels.size(0)

    return total_loss / max(total_examples, 1)


@torch.no_grad()
def evaluate(
    model: BinaryAudioCNN,
    loader: DataLoader,
    loss_function: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total_examples = 0
    labels_all: list[np.ndarray] = []
    probabilities_all: list[np.ndarray] = []
    indices_all: list[np.ndarray] = []

    for waveforms, labels, indices in loader:
        waveforms = waveforms.to(device, non_blocking=True)
        labels_device = labels.to(device, non_blocking=True)

        logits = model(waveforms)
        loss = loss_function(logits, labels_device)
        probabilities = torch.sigmoid(logits)

        total_loss += float(loss.item()) * labels.size(0)
        total_examples += labels.size(0)
        labels_all.append(labels.numpy())
        probabilities_all.append(probabilities.cpu().numpy())
        indices_all.append(indices.numpy())

    return (
        total_loss / max(total_examples, 1),
        np.concatenate(labels_all),
        np.concatenate(probabilities_all),
        np.concatenate(indices_all),
    )


def save_predictions(
    path: Path,
    *,
    rows: list[dict[str, str]],
    indices: np.ndarray,
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "filename",
        "relpath",
        "recording_group",
        "recording_split",
        "target",
        "probability",
        "prediction",
        "correct",
    ]

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()

        for index, label, probability in zip(
            indices,
            labels,
            probabilities,
            strict=True,
        ):
            row = rows[int(index)]
            prediction = int(probability >= threshold)
            target = int(label)
            writer.writerow(
                {
                    "filename": row["filename"],
                    "relpath": row["relpath"],
                    "recording_group": row["recording_group"],
                    "recording_split": row["recording_split"],
                    "target": target,
                    "probability": f"{float(probability):.8f}",
                    "prediction": prediction,
                    "correct": int(prediction == target),
                }
            )


def print_metrics(title: str, metrics: dict[str, float | int]) -> None:
    print(f"\n{title}")
    for label, key in (
        ("threshold", "threshold"),
        ("accuracy", "accuracy"),
        ("balanced accuracy", "balanced_accuracy"),
        ("precision", "precision"),
        ("recall", "recall"),
        ("specificity", "specificity"),
        ("F1", "f1"),
        ("ROC-AUC", "roc_auc"),
    ):
        print(f"  {label:18s}: {float(metrics[key]):.4f}")

    print(
        "  confusion         : "
        f"TP={metrics['true_positive']} "
        f"TN={metrics['true_negative']} "
        f"FP={metrics['false_positive']} "
        f"FN={metrics['false_negative']}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train a recording-safe MELAUDIS binary vehicle CNN."
    )
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--sample-rate", type=int, default=16_000)
    parser.add_argument("--duration-seconds", type=float, default=2.0)
    parser.add_argument("--n-mels", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--early-stopping-patience", type=int, default=4)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Train on a small subset for one epoch and skip test evaluation.",
    )
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1")

    set_seed(args.seed)
    use_cuda = torch.cuda.is_available() and not args.cpu
    device = torch.device("cuda" if use_cuda else "cpu")

    print("Device:", device)
    if use_cuda:
        print("GPU:", torch.cuda.get_device_name(0))

    splits = split_rows(load_metadata(args.metadata))

    if args.smoke_test:
        splits["train"] = stratified_limit(splits["train"], 256, seed=args.seed)
        splits["val"] = stratified_limit(splits["val"], 128, seed=args.seed + 1)
        args.epochs = 1

    for split in ("train", "val", "test"):
        counts = Counter(row["vehicle_present"] for row in splits[split])
        print(
            f"{split}: {len(splits[split])} rows "
            f"(background={counts['0']}, vehicle={counts['1']})"
        )

    train_dataset, train_loader = make_loader(
        splits["train"],
        data_root=args.data_root,
        sample_rate=args.sample_rate,
        duration_seconds=args.duration_seconds,
        training=True,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_cuda=use_cuda,
    )
    _, val_loader = make_loader(
        splits["val"],
        data_root=args.data_root,
        sample_rate=args.sample_rate,
        duration_seconds=args.duration_seconds,
        training=False,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_cuda=use_cuda,
    )

    train_counts = Counter(row["vehicle_present"] for row in splits["train"])
    if not train_counts["0"] or not train_counts["1"]:
        raise ValueError("Training data must contain both classes.")

    pos_weight = torch.tensor(
        [train_counts["0"] / train_counts["1"]],
        dtype=torch.float32,
        device=device,
    )

    model = BinaryAudioCNN(args.sample_rate, args.n_mels).to(device)
    loss_function = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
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
    best_auc = -math.inf
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        train_loss = run_training_epoch(
            model,
            train_loader,
            optimizer,
            loss_function,
            device,
        )
        val_loss, val_labels, val_probabilities, _ = evaluate(
            model,
            val_loader,
            loss_function,
            device,
        )

        val_auc = binary_roc_auc(val_labels, val_probabilities)
        metrics_at_half = classification_metrics(
            val_labels,
            val_probabilities,
            0.5,
        )
        scheduler.step(val_auc)
        learning_rate = optimizer.param_groups[0]["lr"]

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_roc_auc": val_auc,
                "val_balanced_accuracy_at_0_5": metrics_at_half[
                    "balanced_accuracy"
                ],
                "learning_rate": learning_rate,
            }
        )

        print(
            f"Epoch {epoch:02d}/{args.epochs}: "
            f"train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} "
            f"val_auc={val_auc:.4f} "
            f"val_bal_acc@0.5="
            f"{float(metrics_at_half['balanced_accuracy']):.4f} "
            f"lr={learning_rate:.2e}"
        )

        if val_auc > best_auc + 1e-5:
            best_auc = val_auc
            epochs_without_improvement = 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= args.early_stopping_patience:
            print(f"Early stopping after {epoch} epochs.")
            break

    model.load_state_dict(
        torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True,
        )
    )

    val_loss, val_labels, val_probabilities, val_indices = evaluate(
        model,
        val_loader,
        loss_function,
        device,
    )
    threshold, val_metrics = choose_threshold(val_labels, val_probabilities)
    val_metrics["loss"] = val_loss
    print_metrics("Validation metrics at selected threshold", val_metrics)

    save_predictions(
        args.output_dir / "val_predictions.csv",
        rows=splits["val"],
        indices=val_indices,
        labels=val_labels,
        probabilities=val_probabilities,
        threshold=threshold,
    )

    results: dict[str, object] = {
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if use_cuda else None,
        "metadata": str(args.metadata),
        "sample_rate": args.sample_rate,
        "duration_seconds": args.duration_seconds,
        "n_mels": args.n_mels,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "train_rows": len(train_dataset),
        "val_rows": len(splits["val"]),
        "test_rows": len(splits["test"]),
        "positive_weight": float(pos_weight.item()),
        "best_validation_roc_auc": best_auc,
        "selected_threshold": threshold,
        "validation": val_metrics,
        "smoke_test": args.smoke_test,
    }

    if not args.smoke_test:
        _, test_loader = make_loader(
            splits["test"],
            data_root=args.data_root,
            sample_rate=args.sample_rate,
            duration_seconds=args.duration_seconds,
            training=False,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            use_cuda=use_cuda,
        )
        test_loss, test_labels, test_probabilities, test_indices = evaluate(
            model,
            test_loader,
            loss_function,
            device,
        )
        test_metrics = classification_metrics(
            test_labels,
            test_probabilities,
            threshold,
        )
        test_metrics["loss"] = test_loss
        results["test"] = test_metrics
        print_metrics(
            "Test metrics using validation-selected threshold",
            test_metrics,
        )
        save_predictions(
            args.output_dir / "test_predictions.csv",
            rows=splits["test"],
            indices=test_indices,
            labels=test_labels,
            probabilities=test_probabilities,
            threshold=threshold,
        )
    else:
        print("\nSmoke test complete. The test partition was not evaluated.")

    (args.output_dir / "history.json").write_text(
        json.dumps(history, indent=2),
        encoding="utf-8",
    )
    (args.output_dir / "metrics.json").write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved outputs to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
