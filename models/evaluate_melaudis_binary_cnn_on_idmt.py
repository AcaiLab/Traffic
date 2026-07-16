from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from torch.utils.data import DataLoader, Dataset

from train_melaudis_binary_cnn import (
    BinaryAudioCNN,
    classification_metrics,
    fit_length,
    normalize_waveform,
)


DEFAULT_METADATA_PATH = Path("data/idmt/metadata/idmt_catalog.csv")
DEFAULT_CHECKPOINT_PATH = Path(
    "artifacts/models/melaudis_binary_cnn/best_state_dict.pt"
)
DEFAULT_TRAINING_METRICS_PATH = Path(
    "artifacts/models/melaudis_binary_cnn/metrics.json"
)
DEFAULT_OUTPUT_DIR = Path(
    "artifacts/evaluation/melaudis_binary_cnn_on_idmt"
)

GROUP_FIELDS = (
    "eusipco_split",
    "microphone_type",
    "location",
    "vehicle_type",
    "weather",
    "speed_limit",
    "direction",
)


def make_event_key(filename: str) -> str:
    """Remove microphone information from an IDMT filename."""
    stem = Path(filename).stem
    is_background = stem.endswith("-BG")

    if is_background:
        stem = stem[:-3]

    parts = stem.split("_")

    if len(parts) < 3:
        return filename

    event_key = "_".join(parts[:-2])

    if is_background:
        event_key += "-BG"

    return event_key


def load_metadata(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)

        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")

        required = {
            "filename",
            "path",
            "vehicle_present",
            "eusipco_split",
            "microphone_type",
            "location",
            "vehicle_type",
            "weather",
            "speed_limit",
            "direction",
        }

        missing = required.difference(reader.fieldnames)

        if missing:
            raise ValueError(
                "Missing required IDMT columns: "
                + ", ".join(sorted(missing))
            )

        rows = list(reader)

    if not rows:
        raise ValueError(f"No rows found in {path}")

    for row in rows:
        if row["vehicle_present"] not in {"0", "1"}:
            raise ValueError(
                "Unexpected vehicle_present value "
                f"{row['vehicle_present']!r} for {row['filename']}"
            )

        row["event_key"] = make_event_key(row["filename"])

    return rows


def stratified_limit(
    rows: list[dict[str, str]],
    limit: int,
    *,
    seed: int,
) -> list[dict[str, str]]:
    if limit <= 0 or limit >= len(rows):
        return rows

    rng = random.Random(seed)
    by_label = {
        label: [row for row in rows if row["vehicle_present"] == label]
        for label in ("0", "1")
    }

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


class IdmtBinaryDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, str]],
        *,
        target_sample_rate: int,
        duration_seconds: float,
    ) -> None:
        self.rows = rows
        self.target_sample_rate = target_sample_rate
        self.target_samples = round(
            target_sample_rate * duration_seconds
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        row = self.rows[index]
        path = Path(row["path"])

        audio, sample_rate = sf.read(
            path,
            dtype="float32",
            always_2d=True,
        )

        if audio.shape[0] == 0:
            raise ValueError(f"No audio samples in {path}")

        if not np.isfinite(audio).all():
            raise ValueError(f"Non-finite audio samples in {path}")

        waveform = torch.from_numpy(
            audio.mean(axis=1).copy()
        )

        if sample_rate != self.target_sample_rate:
            waveform = torchaudio.functional.resample(
                waveform,
                orig_freq=sample_rate,
                new_freq=self.target_sample_rate,
            )

        waveform = fit_length(
            waveform,
            self.target_samples,
            training=False,
        )
        waveform = normalize_waveform(waveform)

        label = torch.tensor(
            float(row["vehicle_present"]),
            dtype=torch.float32,
        )

        return waveform.unsqueeze(0), label, index


def evaluate_model(
    model: BinaryAudioCNN,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    labels_all: list[np.ndarray] = []
    probabilities_all: list[np.ndarray] = []
    indices_all: list[np.ndarray] = []

    with torch.inference_mode():
        for batch_index, (waveforms, labels, indices) in enumerate(
            loader,
            start=1,
        ):
            waveforms = waveforms.to(
                device,
                non_blocking=True,
            )

            logits = model(waveforms)
            probabilities = torch.sigmoid(logits)

            labels_all.append(labels.numpy())
            probabilities_all.append(
                probabilities.cpu().numpy()
            )
            indices_all.append(indices.numpy())

            if batch_index % 50 == 0:
                processed = min(
                    batch_index * loader.batch_size,
                    len(loader.dataset),
                )
                print(
                    f"Evaluated {processed}/{len(loader.dataset)} recordings",
                    flush=True,
                )

    return (
        np.concatenate(labels_all),
        np.concatenate(probabilities_all),
        np.concatenate(indices_all),
    )


def safe_number(value: object) -> object:
    if isinstance(value, (np.floating, float)):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None

    if isinstance(value, np.integer):
        return int(value)

    return value


def safe_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, object]:
    metrics = classification_metrics(
        labels,
        probabilities,
        threshold,
    )

    return {
        key: safe_number(value)
        for key, value in metrics.items()
    }


def subset_metrics(
    rows: list[dict[str, str]],
    labels: np.ndarray,
    probabilities: np.ndarray,
    *,
    threshold: float,
) -> dict[str, dict[str, object]]:
    split_values = {
        "all": None,
        "eusipco_train": "train",
        "eusipco_test": "test",
        "eusipco_missing": "",
    }

    results: dict[str, dict[str, object]] = {}

    for name, split_value in split_values.items():
        if split_value is None:
            mask = np.ones(len(rows), dtype=bool)
        else:
            mask = np.array(
                [row["eusipco_split"] == split_value for row in rows],
                dtype=bool,
            )

        if not mask.any():
            continue

        metrics = safe_metrics(
            labels[mask],
            probabilities[mask],
            threshold,
        )
        metrics["recordings"] = int(mask.sum())
        metrics["positives"] = int(labels[mask].sum())
        metrics["negatives"] = int(
            mask.sum() - labels[mask].sum()
        )
        results[name] = metrics

    return results


def group_metrics_rows(
    rows: list[dict[str, str]],
    labels: np.ndarray,
    probabilities: np.ndarray,
    *,
    threshold: float,
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []

    for field in GROUP_FIELDS:
        groups: dict[str, list[int]] = defaultdict(list)

        for index, row in enumerate(rows):
            value = row[field] or "<missing>"
            groups[value].append(index)

        for value, indices in sorted(groups.items()):
            index_array = np.array(indices, dtype=np.int64)
            group_labels = labels[index_array]
            group_probabilities = probabilities[index_array]
            metrics = safe_metrics(
                group_labels,
                group_probabilities,
                threshold,
            )

            output.append(
                {
                    "group_field": field,
                    "group_value": value,
                    "recordings": len(indices),
                    "positives": int(group_labels.sum()),
                    "negatives": int(
                        len(indices) - group_labels.sum()
                    ),
                    **metrics,
                }
            )

    return output


def aggregate_events(
    rows: list[dict[str, str]],
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> tuple[list[dict[str, str]], np.ndarray, np.ndarray]:
    groups: dict[str, list[int]] = defaultdict(list)

    for index, row in enumerate(rows):
        groups[row["event_key"]].append(index)

    event_rows: list[dict[str, str]] = []
    event_labels: list[int] = []
    event_probabilities: list[float] = []

    for event_key, indices in sorted(groups.items()):
        index_array = np.array(indices, dtype=np.int64)
        labels_for_event = labels[index_array].astype(np.int64)
        unique_labels = np.unique(labels_for_event)

        if unique_labels.size != 1:
            raise ValueError(
                f"Conflicting labels within event {event_key}: "
                f"{unique_labels.tolist()}"
            )

        # The official EUSIPCO lists may name only one microphone
        # recording from a paired acoustic event. Treat a blank split on the
        # paired microphone as missing metadata, not as a conflict. Genuine
        # train/test disagreement within one event remains an error.
        nonempty_split_values = {
            rows[index]["eusipco_split"]
            for index in indices
            if rows[index]["eusipco_split"]
        }

        if len(nonempty_split_values) > 1:
            raise ValueError(
                f"Conflicting non-empty EUSIPCO splits within event "
                f"{event_key}: {sorted(nonempty_split_values)}"
            )

        event_split = (
            next(iter(nonempty_split_values))
            if nonempty_split_values
            else ""
        )

        representative = dict(rows[indices[0]])
        representative["eusipco_split"] = event_split
        representative["paired_recordings"] = str(len(indices))

        event_rows.append(representative)
        event_labels.append(int(unique_labels[0]))
        event_probabilities.append(
            float(probabilities[index_array].mean())
        )

    return (
        event_rows,
        np.array(event_labels, dtype=np.int64),
        np.array(event_probabilities, dtype=np.float64),
    )


def save_recording_predictions(
    path: Path,
    *,
    rows: list[dict[str, str]],
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> None:
    fieldnames = [
        "filename",
        "path",
        "event_key",
        "eusipco_split",
        "microphone_type",
        "location",
        "vehicle_type",
        "weather",
        "speed_limit",
        "direction",
        "target",
        "probability",
        "prediction",
        "correct",
    ]

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()

        for row, label, probability in zip(
            rows,
            labels,
            probabilities,
            strict=True,
        ):
            prediction = int(probability >= threshold)
            target = int(label)

            writer.writerow(
                {
                    "filename": row["filename"],
                    "path": row["path"],
                    "event_key": row["event_key"],
                    "eusipco_split": row["eusipco_split"],
                    "microphone_type": row["microphone_type"],
                    "location": row["location"],
                    "vehicle_type": row["vehicle_type"],
                    "weather": row["weather"],
                    "speed_limit": row["speed_limit"],
                    "direction": row["direction"],
                    "target": target,
                    "probability": f"{float(probability):.8f}",
                    "prediction": prediction,
                    "correct": int(prediction == target),
                }
            )


def save_event_predictions(
    path: Path,
    *,
    rows: list[dict[str, str]],
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> None:
    fieldnames = [
        "event_key",
        "paired_recordings",
        "eusipco_split",
        "location",
        "vehicle_type",
        "weather",
        "speed_limit",
        "direction",
        "target",
        "mean_probability",
        "prediction",
        "correct",
    ]

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()

        for row, label, probability in zip(
            rows,
            labels,
            probabilities,
            strict=True,
        ):
            prediction = int(probability >= threshold)
            target = int(label)

            writer.writerow(
                {
                    "event_key": row["event_key"],
                    "paired_recordings": row["paired_recordings"],
                    "eusipco_split": row["eusipco_split"],
                    "location": row["location"],
                    "vehicle_type": row["vehicle_type"],
                    "weather": row["weather"],
                    "speed_limit": row["speed_limit"],
                    "direction": row["direction"],
                    "target": target,
                    "mean_probability": f"{float(probability):.8f}",
                    "prediction": prediction,
                    "correct": int(prediction == target),
                }
            )


def print_metrics(title: str, metrics: dict[str, object]) -> None:
    print(f"\n{title}")

    for label, key in (
        ("recordings", "recordings"),
        ("threshold", "threshold"),
        ("accuracy", "accuracy"),
        ("balanced accuracy", "balanced_accuracy"),
        ("precision", "precision"),
        ("recall", "recall"),
        ("specificity", "specificity"),
        ("F1", "f1"),
        ("ROC-AUC", "roc_auc"),
    ):
        value = metrics.get(key)

        if value is None:
            text = "N/A"
        elif key == "recordings":
            text = str(value)
        else:
            text = f"{float(value):.4f}"

        print(f"  {label:18s}: {text}")

    print(
        "  confusion         : "
        f"TP={metrics['true_positive']} "
        f"TN={metrics['true_negative']} "
        f"FP={metrics['false_positive']} "
        f"FN={metrics['false_negative']}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the frozen MELAUDIS binary CNN zero-shot on "
            "IDMT Traffic without threshold tuning or retraining."
        )
    )

    parser.add_argument(
        "--metadata",
        type=Path,
        default=DEFAULT_METADATA_PATH,
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT_PATH,
    )
    parser.add_argument(
        "--training-metrics",
        type=Path,
        default=DEFAULT_TRAINING_METRICS_PATH,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    training_metrics = json.loads(
        args.training_metrics.read_text(encoding="utf-8")
    )

    threshold = float(training_metrics["selected_threshold"])
    sample_rate = int(training_metrics["sample_rate"])
    duration_seconds = float(
        training_metrics["duration_seconds"]
    )
    n_mels = int(training_metrics["n_mels"])

    rows = load_metadata(args.metadata)
    rows = stratified_limit(rows, args.limit, seed=args.seed)

    use_cuda = torch.cuda.is_available() and not args.cpu
    device = torch.device("cuda" if use_cuda else "cpu")

    print("Device:", device)
    if use_cuda:
        print("GPU:", torch.cuda.get_device_name(0))

    print("IDMT recordings:", len(rows))
    print("Fixed MELAUDIS threshold:", threshold)
    print(
        "No IDMT labels are used for training or threshold selection."
    )

    dataset = IdmtBinaryDataset(
        rows,
        target_sample_rate=sample_rate,
        duration_seconds=duration_seconds,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=use_cuda,
        persistent_workers=args.num_workers > 0,
    )

    model = BinaryAudioCNN(sample_rate, n_mels).to(device)
    model.load_state_dict(
        torch.load(
            args.checkpoint,
            map_location=device,
            weights_only=True,
        )
    )

    labels, probabilities, indices = evaluate_model(
        model,
        loader,
        device,
    )

    order = np.argsort(indices)
    labels = labels[order]
    probabilities = probabilities[order]

    recording_subsets = subset_metrics(
        rows,
        labels,
        probabilities,
        threshold=threshold,
    )

    event_rows, event_labels, event_probabilities = aggregate_events(
        rows,
        labels,
        probabilities,
    )

    event_subsets = subset_metrics(
        event_rows,
        event_labels,
        event_probabilities,
        threshold=threshold,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    save_recording_predictions(
        args.output_dir / "recording_predictions.csv",
        rows=rows,
        labels=labels,
        probabilities=probabilities,
        threshold=threshold,
    )

    save_event_predictions(
        args.output_dir / "event_predictions.csv",
        rows=event_rows,
        labels=event_labels,
        probabilities=event_probabilities,
        threshold=threshold,
    )

    group_rows = group_metrics_rows(
        rows,
        labels,
        probabilities,
        threshold=threshold,
    )

    with (
        args.output_dir / "recording_group_metrics.csv"
    ).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(group_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(group_rows)

    results = {
        "evaluation_type": "zero_shot_cross_dataset",
        "source_training_dataset": "MELAUDIS",
        "target_evaluation_dataset": "IDMT Traffic",
        "checkpoint": str(args.checkpoint),
        "metadata": str(args.metadata),
        "device": str(device),
        "gpu": (
            torch.cuda.get_device_name(0)
            if use_cuda
            else None
        ),
        "sample_rate": sample_rate,
        "duration_seconds": duration_seconds,
        "n_mels": n_mels,
        "fixed_threshold_from_melaudis_validation": threshold,
        "recording_level": recording_subsets,
        "event_level_mean_across_microphones": event_subsets,
        "recordings_evaluated": len(rows),
        "acoustic_events_evaluated": len(event_rows),
        "limit": args.limit,
    }

    (args.output_dir / "metrics.json").write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    if "eusipco_test" in recording_subsets:
        print_metrics(
            "IDMT official test — recording level",
            recording_subsets["eusipco_test"],
        )

    if "eusipco_test" in event_subsets:
        print_metrics(
            "IDMT official test — event level (paired microphones averaged)",
            event_subsets["eusipco_test"],
        )

    print_metrics(
        "IDMT all recordings — recording level",
        recording_subsets["all"],
    )

    print_metrics(
        "IDMT all acoustic events — event level",
        event_subsets["all"],
    )

    print(f"\nSaved outputs to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
