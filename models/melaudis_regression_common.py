from __future__ import annotations

import csv
import json
import math
import random
import wave
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torchaudio


DEFAULT_METADATA_PATH = Path(
    "data/metadata/"
    "melaudis_recording_splits_deduplicated_original_assignment.csv"
)
DEFAULT_DATA_ROOT = Path("data/extracted")

COUNT_LABEL_TO_TARGET = {
    "BG": 0.0,
    "1V": 1.0,
    "2V": 2.0,
    "3V": 3.0,
}
COUNT_NAMES = ("0_BG", "1V", "2V", "3V")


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
            "count_label",
            "recording_group",
            "recording_split",
        }
        missing = required.difference(reader.fieldnames)
        if missing:
            raise ValueError(
                "Missing required columns: " + ", ".join(sorted(missing))
            )

        rows: list[dict[str, str]] = []
        for source_row in reader:
            label = source_row["count_label"].strip()
            if label not in COUNT_LABEL_TO_TARGET:
                continue
            row = dict(source_row)
            row["count_target"] = str(COUNT_LABEL_TO_TARGET[label])
            rows.append(row)

    if not rows:
        raise ValueError(f"No usable count-labeled rows found in {path}")
    return rows


def split_rows(
    rows: list[dict[str, str]],
) -> dict[str, list[dict[str, str]]]:
    splits = {"train": [], "val": [], "test": []}
    for row in rows:
        split = row["recording_split"].strip()
        if split not in splits:
            raise ValueError(f"Unexpected recording_split={split!r}")
        splits[split].append(row)

    for split, values in splits.items():
        if not values:
            raise ValueError(f"No rows found for split {split}")
    return splits


def count_distribution(rows: list[dict[str, str]]) -> dict[str, int]:
    counts = Counter(int(float(row["count_target"])) for row in rows)
    return {str(count): counts[count] for count in range(4)}


def resolve_audio_path(row: dict[str, str], data_root: Path) -> Path:
    candidates: list[Path] = []
    stored_path = row.get("path", "").strip()
    if stored_path:
        candidates.append(Path(stored_path))
    relpath = row.get("relpath", "").strip()
    if relpath:
        candidates.append(data_root / Path(relpath))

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
        raise ValueError(
            f"Expected 16-bit PCM, got {sample_width} bytes: {path}"
        )
    if channels < 1:
        raise ValueError(f"Invalid channel count {channels}: {path}")

    audio = np.frombuffer(payload, dtype="<i2").astype(np.float32)
    if audio.size % channels != 0:
        raise ValueError(f"PCM payload does not align to channels: {path}")
    mono = audio.reshape(-1, channels).mean(axis=1) / 32768.0
    return torch.from_numpy(mono.copy()), sample_rate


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


def apply_amplitude_mode(
    waveform: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    if mode not in {"rms", "center_only", "none"}:
        raise ValueError(f"Unsupported amplitude mode: {mode}")

    if mode in {"rms", "center_only"}:
        waveform = waveform - waveform.mean()

    if mode == "rms":
        rms = waveform.square().mean().sqrt()
        if rms > 1e-5:
            waveform = waveform * (0.1 / rms)

    return waveform.clamp(-1.0, 1.0)


def average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    sorted_values = values[order]
    ranks = np.empty(values.size, dtype=np.float64)
    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = ((start + 1) + end) / 2.0
        start = end
    return ranks


def spearman_correlation(
    targets: np.ndarray,
    predictions: np.ndarray,
) -> float | None:
    target_ranks = average_ranks(targets)
    prediction_ranks = average_ranks(predictions)
    if target_ranks.std() == 0 or prediction_ranks.std() == 0:
        return None
    value = float(np.corrcoef(target_ranks, prediction_ranks)[0, 1])
    return value if math.isfinite(value) else None


def regression_metrics(
    targets: np.ndarray,
    predictions_raw: np.ndarray,
) -> dict[str, Any]:
    targets = np.asarray(targets, dtype=np.float64).reshape(-1)
    predictions_raw = np.asarray(predictions_raw, dtype=np.float64).reshape(-1)
    if targets.shape != predictions_raw.shape:
        raise ValueError(
            f"Shape mismatch: targets={targets.shape}, "
            f"predictions={predictions_raw.shape}"
        )
    if targets.size == 0:
        raise ValueError("Cannot evaluate an empty prediction array")

    predictions_clipped = np.clip(predictions_raw, 0.0, 3.0)
    errors_raw = predictions_raw - targets
    errors_clipped = predictions_clipped - targets
    target_int = targets.astype(np.int64)
    rounded = np.clip(np.rint(predictions_clipped), 0, 3).astype(np.int64)

    confusion = np.zeros((4, 4), dtype=np.int64)
    for target, prediction in zip(target_int, rounded, strict=True):
        confusion[target, prediction] += 1

    total_sum_squares = float(((targets - targets.mean()) ** 2).sum())
    residual_sum_squares = float((errors_clipped**2).sum())
    r_squared = (
        1.0 - residual_sum_squares / total_sum_squares
        if total_sum_squares > 0
        else None
    )

    per_count: dict[str, dict[str, Any]] = {}
    available_count_maes: list[float] = []
    for count in range(4):
        mask = target_int == count
        support = int(mask.sum())
        if support:
            count_errors = errors_clipped[mask]
            count_mae = float(np.abs(count_errors).mean())
            count_rmse = float(np.sqrt((count_errors**2).mean()))
            rounded_accuracy = float((rounded[mask] == count).mean())
            mean_prediction = float(predictions_clipped[mask].mean())
            available_count_maes.append(count_mae)
        else:
            count_mae = None
            count_rmse = None
            rounded_accuracy = None
            mean_prediction = None

        per_count[str(count)] = {
            "label": COUNT_NAMES[count],
            "support": support,
            "mae": count_mae,
            "rmse": count_rmse,
            "rounded_accuracy": rounded_accuracy,
            "mean_prediction": mean_prediction,
        }

    return {
        "examples": int(targets.size),
        "raw_mae": float(np.abs(errors_raw).mean()),
        "raw_rmse": float(np.sqrt((errors_raw**2).mean())),
        "clipped_mae": float(np.abs(errors_clipped).mean()),
        "clipped_rmse": float(np.sqrt((errors_clipped**2).mean())),
        "r_squared": r_squared,
        "spearman_correlation": spearman_correlation(
            targets, predictions_clipped
        ),
        "rounded_accuracy": float((rounded == target_int).mean()),
        "rounded_within_one_accuracy": float(
            (np.abs(rounded - target_int) <= 1).mean()
        ),
        "macro_per_count_mae": float(np.mean(available_count_maes)),
        "target_mean": float(targets.mean()),
        "prediction_mean_raw": float(predictions_raw.mean()),
        "prediction_mean_clipped": float(predictions_clipped.mean()),
        "prediction_min_raw": float(predictions_raw.min()),
        "prediction_max_raw": float(predictions_raw.max()),
        "confusion_matrix_rounded": confusion.tolist(),
        "per_count": per_count,
    }


def constant_baselines(
    train_rows: list[dict[str, str]],
    evaluation_rows: list[dict[str, str]],
) -> dict[str, Any]:
    train_targets = np.array(
        [float(row["count_target"]) for row in train_rows],
        dtype=np.float64,
    )
    evaluation_targets = np.array(
        [float(row["count_target"]) for row in evaluation_rows],
        dtype=np.float64,
    )

    values = {
        "training_mean_predictor": float(train_targets.mean()),
        "training_median_predictor": float(np.median(train_targets)),
        "always_zero_predictor": 0.0,
        "always_one_predictor": 1.0,
    }
    return {
        name: {
            "constant": value,
            "metrics": regression_metrics(
                evaluation_targets,
                np.full_like(evaluation_targets, value),
            ),
        }
        for name, value in values.items()
    }


def save_predictions(
    path: Path,
    *,
    rows: list[dict[str, str]],
    indices: np.ndarray,
    targets: np.ndarray,
    predictions_raw: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "filename",
        "relpath",
        "recording_group",
        "recording_split",
        "count_label",
        "target_count",
        "prediction_raw",
        "prediction_clipped",
        "prediction_rounded",
        "absolute_error_clipped",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, target, prediction_raw in zip(
            indices, targets, predictions_raw, strict=True
        ):
            row = rows[int(index)]
            clipped = float(np.clip(prediction_raw, 0.0, 3.0))
            rounded = int(np.clip(np.rint(clipped), 0, 3))
            writer.writerow(
                {
                    "filename": row["filename"],
                    "relpath": row["relpath"],
                    "recording_group": row["recording_group"],
                    "recording_split": row["recording_split"],
                    "count_label": row["count_label"],
                    "target_count": f"{float(target):.1f}",
                    "prediction_raw": f"{float(prediction_raw):.8f}",
                    "prediction_clipped": f"{clipped:.8f}",
                    "prediction_rounded": rounded,
                    "absolute_error_clipped": (
                        f"{abs(clipped - float(target)):.8f}"
                    ),
                }
            )


def print_split_counts(split: str, rows: list[dict[str, str]]) -> None:
    distribution = count_distribution(rows)
    print(
        f"{split}: {len(rows)} rows "
        f"(0={distribution['0']}, 1={distribution['1']}, "
        f"2={distribution['2']}, 3={distribution['3']})"
    )


def print_metrics(title: str, metrics: dict[str, Any]) -> None:
    print(f"\n{title}")
    for label, key in (
        ("clipped MAE", "clipped_mae"),
        ("clipped RMSE", "clipped_rmse"),
        ("R-squared", "r_squared"),
        ("Spearman correlation", "spearman_correlation"),
        ("rounded accuracy", "rounded_accuracy"),
        ("macro per-count MAE", "macro_per_count_mae"),
    ):
        value = metrics[key]
        rendered = "undefined" if value is None else f"{float(value):.4f}"
        print(f"  {label:24s}: {rendered}")

    print("  per-count metrics:")
    for count in range(4):
        values = metrics["per_count"][str(count)]
        support = int(values["support"])
        if support:
            print(
                f"    count={count} support={support:4d} "
                f"mae={float(values['mae']):.4f} "
                f"rmse={float(values['rmse']):.4f} "
                f"rounded_acc={float(values['rounded_accuracy']):.4f}"
            )
        else:
            print(f"    count={count} support=0 (not evaluable)")

    print(
        "  rounded confusion matrix "
        "(rows=true 0..3, columns=predicted 0..3):"
    )
    for count, row in enumerate(metrics["confusion_matrix_rounded"]):
        print(f"    true_{count}: " + " ".join(f"{int(v):5d}" for v in row))


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False),
        encoding="utf-8",
    )
