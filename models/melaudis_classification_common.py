from __future__ import annotations

import csv
import json
import math
import random
import wave
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torchaudio
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    hamming_loss,
    label_ranking_average_precision_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import Dataset


DEFAULT_METADATA = Path(
    "data/metadata/"
    "melaudis_recording_splits_deduplicated_original_assignment.csv"
)
DEFAULT_DATA_ROOT = Path("data/extracted")

VEHICLE_TYPES = ("Bic", "MC", "Car", "Bus", "Truck", "Tram")


@dataclass(frozen=True)
class TaskSpec:
    name: str
    kind: str
    classes: tuple[str, ...]
    description: str


TASK_SPECS: dict[str, TaskSpec] = {
    "traffic_status_3": TaskSpec(
        name="traffic_status_3",
        kind="multiclass",
        classes=("BG", "Moving", "Idling"),
        description=(
            "Paper-compatible traffic-state classification: background, "
            "moving vehicle, or idling/slow traffic."
        ),
    ),
    "traffic_status_5": TaskSpec(
        name="traffic_status_5",
        kind="multiclass",
        classes=("BG", "FF", "TJN", "TJF", "Idling"),
        description=(
            "Fine-grained filename-label traffic status: background, free flow, "
            "near-side jam, far-side jam, or idling."
        ),
    ),
    "vehicle_type_paper_6": TaskSpec(
        name="vehicle_type_paper_6",
        kind="multiclass",
        classes=("BG", "Bic", "MC", "Car", "Heavy", "Tram"),
        description=(
            "Paper-compatible coarse scene classification using background and "
            "unambiguous single-vehicle clips; Bus and Truck are merged as Heavy."
        ),
    ),
    "vehicle_type_single_6": TaskSpec(
        name="vehicle_type_single_6",
        kind="multiclass",
        classes=VEHICLE_TYPES,
        description=(
            "Fine six-way vehicle-type classification on unambiguous 1V clips only."
        ),
    ),
    "vehicle_type_multilabel_6": TaskSpec(
        name="vehicle_type_multilabel_6",
        kind="multilabel",
        classes=VEHICLE_TYPES,
        description=(
            "Multi-label vehicle-type presence recognition across 1V, 2V, and 3V clips."
        ),
    ),
}


REQUIRED_METADATA_COLUMNS = {
    "filename",
    "relpath",
    "path",
    "recording_group",
    "recording_split",
    "count_label",
    "traffic_status",
    "traffic_state",
    "vehicle_types",
    "vehicle_type_coarse",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_vehicle_types(value: str) -> tuple[str, ...]:
    tokens = [token.strip() for token in value.split("|") if token.strip()]
    return tuple(vehicle_type for vehicle_type in VEHICLE_TYPES if vehicle_type in tokens)


def derive_multiclass_label(row: dict[str, str], task_name: str) -> str | None:
    if task_name == "traffic_status_3":
        label = row.get("traffic_state", "").strip()
        return label if label in TASK_SPECS[task_name].classes else None

    if task_name == "traffic_status_5":
        label = row.get("traffic_status", "").strip()
        return label if label in TASK_SPECS[task_name].classes else None

    if task_name == "vehicle_type_paper_6":
        if row.get("count_label", "").strip() == "BG":
            return "BG"
        if row.get("count_label", "").strip() != "1V":
            return None
        label = row.get("vehicle_type_coarse", "").strip()
        return label if label in TASK_SPECS[task_name].classes[1:] else None

    if task_name == "vehicle_type_single_6":
        if row.get("count_label", "").strip() != "1V":
            return None
        vehicle_types = parse_vehicle_types(row.get("vehicle_types", ""))
        if len(vehicle_types) != 1:
            return None
        return vehicle_types[0]

    raise ValueError(f"Not a multiclass task: {task_name}")


def derive_multilabel_target(row: dict[str, str], task_name: str) -> np.ndarray | None:
    if task_name != "vehicle_type_multilabel_6":
        raise ValueError(f"Not a supported multilabel task: {task_name}")
    if row.get("count_label", "").strip() not in {"1V", "2V", "3V"}:
        return None
    vehicle_types = parse_vehicle_types(row.get("vehicle_types", ""))
    if not vehicle_types:
        return None
    present = set(vehicle_types)
    return np.array(
        [1.0 if name in present else 0.0 for name in VEHICLE_TYPES],
        dtype=np.float32,
    )


def load_task_rows(metadata_path: Path, task_name: str) -> list[dict[str, str]]:
    if task_name not in TASK_SPECS:
        raise ValueError(f"Unknown task: {task_name}")
    spec = TASK_SPECS[task_name]

    with metadata_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {metadata_path}")
        missing = REQUIRED_METADATA_COLUMNS.difference(reader.fieldnames)
        if missing:
            raise ValueError(
                "Metadata is missing required columns: " + ", ".join(sorted(missing))
            )

        rows: list[dict[str, str]] = []
        class_to_index = {name: index for index, name in enumerate(spec.classes)}
        for source_row in reader:
            row = dict(source_row)
            split = row.get("recording_split", "").strip()
            if split not in {"train", "val", "test"}:
                continue

            if spec.kind == "multiclass":
                label = derive_multiclass_label(row, task_name)
                if label is None:
                    continue
                row["task_label"] = label
                row["task_target"] = str(class_to_index[label])
            else:
                target = derive_multilabel_target(row, task_name)
                if target is None:
                    continue
                row["task_target_vector"] = "|".join(str(int(value)) for value in target)

            rows.append(row)

    if not rows:
        raise ValueError(f"No usable rows for {task_name} in {metadata_path}")
    return rows


def split_rows(rows: Iterable[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    result = {"train": [], "val": [], "test": []}
    for row in rows:
        split = row["recording_split"].strip()
        if split not in result:
            raise ValueError(f"Unexpected recording_split={split!r}")
        result[split].append(row)
    for split, selected in result.items():
        if not selected:
            raise ValueError(f"No rows found for split {split}")
    return result


def resolve_audio_path(row: dict[str, str], data_root: Path) -> Path:
    candidates: list[Path] = []
    stored = row.get("path", "").strip()
    if stored:
        candidates.append(Path(stored))
    relpath = row.get("relpath", "").strip()
    if relpath:
        candidates.append(data_root / Path(relpath))
    for candidate in candidates:
        if candidate.exists():
            return candidate
    if candidates:
        return candidates[0]
    raise ValueError(f"No usable audio path for {row.get('filename', '<unknown>')}")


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


def fit_length(waveform: torch.Tensor, target_samples: int, *, training: bool) -> torch.Tensor:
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


def preprocess_waveform(
    waveform: torch.Tensor,
    *,
    amplitude_mode: str,
    training: bool,
    sample_rate: int,
) -> torch.Tensor:
    waveform = waveform - waveform.mean()
    if amplitude_mode == "rms":
        rms = waveform.square().mean().sqrt()
        if rms > 1e-5:
            waveform = waveform * (0.1 / rms)
    elif amplitude_mode != "center_only":
        raise ValueError(f"Unknown amplitude mode: {amplitude_mode}")

    if training:
        max_shift = round(0.1 * sample_rate)
        waveform = torch.roll(waveform, random.randint(-max_shift, max_shift))
        gain_db = random.uniform(-4.0, 4.0)
        waveform = waveform * (10.0 ** (gain_db / 20.0))
        if random.random() < 0.25:
            noise_scale = random.uniform(0.0002, 0.002)
            waveform = waveform + noise_scale * torch.randn_like(waveform)

    return waveform.clamp(-1.0, 1.0)


class MelaudisAudioDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, str]],
        *,
        task_name: str,
        data_root: Path,
        sample_rate: int,
        duration_seconds: float,
        amplitude_mode: str,
        training: bool,
    ) -> None:
        self.rows = rows
        self.task_name = task_name
        self.spec = TASK_SPECS[task_name]
        self.data_root = data_root
        self.sample_rate = sample_rate
        self.target_samples = round(sample_rate * duration_seconds)
        self.amplitude_mode = amplitude_mode
        self.training = training

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        row = self.rows[index]
        waveform, source_rate = load_pcm16_wave(resolve_audio_path(row, self.data_root))
        if source_rate != self.sample_rate:
            waveform = torchaudio.functional.resample(
                waveform,
                orig_freq=source_rate,
                new_freq=self.sample_rate,
            )
        waveform = fit_length(waveform, self.target_samples, training=self.training)
        waveform = preprocess_waveform(
            waveform,
            amplitude_mode=self.amplitude_mode,
            training=self.training,
            sample_rate=self.sample_rate,
        )

        if self.spec.kind == "multiclass":
            target = torch.tensor(int(row["task_target"]), dtype=torch.long)
        else:
            target = torch.tensor(
                [float(value) for value in row["task_target_vector"].split("|")],
                dtype=torch.float32,
            )
        return waveform.unsqueeze(0), target, index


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


class CNNClassifier(nn.Module):
    def __init__(self, sample_rate: int, n_mels: int, outputs: int) -> None:
        super().__init__()
        self.frontend = LogMelFrontend(sample_rate, n_mels)
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(48, 96, 3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(96, 160, 3, padding=1, bias=False),
            nn.BatchNorm2d(160),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.35),
            nn.Linear(160, outputs),
        )

    def forward(self, waveform: torch.Tensor, *, augment: bool = False) -> torch.Tensor:
        features = self.frontend(waveform, augment=augment)
        return self.classifier(self.encoder(features))


class CRNNClassifier(nn.Module):
    def __init__(self, sample_rate: int, n_mels: int, outputs: int) -> None:
        super().__init__()
        self.frontend = LogMelFrontend(sample_rate, n_mels)
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 2)),
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 2)),
            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),
        )
        self.gru = nn.GRU(
            input_size=128,
            hidden_size=96,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.attention = nn.Linear(192, 1)
        self.classifier = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(192, outputs),
        )

    def forward(self, waveform: torch.Tensor, *, augment: bool = False) -> torch.Tensor:
        features = self.frontend(waveform, augment=augment)
        encoded = self.conv(features)
        sequence = encoded.mean(dim=2).transpose(1, 2)
        sequence, _ = self.gru(sequence)
        weights = torch.softmax(self.attention(sequence).squeeze(-1), dim=1)
        pooled = torch.sum(sequence * weights.unsqueeze(-1), dim=1)
        return self.classifier(pooled)


def build_model(
    architecture: str,
    *,
    sample_rate: int,
    n_mels: int,
    outputs: int,
) -> nn.Module:
    if architecture == "cnn":
        return CNNClassifier(sample_rate, n_mels, outputs)
    if architecture == "crnn":
        return CRNNClassifier(sample_rate, n_mels, outputs)
    raise ValueError(f"Unknown architecture: {architecture}")


def multiclass_weights(
    rows: list[dict[str, str]],
    class_count: int,
    mode: str,
) -> torch.Tensor:
    counts = np.bincount(
        np.array([int(row["task_target"]) for row in rows], dtype=np.int64),
        minlength=class_count,
    ).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError(f"Training split is missing one or more classes: {counts.tolist()}")
    if mode == "none":
        weights = np.ones_like(counts)
    elif mode == "inverse_frequency":
        weights = len(rows) / (class_count * counts)
    elif mode == "sqrt_inverse_frequency":
        weights = np.sqrt(len(rows) / (class_count * counts))
    else:
        raise ValueError(f"Unknown class weighting: {mode}")
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def multilabel_positive_weights(rows: list[dict[str, str]], mode: str) -> torch.Tensor:
    targets = np.array(
        [[float(value) for value in row["task_target_vector"].split("|")] for row in rows],
        dtype=np.float64,
    )
    positives = targets.sum(axis=0)
    negatives = targets.shape[0] - positives
    if np.any(positives == 0):
        raise ValueError(f"Training split has absent multilabel classes: {positives.tolist()}")
    ratio = negatives / positives
    if mode == "none":
        weights = np.ones_like(ratio)
    elif mode == "full":
        weights = ratio
    elif mode == "sqrt":
        weights = np.sqrt(ratio)
    else:
        raise ValueError(f"Unknown positive weighting mode: {mode}")
    return torch.tensor(weights, dtype=torch.float32)


class MulticlassFocalLoss(nn.Module):
    def __init__(
        self,
        *,
        class_weights: torch.Tensor | None,
        gamma: float = 2.0,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.class_weights = class_weights
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = nn.functional.cross_entropy(
            logits,
            targets,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        pt = torch.exp(-ce)
        focal = ((1.0 - pt) ** self.gamma) * ce
        if self.class_weights is not None:
            focal = focal * self.class_weights[targets]
        return focal.mean()


class MultilabelFocalLoss(nn.Module):
    def __init__(self, *, pos_weight: torch.Tensor | None, gamma: float = 2.0) -> None:
        super().__init__()
        self.pos_weight = pos_weight
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits,
            targets,
            pos_weight=self.pos_weight,
            reduction="none",
        )
        probabilities = torch.sigmoid(logits)
        pt = probabilities * targets + (1.0 - probabilities) * (1.0 - targets)
        return (((1.0 - pt) ** self.gamma) * bce).mean()


def safe_float(value: float) -> float | None:
    return None if math.isnan(value) or math.isinf(value) else float(value)


def multiclass_metrics(
    targets: np.ndarray,
    probabilities: np.ndarray,
    classes: tuple[str, ...],
) -> dict[str, object]:
    predictions = probabilities.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        targets,
        predictions,
        labels=np.arange(len(classes)),
        zero_division=0,
    )
    result: dict[str, object] = {
        "examples": int(targets.size),
        "accuracy": float(accuracy_score(targets, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(targets, predictions)),
        "macro_f1": float(f1_score(targets, predictions, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(targets, predictions, average="micro", zero_division=0)),
        "weighted_f1": float(f1_score(targets, predictions, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(
            targets,
            predictions,
            labels=np.arange(len(classes)),
        ).tolist(),
        "per_class": {},
    }

    one_hot = np.eye(len(classes), dtype=np.int64)[targets]
    auc_values: list[float] = []
    ap_values: list[float] = []
    per_class = result["per_class"]
    assert isinstance(per_class, dict)
    for index, class_name in enumerate(classes):
        y_true = one_hot[:, index]
        if np.unique(y_true).size > 1:
            auc = float(roc_auc_score(y_true, probabilities[:, index]))
            ap = float(average_precision_score(y_true, probabilities[:, index]))
            auc_values.append(auc)
            ap_values.append(ap)
        else:
            auc = math.nan
            ap = math.nan
        per_class[class_name] = {
            "support": int(support[index]),
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "roc_auc_ovr": safe_float(auc),
            "average_precision_ovr": safe_float(ap),
        }

    result["macro_roc_auc_ovr"] = float(np.mean(auc_values)) if auc_values else None
    result["macro_average_precision_ovr"] = float(np.mean(ap_values)) if ap_values else None
    return result


def tune_multilabel_thresholds(
    targets: np.ndarray,
    probabilities: np.ndarray,
) -> np.ndarray:
    thresholds = np.full(targets.shape[1], 0.5, dtype=np.float64)
    grid = np.arange(0.05, 0.951, 0.01)
    for index in range(targets.shape[1]):
        y_true = targets[:, index]
        if np.unique(y_true).size < 2:
            continue
        best_key = (-1.0, -1.0, -1.0)
        best_threshold = 0.5
        for threshold in grid:
            prediction = probabilities[:, index] >= threshold
            precision, recall, f1, _ = precision_recall_fscore_support(
                y_true,
                prediction,
                average="binary",
                zero_division=0,
            )
            key = (float(f1), float(recall), float(precision))
            if key > best_key:
                best_key = key
                best_threshold = float(threshold)
        thresholds[index] = best_threshold
    return thresholds


def multilabel_metrics(
    targets: np.ndarray,
    probabilities: np.ndarray,
    classes: tuple[str, ...],
    thresholds: np.ndarray,
) -> dict[str, object]:
    predictions = (probabilities >= thresholds.reshape(1, -1)).astype(np.int64)
    precision, recall, f1, support = precision_recall_fscore_support(
        targets,
        predictions,
        average=None,
        zero_division=0,
    )
    per_class: dict[str, object] = {}
    auc_values: list[float] = []
    ap_values: list[float] = []
    for index, class_name in enumerate(classes):
        y_true = targets[:, index]
        if np.unique(y_true).size > 1:
            auc = float(roc_auc_score(y_true, probabilities[:, index]))
            ap = float(average_precision_score(y_true, probabilities[:, index]))
            auc_values.append(auc)
            ap_values.append(ap)
        else:
            auc = math.nan
            ap = math.nan
        per_class[class_name] = {
            "positive_support": int(support[index]),
            "predicted_positive": int(predictions[:, index].sum()),
            "threshold": float(thresholds[index]),
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "roc_auc": safe_float(auc),
            "average_precision": safe_float(ap),
        }

    return {
        "examples": int(targets.shape[0]),
        "micro_f1": float(f1_score(targets, predictions, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(targets, predictions, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(targets, predictions, average="weighted", zero_division=0)),
        "subset_accuracy": float(accuracy_score(targets, predictions)),
        "hamming_loss": float(hamming_loss(targets, predictions)),
        "label_ranking_average_precision": float(
            label_ranking_average_precision_score(targets, probabilities)
        ),
        "macro_roc_auc": float(np.mean(auc_values)) if auc_values else None,
        "mean_average_precision": float(np.mean(ap_values)) if ap_values else None,
        "thresholds": {name: float(thresholds[index]) for index, name in enumerate(classes)},
        "per_class": per_class,
    }


def count_distribution(rows: list[dict[str, str]], task_name: str) -> dict[str, int]:
    spec = TASK_SPECS[task_name]
    if spec.kind == "multiclass":
        counter = Counter(row["task_label"] for row in rows)
        return {name: int(counter[name]) for name in spec.classes}
    counter: Counter[str] = Counter()
    for row in rows:
        values = [int(value) for value in row["task_target_vector"].split("|")]
        for index, value in enumerate(values):
            if value:
                counter[spec.classes[index]] += 1
    return {name: int(counter[name]) for name in spec.classes}


def stratified_smoke_subset(
    rows: list[dict[str, str]],
    task_name: str,
    *,
    per_class: int,
    seed: int,
) -> list[dict[str, str]]:
    spec = TASK_SPECS[task_name]
    rng = random.Random(seed)
    if spec.kind == "multiclass":
        selected: list[dict[str, str]] = []
        for class_name in spec.classes:
            candidates = [row for row in rows if row["task_label"] == class_name]
            rng.shuffle(candidates)
            selected.extend(candidates[: min(per_class, len(candidates))])
        rng.shuffle(selected)
        return selected

    selected_indices: set[int] = set()
    for class_index in range(len(spec.classes)):
        candidates = [
            index
            for index, row in enumerate(rows)
            if int(row["task_target_vector"].split("|")[class_index]) == 1
        ]
        rng.shuffle(candidates)
        selected_indices.update(candidates[: min(per_class, len(candidates))])
    selected = [rows[index] for index in sorted(selected_indices)]
    rng.shuffle(selected)
    return selected


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
