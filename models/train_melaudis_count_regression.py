from __future__ import annotations

import argparse
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torch.utils.data import DataLoader, Dataset

from melaudis_regression_common import (
    DEFAULT_DATA_ROOT,
    DEFAULT_METADATA_PATH,
    apply_amplitude_mode,
    constant_baselines,
    count_distribution,
    fit_length,
    load_metadata,
    load_pcm16_wave,
    print_metrics,
    print_split_counts,
    regression_metrics,
    resolve_audio_path,
    save_predictions,
    set_seed,
    split_rows,
    write_json,
)


DEFAULT_OUTPUT_DIR = Path(
    "artifacts/models/melaudis_count_regression_mse_seed42"
)
LOSS_CHOICES = (
    "mse",
    "mae",
    "huber",
    "smooth_l1",
    "log_cosh",
    "poisson",
    "quantile",
)
WEIGHTING_CHOICES = (
    "none",
    "inverse_frequency",
    "sqrt_inverse_frequency",
)


class MelaudisRegressionDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, str]],
        *,
        data_root: Path,
        target_sample_rate: int,
        duration_seconds: float,
        training: bool,
        amplitude_mode: str,
    ) -> None:
        self.rows = rows
        self.data_root = data_root
        self.target_sample_rate = target_sample_rate
        self.target_samples = round(target_sample_rate * duration_seconds)
        self.training = training
        self.amplitude_mode = amplitude_mode

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        row = self.rows[index]
        waveform, sample_rate = load_pcm16_wave(
            resolve_audio_path(row, self.data_root)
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
            training=self.training,
        )
        waveform = apply_amplitude_mode(
            waveform,
            self.amplitude_mode,
        )

        if self.training:
            max_shift = round(0.1 * self.target_sample_rate)
            waveform = torch.roll(
                waveform,
                shifts=random.randint(-max_shift, max_shift),
            )

        target = torch.tensor(
            float(row["count_target"]),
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
        self.to_db = torchaudio.transforms.AmplitudeToDB(
            stype="power",
            top_db=80.0,
        )
        self.frequency_mask = torchaudio.transforms.FrequencyMasking(
            freq_mask_param=8,
            iid_masks=True,
        )
        self.time_mask = torchaudio.transforms.TimeMasking(
            time_mask_param=20,
            iid_masks=True,
        )

    def forward(
        self,
        waveform: torch.Tensor,
        *,
        augment: bool,
    ) -> torch.Tensor:
        features = self.to_db(self.mel(waveform))
        mean = features.mean(dim=(-2, -1), keepdim=True)
        std = features.std(dim=(-2, -1), keepdim=True).clamp_min(1e-5)
        features = (features - mean) / std
        if augment:
            features = self.frequency_mask(features)
            features = self.time_mask(features)
        return features


class CountRegressionCNN(nn.Module):
    def __init__(
        self,
        sample_rate: int,
        n_mels: int,
        *,
        positive_output: bool,
    ) -> None:
        super().__init__()
        self.positive_output = positive_output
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
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(128, 1),
        )

    def forward(
        self,
        waveform: torch.Tensor,
        *,
        augment: bool = False,
    ) -> torch.Tensor:
        raw = self.regressor(
            self.encoder(
                self.frontend(waveform, augment=augment)
            )
        ).squeeze(1)
        if self.positive_output:
            return F.softplus(raw)
        return raw


class RegressionObjective(nn.Module):
    def __init__(
        self,
        name: str,
        *,
        huber_delta: float,
        smooth_l1_beta: float,
        quantile: float,
    ) -> None:
        super().__init__()
        if name not in LOSS_CHOICES:
            raise ValueError(f"Unsupported loss: {name}")
        if not 0.0 < quantile < 1.0:
            raise ValueError("--quantile must be in (0, 1)")
        self.name = name
        self.huber_delta = huber_delta
        self.smooth_l1_beta = smooth_l1_beta
        self.quantile = quantile

    def per_example(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        error = predictions - targets
        if self.name == "mse":
            return error.square()
        if self.name == "mae":
            return error.abs()
        if self.name == "huber":
            return F.huber_loss(
                predictions,
                targets,
                reduction="none",
                delta=self.huber_delta,
            )
        if self.name == "smooth_l1":
            return F.smooth_l1_loss(
                predictions,
                targets,
                reduction="none",
                beta=self.smooth_l1_beta,
            )
        if self.name == "log_cosh":
            # Stable equivalent of log(cosh(error)).
            return error + F.softplus(-2.0 * error) - math.log(2.0)
        if self.name == "poisson":
            return F.poisson_nll_loss(
                predictions,
                targets,
                log_input=False,
                full=False,
                eps=1e-8,
                reduction="none",
            )
        if self.name == "quantile":
            return torch.maximum(
                self.quantile * (targets - predictions),
                (self.quantile - 1.0) * (targets - predictions),
            )
        raise RuntimeError("Unreachable loss branch")

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        return self.per_example(predictions, targets).mean()


def make_sample_weight_table(
    train_rows: list[dict[str, str]],
    weighting: str,
    device: torch.device,
) -> torch.Tensor:
    distribution = count_distribution(train_rows)
    counts = torch.tensor(
        [float(distribution[str(count)]) for count in range(4)],
        dtype=torch.float32,
        device=device,
    )
    if weighting == "none":
        weights = torch.ones_like(counts)
    elif weighting == "inverse_frequency":
        weights = counts.sum() / (4.0 * counts.clamp_min(1.0))
    elif weighting == "sqrt_inverse_frequency":
        weights = torch.sqrt(counts.sum() / counts.clamp_min(1.0))
        weights = weights / weights.mean()
    else:
        raise ValueError(f"Unsupported weighting: {weighting}")
    return weights


def stratified_limit(
    rows: list[dict[str, str]],
    per_count: int,
    *,
    seed: int,
) -> list[dict[str, str]]:
    rng = random.Random(seed)
    selected: list[dict[str, str]] = []
    targets_present = sorted(
        {int(float(row["count_target"])) for row in rows}
    )
    for target in targets_present:
        candidates = [
            row
            for row in rows
            if int(float(row["count_target"])) == target
        ]
        rng.shuffle(candidates)
        selected.extend(candidates[: min(per_count, len(candidates))])
    rng.shuffle(selected)
    return selected


def make_loader(
    rows: list[dict[str, str]],
    *,
    data_root: Path,
    sample_rate: int,
    duration_seconds: float,
    training: bool,
    amplitude_mode: str,
    batch_size: int,
    num_workers: int,
    use_cuda: bool,
) -> tuple[MelaudisRegressionDataset, DataLoader]:
    dataset = MelaudisRegressionDataset(
        rows,
        data_root=data_root,
        target_sample_rate=sample_rate,
        duration_seconds=duration_seconds,
        training=training,
        amplitude_mode=amplitude_mode,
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


def run_training_epoch(
    model: CountRegressionCNN,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    objective: RegressionObjective,
    sample_weight_table: torch.Tensor,
    device: torch.device,
) -> float:
    model.train()
    total_weighted_loss = 0.0
    total_weight = 0.0

    for waveforms, targets, _ in loader:
        waveforms = waveforms.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        predictions = model(waveforms, augment=True)
        per_example = objective.per_example(predictions, targets)
        target_indices = targets.round().long().clamp(0, 3)
        weights = sample_weight_table[target_indices]
        loss = (per_example * weights).sum() / weights.sum().clamp_min(1e-8)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_weighted_loss += float((per_example * weights).sum().item())
        total_weight += float(weights.sum().item())

    return total_weighted_loss / max(total_weight, 1e-8)


@torch.no_grad()
def evaluate(
    model: CountRegressionCNN,
    loader: DataLoader,
    objective: RegressionObjective,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total_examples = 0
    targets_all: list[np.ndarray] = []
    predictions_all: list[np.ndarray] = []
    indices_all: list[np.ndarray] = []

    for waveforms, targets, indices in loader:
        waveforms = waveforms.to(device, non_blocking=True)
        targets_device = targets.to(device, non_blocking=True)
        predictions = model(waveforms)
        loss = objective(predictions, targets_device)
        total_loss += float(loss.item()) * targets.size(0)
        total_examples += targets.size(0)
        targets_all.append(targets.numpy())
        predictions_all.append(predictions.cpu().numpy())
        indices_all.append(indices.numpy())

    return (
        total_loss / max(total_examples, 1),
        np.concatenate(targets_all),
        np.concatenate(predictions_all),
        np.concatenate(indices_all),
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Train a recording-group-safe MELAUDIS 0-3 vehicle-count "
            "regression CNN with selectable regression objective."
        )
    )
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--loss", choices=LOSS_CHOICES, default="mse")
    parser.add_argument(
        "--sample-weighting",
        choices=WEIGHTING_CHOICES,
        default="none",
    )
    parser.add_argument(
        "--amplitude-mode",
        choices=("rms", "center_only", "none"),
        default="rms",
    )
    parser.add_argument("--huber-delta", type=float, default=1.0)
    parser.add_argument("--smooth-l1-beta", type=float, default=1.0)
    parser.add_argument("--quantile", type=float, default=0.5)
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
        splits["train"] = stratified_limit(
            splits["train"], 64, seed=args.seed
        )
        splits["val"] = stratified_limit(
            splits["val"], 40, seed=args.seed + 1
        )
        args.epochs = 1

    for split in ("train", "val", "test"):
        print_split_counts(split, splits[split])

    train_dataset, train_loader = make_loader(
        splits["train"],
        data_root=args.data_root,
        sample_rate=args.sample_rate,
        duration_seconds=args.duration_seconds,
        training=True,
        amplitude_mode=args.amplitude_mode,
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
        amplitude_mode=args.amplitude_mode,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_cuda=use_cuda,
    )

    objective = RegressionObjective(
        args.loss,
        huber_delta=args.huber_delta,
        smooth_l1_beta=args.smooth_l1_beta,
        quantile=args.quantile,
    )
    model = CountRegressionCNN(
        args.sample_rate,
        args.n_mels,
        positive_output=args.loss == "poisson",
    ).to(device)
    sample_weight_table = make_sample_weight_table(
        splits["train"], args.sample_weighting, device
    )
    print(
        "Sample weights:",
        {
            str(count): round(float(sample_weight_table[count].item()), 6)
            for count in range(4)
        },
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=1,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "best_state_dict.pt"
    history: list[dict[str, Any]] = []
    best_validation_mae = math.inf
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        train_loss = run_training_epoch(
            model,
            train_loader,
            optimizer,
            objective,
            sample_weight_table,
            device,
        )
        val_loss, val_targets, val_predictions, _ = evaluate(
            model,
            val_loader,
            objective,
            device,
        )
        val_metrics = regression_metrics(val_targets, val_predictions)
        val_mae = float(val_metrics["clipped_mae"])
        scheduler.step(val_mae)
        learning_rate = optimizer.param_groups[0]["lr"]
        history.append(
            {
                "epoch": epoch,
                "train_weighted_objective": train_loss,
                "val_unweighted_objective": val_loss,
                "val_clipped_mae": val_mae,
                "val_clipped_rmse": val_metrics["clipped_rmse"],
                "val_macro_per_count_mae": val_metrics[
                    "macro_per_count_mae"
                ],
                "val_r_squared": val_metrics["r_squared"],
                "val_spearman": val_metrics["spearman_correlation"],
                "learning_rate": learning_rate,
            }
        )
        r2 = val_metrics["r_squared"]
        r2_text = "undefined" if r2 is None else f"{float(r2):.4f}"
        print(
            f"Epoch {epoch:02d}/{args.epochs}: "
            f"train_obj={train_loss:.4f} "
            f"val_obj={val_loss:.4f} "
            f"val_mae={val_mae:.4f} "
            f"val_rmse={float(val_metrics['clipped_rmse']):.4f} "
            f"val_r2={r2_text} "
            f"lr={learning_rate:.2e}"
        )

        if val_mae < best_validation_mae - 1e-5:
            best_validation_mae = val_mae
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

    val_loss, val_targets, val_predictions, val_indices = evaluate(
        model,
        val_loader,
        objective,
        device,
    )
    validation_metrics = regression_metrics(val_targets, val_predictions)
    validation_metrics["objective_loss"] = val_loss
    print_metrics(
        "Validation metrics for best validation-MAE checkpoint",
        validation_metrics,
    )
    save_predictions(
        args.output_dir / "val_predictions.csv",
        rows=splits["val"],
        indices=val_indices,
        targets=val_targets,
        predictions_raw=val_predictions,
    )

    results: dict[str, Any] = {
        "schema_version": 1,
        "family": "deep_cnn_regression",
        "model_name": "logmel_cnn",
        "task": "vehicle_count_regression_0_to_3",
        "target_mapping": {
            "BG": 0,
            "1V": 1,
            "2V": 2,
            "3V": 3,
            "NoV": "excluded",
        },
        "selection_rule": (
            "Choose configurations using validation metrics only; "
            "test metrics are final reporting metrics."
        ),
        "checkpoint_selection_metric": "validation_clipped_mae",
        "loss": args.loss,
        "sample_weighting": args.sample_weighting,
        "amplitude_mode": args.amplitude_mode,
        "huber_delta": args.huber_delta,
        "smooth_l1_beta": args.smooth_l1_beta,
        "quantile": args.quantile if args.loss == "quantile" else None,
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
        "split_count_distributions": {
            split: count_distribution(splits[split])
            for split in ("train", "val", "test")
        },
        "sample_weights": {
            str(count): float(sample_weight_table[count].item())
            for count in range(4)
        },
        "best_validation_clipped_mae": best_validation_mae,
        "validation": validation_metrics,
        "validation_constant_baselines": constant_baselines(
            splits["train"], splits["val"]
        ),
        "smoke_test": args.smoke_test,
        "limitations": [
            (
                "The fixed validation and test splits contain no 3V "
                "examples, so count-3 generalization is not evaluable."
            ),
            (
                "Overall MAE is dominated by counts 0 and 1; compare "
                "macro per-count MAE and per-count errors as well."
            ),
        ],
    }

    if not args.smoke_test:
        _, test_loader = make_loader(
            splits["test"],
            data_root=args.data_root,
            sample_rate=args.sample_rate,
            duration_seconds=args.duration_seconds,
            training=False,
            amplitude_mode=args.amplitude_mode,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            use_cuda=use_cuda,
        )
        test_loss, test_targets, test_predictions, test_indices = evaluate(
            model,
            test_loader,
            objective,
            device,
        )
        test_metrics = regression_metrics(test_targets, test_predictions)
        test_metrics["objective_loss"] = test_loss
        results["test"] = test_metrics
        results["test_constant_baselines"] = constant_baselines(
            splits["train"], splits["test"]
        )
        print_metrics(
            "Test metrics using best validation-MAE checkpoint",
            test_metrics,
        )
        save_predictions(
            args.output_dir / "test_predictions.csv",
            rows=splits["test"],
            indices=test_indices,
            targets=test_targets,
            predictions_raw=test_predictions,
        )
    else:
        print("\nSmoke test complete. The test partition was not evaluated.")

    write_json(args.output_dir / "history.json", history)
    write_json(args.output_dir / "metrics.json", results)
    print(f"\nSaved outputs to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
