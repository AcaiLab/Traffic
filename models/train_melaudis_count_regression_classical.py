from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import torch
import torchaudio
from sklearn.base import RegressorMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVR, SVR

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
    regression_metrics,
    resolve_audio_path,
    save_predictions,
    set_seed,
    split_rows,
    write_json,
)


DEFAULT_OUTPUT_DIR = Path(
    "artifacts/models/melaudis_count_regression_classical"
)
DEFAULT_CACHE_PATH = Path(
    "artifacts/cache/melaudis_count_regression_logmel_stats_rms.npz"
)


def extract_feature_vector(
    row: dict[str, str],
    *,
    data_root: Path,
    sample_rate: int,
    duration_seconds: float,
    amplitude_mode: str,
    mel_transform: torchaudio.transforms.MelSpectrogram,
    to_db: torchaudio.transforms.AmplitudeToDB,
) -> np.ndarray:
    waveform, original_sample_rate = load_pcm16_wave(
        resolve_audio_path(row, data_root)
    )
    if original_sample_rate != sample_rate:
        waveform = torchaudio.functional.resample(
            waveform,
            orig_freq=original_sample_rate,
            new_freq=sample_rate,
        )

    waveform = fit_length(
        waveform,
        round(sample_rate * duration_seconds),
        training=False,
    )

    raw = waveform.float()
    raw_centered = raw - raw.mean()
    raw_rms = float(raw_centered.square().mean().sqrt().item())
    raw_peak = float(raw.abs().max().item())
    raw_mean_abs = float(raw.abs().mean().item())
    raw_std = float(raw.std().item())
    zero_crossing_rate = float(
        ((raw_centered[1:] * raw_centered[:-1]) < 0).float().mean().item()
    )
    crest_factor = raw_peak / max(raw_rms, 1e-8)

    waveform = apply_amplitude_mode(raw, amplitude_mode)
    mel_db = to_db(mel_transform(waveform.unsqueeze(0))).squeeze(0)

    summaries = [
        mel_db.mean(dim=1),
        mel_db.std(dim=1),
        torch.quantile(mel_db, 0.10, dim=1),
        torch.quantile(mel_db, 0.50, dim=1),
        torch.quantile(mel_db, 0.90, dim=1),
    ]

    delta = mel_db[:, 1:] - mel_db[:, :-1]
    summaries.extend(
        [
            delta.mean(dim=1),
            delta.std(dim=1),
        ]
    )

    scalar_features = torch.tensor(
        [
            raw_rms,
            raw_peak,
            raw_mean_abs,
            raw_std,
            zero_crossing_rate,
            crest_factor,
        ],
        dtype=torch.float32,
    )

    return torch.cat([*summaries, scalar_features]).numpy().astype(np.float32)


def feature_names(n_mels: int) -> list[str]:
    names: list[str] = []
    for statistic in (
        "mean",
        "std",
        "q10",
        "median",
        "q90",
        "delta_mean",
        "delta_std",
    ):
        names.extend(f"mel_{mel:02d}_{statistic}" for mel in range(n_mels))
    names.extend(
        [
            "wave_raw_rms",
            "wave_raw_peak",
            "wave_raw_mean_abs",
            "wave_raw_std",
            "wave_zero_crossing_rate",
            "wave_crest_factor",
        ]
    )
    return names


def build_or_load_features(
    *,
    rows: list[dict[str, str]],
    cache_path: Path,
    rebuild: bool,
    data_root: Path,
    sample_rate: int,
    duration_seconds: float,
    n_mels: int,
    amplitude_mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    if cache_path.exists() and not rebuild:
        print(f"Loading cached features: {cache_path}")
        cached = np.load(cache_path, allow_pickle=False)
        x = cached["x"]
        y = cached["y"]
        split_codes = cached["split_codes"]
        row_indices = cached["row_indices"]
        names = [str(value) for value in cached["feature_names"]]
        if len(rows) != x.shape[0]:
            raise ValueError(
                "Feature cache row count does not match metadata. "
                "Run again with --rebuild-cache."
            )
        return x, y, split_codes, row_indices, names

    print(f"Extracting features for {len(rows)} clips...")
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=1024,
        win_length=400,
        hop_length=160,
        f_min=50.0,
        f_max=sample_rate / 2,
        n_mels=n_mels,
        power=2.0,
    )
    to_db = torchaudio.transforms.AmplitudeToDB(
        stype="power",
        top_db=80.0,
    )

    features: list[np.ndarray] = []
    targets: list[float] = []
    split_codes: list[int] = []
    split_to_code = {"train": 0, "val": 1, "test": 2}
    started = time.time()

    for index, row in enumerate(rows, start=1):
        features.append(
            extract_feature_vector(
                row,
                data_root=data_root,
                sample_rate=sample_rate,
                duration_seconds=duration_seconds,
                amplitude_mode=amplitude_mode,
                mel_transform=mel_transform,
                to_db=to_db,
            )
        )
        targets.append(float(row["count_target"]))
        split_codes.append(split_to_code[row["recording_split"].strip()])
        if index % 500 == 0 or index == len(rows):
            elapsed = time.time() - started
            print(f"  extracted {index}/{len(rows)} clips in {elapsed:.1f}s")

    x = np.stack(features)
    y = np.asarray(targets, dtype=np.float32)
    split_array = np.asarray(split_codes, dtype=np.int8)
    row_indices = np.arange(len(rows), dtype=np.int64)
    names = feature_names(n_mels)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        x=x,
        y=y,
        split_codes=split_array,
        row_indices=row_indices,
        feature_names=np.asarray(names),
    )
    print(f"Saved feature cache: {cache_path}")
    return x, y, split_array, row_indices, names


def scaled_model(regressor: RegressorMixin) -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            ("regressor", regressor),
        ]
    )


def candidate_models(
    model_name: str,
    *,
    seed: int,
) -> list[tuple[str, RegressorMixin]]:
    if model_name == "dummy_mean":
        return [("strategy_mean", DummyRegressor(strategy="mean"))]
    if model_name == "dummy_median":
        return [("strategy_median", DummyRegressor(strategy="median"))]
    if model_name == "linear":
        return [("ordinary_least_squares", scaled_model(LinearRegression()))]
    if model_name == "ridge":
        return [
            (
                f"alpha_{alpha:g}",
                scaled_model(Ridge(alpha=alpha, solver="lsqr", tol=1e-8)),
            )
            for alpha in (0.01, 0.1, 1.0, 10.0, 100.0)
        ]
    if model_name == "elastic_net":
        return [
            (
                f"alpha_{alpha:g}_l1_{l1_ratio:g}",
                scaled_model(
                    ElasticNet(
                        alpha=alpha,
                        l1_ratio=l1_ratio,
                        max_iter=10_000,
                        random_state=seed,
                    )
                ),
            )
            for alpha in (0.001, 0.01, 0.1)
            for l1_ratio in (0.25, 0.5, 0.75)
        ]
    if model_name == "linear_svr":
        return [
            (
                f"c_{c:g}_epsilon_{epsilon:g}",
                scaled_model(
                    LinearSVR(
                        C=c,
                        epsilon=epsilon,
                        max_iter=20_000,
                        random_state=seed,
                    )
                ),
            )
            for c in (0.1, 1.0, 10.0)
            for epsilon in (0.0, 0.1)
        ]
    if model_name == "random_forest":
        return [
            (
                "300_trees_minleaf_2",
                RandomForestRegressor(
                    n_estimators=300,
                    min_samples_leaf=2,
                    max_features="sqrt",
                    n_jobs=-1,
                    random_state=seed,
                ),
            )
        ]
    if model_name == "extra_trees":
        return [
            (
                "300_trees_minleaf_2",
                ExtraTreesRegressor(
                    n_estimators=300,
                    min_samples_leaf=2,
                    max_features="sqrt",
                    n_jobs=-1,
                    random_state=seed,
                ),
            )
        ]
    if model_name == "hist_gradient_boosting":
        return [
            (
                "learning_rate_0.05_leaf_20",
                HistGradientBoostingRegressor(
                    learning_rate=0.05,
                    max_iter=300,
                    min_samples_leaf=20,
                    l2_regularization=1.0,
                    random_state=seed,
                ),
            )
        ]
    if model_name == "rbf_svr":
        return [
            (
                f"c_{c:g}_epsilon_{epsilon:g}",
                scaled_model(
                    SVR(
                        kernel="rbf",
                        C=c,
                        epsilon=epsilon,
                        gamma="scale",
                        cache_size=2048,
                    )
                ),
            )
            for c in (1.0, 10.0)
            for epsilon in (0.1, 0.25)
        ]
    raise ValueError(f"Unknown model: {model_name}")


def parse_model_names(value: str) -> list[str]:
    core = [
        "dummy_mean",
        "dummy_median",
        "linear",
        "ridge",
        "elastic_net",
        "linear_svr",
        "random_forest",
        "extra_trees",
        "hist_gradient_boosting",
    ]
    if value == "core":
        return core
    if value == "all":
        return [*core, "rbf_svr"]
    names = [item.strip() for item in value.split(",") if item.strip()]
    if not names:
        raise ValueError("--models did not contain any model names")
    return names


def save_classical_predictions(
    path: Path,
    *,
    rows: list[dict[str, str]],
    global_indices: np.ndarray,
    targets: np.ndarray,
    predictions: np.ndarray,
) -> None:
    local_rows = [rows[int(index)] for index in global_indices]
    local_indices = np.arange(len(local_rows), dtype=np.int64)
    save_predictions(
        path,
        rows=local_rows,
        indices=local_indices,
        targets=targets,
        predictions_raw=predictions,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark classical regressors on cached log-mel summary "
            "features using the existing group-safe MELAUDIS split."
        )
    )
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--feature-cache", type=Path, default=DEFAULT_CACHE_PATH)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument(
        "--models",
        default="core",
        help="core, all, or comma-separated model names",
    )
    parser.add_argument(
        "--amplitude-mode",
        choices=("rms", "center_only", "none"),
        default="rms",
    )
    parser.add_argument("--sample-rate", type=int, default=16_000)
    parser.add_argument("--duration-seconds", type=float, default=2.0)
    parser.add_argument("--n-mels", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    rows = load_metadata(args.metadata)
    splits = split_rows(rows)
    print("Split distributions:")
    for split in ("train", "val", "test"):
        print(f"  {split}: {count_distribution(splits[split])}")

    x, y, split_codes, row_indices, names = build_or_load_features(
        rows=rows,
        cache_path=args.feature_cache,
        rebuild=args.rebuild_cache,
        data_root=args.data_root,
        sample_rate=args.sample_rate,
        duration_seconds=args.duration_seconds,
        n_mels=args.n_mels,
        amplitude_mode=args.amplitude_mode,
    )

    train_mask = split_codes == 0
    val_mask = split_codes == 1
    test_mask = split_codes == 2
    x_train, y_train = x[train_mask], y[train_mask]
    x_val, y_val = x[val_mask], y[val_mask]
    x_test, y_test = x[test_mask], y[test_mask]
    val_global_indices = row_indices[val_mask]
    test_global_indices = row_indices[test_mask]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    leaderboard: list[dict[str, Any]] = []

    for model_name in parse_model_names(args.models):
        print(f"\n=== {model_name} ===")
        best_candidate_name: str | None = None
        best_model: RegressorMixin | None = None
        best_val_metrics: dict[str, Any] | None = None
        best_val_predictions: np.ndarray | None = None
        candidate_results: list[dict[str, Any]] = []

        for candidate_name, model in candidate_models(model_name, seed=args.seed):
            print(f"  fitting {candidate_name}...")
            started = time.time()
            model.fit(x_train, y_train)
            val_predictions = np.asarray(model.predict(x_val), dtype=np.float64)
            val_metrics = regression_metrics(y_val, val_predictions)
            elapsed = time.time() - started
            candidate_results.append(
                {
                    "candidate": candidate_name,
                    "validation": val_metrics,
                    "fit_and_validation_seconds": elapsed,
                }
            )
            print(
                f"    val_mae={val_metrics['clipped_mae']:.4f} "
                f"macro_count_mae={val_metrics['macro_per_count_mae']:.4f} "
                f"seconds={elapsed:.1f}"
            )

            if (
                best_val_metrics is None
                or float(val_metrics["clipped_mae"])
                < float(best_val_metrics["clipped_mae"])
            ):
                best_candidate_name = candidate_name
                best_model = model
                best_val_metrics = val_metrics
                best_val_predictions = val_predictions

        assert best_model is not None
        assert best_val_metrics is not None
        assert best_val_predictions is not None
        assert best_candidate_name is not None

        test_predictions = np.asarray(best_model.predict(x_test), dtype=np.float64)
        test_metrics = regression_metrics(y_test, test_predictions)
        print_metrics(
            f"Validation metrics: {model_name}/{best_candidate_name}",
            best_val_metrics,
        )
        print_metrics(
            f"Test metrics: {model_name}/{best_candidate_name}",
            test_metrics,
        )

        model_dir = args.output_dir / model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_model, model_dir / "model.joblib")
        save_classical_predictions(
            model_dir / "val_predictions.csv",
            rows=rows,
            global_indices=val_global_indices,
            targets=y_val,
            predictions=best_val_predictions,
        )
        save_classical_predictions(
            model_dir / "test_predictions.csv",
            rows=rows,
            global_indices=test_global_indices,
            targets=y_test,
            predictions=test_predictions,
        )

        metrics = {
            "schema_version": 1,
            "family": "classical_logmel_regression",
            "model_name": model_name,
            "selected_candidate": best_candidate_name,
            "task": "vehicle_count_regression_0_to_3",
            "selection_rule": (
                "Hyperparameters and model ranking use validation clipped "
                "MAE only; test metrics are final reporting metrics."
            ),
            "metadata": str(args.metadata),
            "feature_cache": str(args.feature_cache),
            "feature_count": int(x.shape[1]),
            "feature_names": names,
            "amplitude_mode": args.amplitude_mode,
            "seed": args.seed,
            "split_count_distributions": {
                split: count_distribution(splits[split])
                for split in ("train", "val", "test")
            },
            "candidate_results": candidate_results,
            "validation": best_val_metrics,
            "test": test_metrics,
            "validation_constant_baselines": constant_baselines(
                splits["train"], splits["val"]
            ),
            "test_constant_baselines": constant_baselines(
                splits["train"], splits["test"]
            ),
            "limitations": [
                (
                    "The fixed validation and test splits contain no 3V "
                    "examples, so count-3 performance is not evaluable."
                ),
                (
                    "These are summary-feature baselines, not end-to-end "
                    "models; they test whether simple audio statistics are "
                    "already predictive."
                ),
            ],
        }
        write_json(model_dir / "metrics.json", metrics)
        leaderboard.append(
            {
                "family": metrics["family"],
                "model_name": model_name,
                "selected_candidate": best_candidate_name,
                "validation_clipped_mae": best_val_metrics["clipped_mae"],
                "validation_macro_per_count_mae": best_val_metrics[
                    "macro_per_count_mae"
                ],
                "validation_rmse": best_val_metrics["clipped_rmse"],
                "validation_spearman": best_val_metrics[
                    "spearman_correlation"
                ],
                "test_clipped_mae": test_metrics["clipped_mae"],
                "test_macro_per_count_mae": test_metrics[
                    "macro_per_count_mae"
                ],
                "test_rmse": test_metrics["clipped_rmse"],
                "test_spearman": test_metrics["spearman_correlation"],
                "output_dir": str(model_dir),
            }
        )

    leaderboard.sort(key=lambda row: float(row["validation_clipped_mae"]))
    write_json(args.output_dir / "leaderboard.json", leaderboard)
    with (args.output_dir / "leaderboard.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(leaderboard[0]))
        writer.writeheader()
        writer.writerows(leaderboard)

    print("\nClassical leaderboard ranked by validation clipped MAE:")
    for rank, row in enumerate(leaderboard, start=1):
        print(
            f"  {rank:2d}. {row['model_name']:24s} "
            f"val_mae={float(row['validation_clipped_mae']):.4f} "
            f"test_mae={float(row['test_clipped_mae']):.4f}"
        )
    print(f"\nSaved outputs to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
