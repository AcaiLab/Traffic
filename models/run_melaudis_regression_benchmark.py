from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


DEFAULT_METADATA = Path(
    "data/metadata/"
    "melaudis_recording_splits_deduplicated_original_assignment.csv"
)
DEFAULT_OUTPUT_ROOT = Path(
    "artifacts/benchmarks/melaudis_count_regression"
)


def run(command: list[str]) -> None:
    print("\n> " + " ".join(command), flush=True)
    completed = subprocess.run(command, check=False)
    if completed.returncode != 0:
        raise SystemExit(
            f"Command failed with exit code {completed.returncode}: "
            + " ".join(command)
        )


def deep_configurations(profile: str) -> list[dict[str, str]]:
    smoke = [
        {
            "name": "cnn_mse_rms_smoke",
            "loss": "mse",
            "weighting": "none",
            "amplitude": "rms",
            "smoke": "true",
        }
    ]
    core = [
        {
            "name": "cnn_mse_rms",
            "loss": "mse",
            "weighting": "none",
            "amplitude": "rms",
        },
        {
            "name": "cnn_mae_rms",
            "loss": "mae",
            "weighting": "none",
            "amplitude": "rms",
        },
        {
            "name": "cnn_huber_rms",
            "loss": "huber",
            "weighting": "none",
            "amplitude": "rms",
        },
        {
            "name": "cnn_log_cosh_rms",
            "loss": "log_cosh",
            "weighting": "none",
            "amplitude": "rms",
        },
        {
            "name": "cnn_poisson_rms",
            "loss": "poisson",
            "weighting": "none",
            "amplitude": "rms",
        },
        {
            "name": "cnn_quantile_median_rms",
            "loss": "quantile",
            "weighting": "none",
            "amplitude": "rms",
        },
        {
            "name": "cnn_mse_inverse_weighted_rms",
            "loss": "mse",
            "weighting": "inverse_frequency",
            "amplitude": "rms",
        },
        {
            "name": "cnn_huber_inverse_weighted_rms",
            "loss": "huber",
            "weighting": "inverse_frequency",
            "amplitude": "rms",
        },
        {
            "name": "cnn_mse_center_only",
            "loss": "mse",
            "weighting": "none",
            "amplitude": "center_only",
        },
        {
            "name": "cnn_huber_center_only",
            "loss": "huber",
            "weighting": "none",
            "amplitude": "center_only",
        },
    ]
    extended = [
        *core,
        {
            "name": "cnn_smooth_l1_rms",
            "loss": "smooth_l1",
            "weighting": "none",
            "amplitude": "rms",
        },
        {
            "name": "cnn_mae_inverse_weighted_rms",
            "loss": "mae",
            "weighting": "inverse_frequency",
            "amplitude": "rms",
        },
        {
            "name": "cnn_mse_sqrt_weighted_rms",
            "loss": "mse",
            "weighting": "sqrt_inverse_frequency",
            "amplitude": "rms",
        },
        {
            "name": "cnn_huber_sqrt_weighted_rms",
            "loss": "huber",
            "weighting": "sqrt_inverse_frequency",
            "amplitude": "rms",
        },
        {
            "name": "cnn_log_cosh_center_only",
            "loss": "log_cosh",
            "weighting": "none",
            "amplitude": "center_only",
        },
        {
            "name": "cnn_poisson_center_only",
            "loss": "poisson",
            "weighting": "none",
            "amplitude": "center_only",
        },
    ]
    if profile == "smoke":
        return smoke
    if profile == "core":
        return core
    if profile == "extended":
        return extended
    raise ValueError(profile)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run a reproducible MELAUDIS count-regression benchmark. "
            "Configurations are ranked later using validation metrics only."
        )
    )
    parser.add_argument(
        "--profile",
        choices=("smoke", "core", "extended"),
        default="core",
    )
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--skip-deep", action="store_true")
    parser.add_argument("--skip-classical", action="store_true")
    parser.add_argument("--classical-models", default="core")
    parser.add_argument("--rebuild-feature-cache", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    models_dir = Path(__file__).resolve().parent
    deep_script = models_dir / "train_melaudis_count_regression.py"
    classical_script = (
        models_dir / "train_melaudis_count_regression_classical.py"
    )
    summary_script = (
        models_dir / "summarize_melaudis_regression_benchmark.py"
    )
    args.output_root.mkdir(parents=True, exist_ok=True)

    if not args.skip_deep:
        for config in deep_configurations(args.profile):
            command = [
                sys.executable,
                str(deep_script),
                "--metadata",
                str(args.metadata),
                "--seed",
                str(args.seed),
                "--num-workers",
                str(args.num_workers),
                "--loss",
                config["loss"],
                "--sample-weighting",
                config["weighting"],
                "--amplitude-mode",
                config["amplitude"],
                "--output-dir",
                str(args.output_root / "deep" / config["name"]),
            ]
            if config.get("smoke") == "true":
                command.append("--smoke-test")
            if args.cpu:
                command.append("--cpu")
            run(command)

    if not args.skip_classical and args.profile != "smoke":
        feature_cache = (
            args.output_root
            / "cache"
            / "logmel_summary_features_rms.npz"
        )
        command = [
            sys.executable,
            str(classical_script),
            "--metadata",
            str(args.metadata),
            "--models",
            args.classical_models,
            "--feature-cache",
            str(feature_cache),
            "--output-dir",
            str(args.output_root / "classical"),
        ]
        if args.rebuild_feature_cache:
            command.append("--rebuild-cache")
        run(command)

    run(
        [
            sys.executable,
            str(summary_script),
            "--benchmark-root",
            str(args.output_root),
        ]
    )
    print(f"\nBenchmark complete: {args.output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
