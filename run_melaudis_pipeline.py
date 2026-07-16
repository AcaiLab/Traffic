from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable

CLEAN_INDEX = Path("data/metadata/melaudis_clean_labels_index.csv")
ORIGINAL_SPLITS = Path("data/metadata/melaudis_recording_splits.csv")
DEDUP_INDEX = Path("data/metadata/melaudis_deduplicated_labels_index.csv")
DEDUP_SPLITS = Path("data/metadata/melaudis_recording_splits_deduplicated.csv")
FINAL_METADATA = Path(
    "data/metadata/melaudis_recording_splits_deduplicated_original_assignment.csv"
)
IDMT_METADATA = Path("data/idmt/metadata/idmt_catalog.csv")


def command_text(command: list[str]) -> str:
    return subprocess.list2cmdline(command)


def run(command: list[str], *, dry_run: bool = False) -> None:
    print("\n$", command_text(command), flush=True)
    if not dry_run:
        subprocess.run(command, cwd=ROOT, check=True)


def run_if_missing(
    command: list[str],
    marker: Path,
    *,
    force: bool,
    dry_run: bool,
) -> None:
    marker_path = ROOT / marker
    if marker_path.exists() and not force:
        print(f"\nSKIP: {marker} already exists. Use --force to run it again.")
        return
    run(command, dry_run=dry_run)


def require_rar_extractor(*, dry_run: bool) -> None:
    if dry_run:
        return
    if any(shutil.which(name) for name in ("unar", "unrar", "7z", "bsdtar")):
        return
    raise RuntimeError(
        "MELAUDIS archives use RAR format. Install 7-Zip, unrar, unar, or "
        "bsdtar and make sure the command is available on PATH."
    )


def install_requirements(*, dry_run: bool) -> None:
    run(
        [PYTHON, "-m", "pip", "install", "-r", "requirements.txt"],
        dry_run=dry_run,
    )


def download_and_extract(*, include_idmt: bool, force: bool, dry_run: bool) -> None:
    run([PYTHON, "scripts/download_melaudis.py"], dry_run=dry_run)
    require_rar_extractor(dry_run=dry_run)
    extract_command = [PYTHON, "scripts/extract_melaudis.py"]
    if force:
        extract_command.append("--force")
    run(extract_command, dry_run=dry_run)

    if include_idmt:
        run([PYTHON, "scripts/download_idmt_traffic.py"], dry_run=dry_run)
        idmt_extract = [PYTHON, "scripts/extract_idmt_traffic.py"]
        if force:
            idmt_extract.append("--force")
        run(idmt_extract, dry_run=dry_run)
        run([PYTHON, "scripts/build_idmt_index.py"], dry_run=dry_run)


def prepare_metadata(*, include_idmt: bool, dry_run: bool) -> None:
    run([PYTHON, "scripts/build_melaudis_clean_labels_index.py"], dry_run=dry_run)
    run([PYTHON, "scripts/make_melaudis_recording_splits.py"], dry_run=dry_run)
    run([PYTHON, "scripts/audit_melaudis_duplicates.py"], dry_run=dry_run)
    run([PYTHON, "scripts/build_melaudis_deduplicated_index.py"], dry_run=dry_run)
    run(
        [
            PYTHON,
            "scripts/make_melaudis_recording_splits.py",
            "--input",
            str(DEDUP_INDEX),
            "--output",
            str(DEDUP_SPLITS),
        ],
        dry_run=dry_run,
    )
    run([PYTHON, "scripts/build_melaudis_original_assignment_control.py"], dry_run=dry_run)
    run(
        [
            PYTHON,
            "scripts/audit_melaudis_audio.py",
            "--input",
            str(FINAL_METADATA),
        ],
        dry_run=dry_run,
    )
    run(
        [
            PYTHON,
            "scripts/audit_melaudis_classification_tasks.py",
            "--metadata",
            str(FINAL_METADATA),
        ],
        dry_run=dry_run,
    )

    if include_idmt:
        run(
            [
                PYTHON,
                "scripts/audit_idmt_audio.py",
                "--input",
                str(IDMT_METADATA),
            ],
            dry_run=dry_run,
        )


def verify_code(*, dry_run: bool) -> None:
    run([PYTHON, "-m", "pytest", "-q"], dry_run=dry_run)
    run(
        [
            PYTHON,
            "-m",
            "compileall",
            "scripts",
            "models",
            "tests",
            "run_melaudis_pipeline.py",
        ],
        dry_run=dry_run,
    )


def device_flags(cpu: bool) -> list[str]:
    return ["--cpu"] if cpu else []


def run_models(
    *,
    profile: str,
    include_idmt: bool,
    cpu: bool,
    num_workers: int,
    force: bool,
    dry_run: bool,
) -> None:
    if profile == "smoke":
        output_root = Path("artifacts/verification/melaudis")
        binary_dir = output_root / "binary"
        count_dir = output_root / "count_classification"
        stage2_dir = output_root / "count_stage2"
        regression_root = output_root / "regression"
        classification_root = output_root / "classification"
        regression_profile = "smoke"
        classification_profile = "smoke"
        smoke_flag = ["--smoke-test"]
    else:
        output_root = Path("artifacts/benchmarks/melaudis")
        binary_dir = output_root / "binary"
        count_dir = output_root / "count_classification"
        stage2_dir = output_root / "count_stage2"
        regression_root = Path("artifacts/benchmarks/melaudis_count_regression")
        classification_root = Path("artifacts/benchmarks/melaudis_full_classification")
        regression_profile = "core" if profile == "core" else "extended"
        classification_profile = "core" if profile == "core" else "full"
        smoke_flag = []

    common = ["--metadata", str(FINAL_METADATA), "--num-workers", str(num_workers)]

    run_if_missing(
        [
            PYTHON,
            "models/train_melaudis_binary_cnn.py",
            *common,
            "--output-dir",
            str(binary_dir),
            *smoke_flag,
            *device_flags(cpu),
        ],
        binary_dir / "metrics.json",
        force=force,
        dry_run=dry_run,
    )

    run_if_missing(
        [
            PYTHON,
            "models/train_melaudis_count_cnn.py",
            *common,
            "--output-dir",
            str(count_dir),
            *smoke_flag,
            *device_flags(cpu),
        ],
        count_dir / "metrics.json",
        force=force,
        dry_run=dry_run,
    )

    run_if_missing(
        [
            PYTHON,
            "models/train_melaudis_vehicle_count_stage2_cnn.py",
            *common,
            "--output-dir",
            str(stage2_dir),
            *smoke_flag,
            *device_flags(cpu),
        ],
        stage2_dir / "metrics.json",
        force=force,
        dry_run=dry_run,
    )

    regression_marker = regression_root / "regression_benchmark_summary.json"
    run_if_missing(
        [
            PYTHON,
            "models/run_melaudis_regression_benchmark.py",
            "--profile",
            regression_profile,
            "--metadata",
            str(FINAL_METADATA),
            "--output-root",
            str(regression_root),
            "--num-workers",
            str(num_workers),
            *device_flags(cpu),
        ],
        regression_marker,
        force=force,
        dry_run=dry_run,
    )

    classification_command = [
        PYTHON,
        "models/run_melaudis_classification_benchmark.py",
        "--profile",
        classification_profile,
        "--metadata",
        str(FINAL_METADATA),
        "--output-root",
        str(classification_root),
        "--num-workers",
        str(num_workers),
    ]
    if force:
        classification_command.append("--force")
    classification_marker = classification_root / "classification_benchmark_summary.json"
    run_if_missing(
        classification_command,
        classification_marker,
        force=force,
        dry_run=dry_run,
    )

    # Threshold calibration requires full validation and test predictions.
    if profile != "smoke":
        run_if_missing(
            [
                PYTHON,
                "models/calibrate_melaudis_count_two_plus_threshold.py",
                "--model-dir",
                str(count_dir),
                "--output-dir",
                str(output_root / "count_classification_calibrated"),
            ],
            output_root / "count_classification_calibrated" / "metrics.json",
            force=force,
            dry_run=dry_run,
        )

    if include_idmt:
        idmt_output = output_root / "idmt_zero_shot"
        evaluate_command = [
            PYTHON,
            "models/evaluate_melaudis_binary_cnn_on_idmt.py",
            "--metadata",
            str(IDMT_METADATA),
            "--checkpoint",
            str(binary_dir / "best_state_dict.pt"),
            "--training-metrics",
            str(binary_dir / "metrics.json"),
            "--output-dir",
            str(idmt_output),
            "--num-workers",
            str(num_workers),
            *device_flags(cpu),
        ]
        if profile == "smoke":
            evaluate_command.extend(["--limit", "256"])
        run_if_missing(
            evaluate_command,
            idmt_output / "metrics.json",
            force=force,
            dry_run=dry_run,
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Download, prepare, verify, and benchmark the MELAUDIS workflow. "
            "The smoke profile is intended for a quick end-to-end check."
        )
    )
    parser.add_argument(
        "--stage",
        choices=("download", "prepare", "verify", "models", "all"),
        default="all",
    )
    parser.add_argument(
        "--profile",
        choices=("smoke", "core", "full"),
        default="smoke",
        help="Model workload used by the models stage.",
    )
    parser.add_argument(
        "--install",
        action="store_true",
        help="Install requirements into the active Python environment first.",
    )
    parser.add_argument(
        "--include-idmt",
        action="store_true",
        help="Also download, index, audit, and evaluate IDMT Traffic.",
    )
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Repeat extraction and model runs even when outputs already exist.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing them.",
    )
    args = parser.parse_args()

    if args.num_workers < 0:
        parser.error("--num-workers must be zero or greater")

    requested = (
        {args.stage}
        if args.stage != "all"
        else {"download", "prepare", "verify", "models"}
    )

    if args.install:
        install_requirements(dry_run=args.dry_run)
    if "download" in requested:
        download_and_extract(
            include_idmt=args.include_idmt,
            force=args.force,
            dry_run=args.dry_run,
        )
    if "prepare" in requested:
        prepare_metadata(include_idmt=args.include_idmt, dry_run=args.dry_run)
    if "verify" in requested:
        verify_code(dry_run=args.dry_run)
    if "models" in requested:
        run_models(
            profile=args.profile,
            include_idmt=args.include_idmt,
            cpu=args.cpu,
            num_workers=args.num_workers,
            force=args.force,
            dry_run=args.dry_run,
        )

    print("\nMELAUDIS pipeline completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
