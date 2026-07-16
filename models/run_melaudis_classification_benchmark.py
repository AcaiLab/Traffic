from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


DEFAULT_METADATA = Path(
    "data/metadata/"
    "melaudis_recording_splits_deduplicated_original_assignment.csv"
)
DEFAULT_OUTPUT_ROOT = Path("artifacts/benchmarks/melaudis_full_classification")


@dataclass(frozen=True)
class Configuration:
    name: str
    task: str
    architecture: str
    loss: str
    class_weighting: str = "sqrt_inverse_frequency"
    positive_weighting: str = "sqrt"


MEETING_CONFIGS = (
    Configuration(
        "traffic3_cnn_weighted_ce",
        "traffic_status_3",
        "cnn",
        "cross_entropy",
    ),
    Configuration(
        "vehicle_paper6_cnn_weighted_ce",
        "vehicle_type_paper_6",
        "cnn",
        "cross_entropy",
    ),
    Configuration(
        "vehicle_multilabel6_cnn_weighted_bce",
        "vehicle_type_multilabel_6",
        "cnn",
        "bce",
    ),
)

CORE_CONFIGS = MEETING_CONFIGS + (
    Configuration(
        "traffic3_crnn_weighted_ce",
        "traffic_status_3",
        "crnn",
        "cross_entropy",
    ),
    Configuration(
        "traffic3_cnn_focal",
        "traffic_status_3",
        "cnn",
        "focal",
    ),
    Configuration(
        "traffic5_cnn_weighted_ce",
        "traffic_status_5",
        "cnn",
        "cross_entropy",
    ),
    Configuration(
        "traffic5_crnn_weighted_ce",
        "traffic_status_5",
        "crnn",
        "cross_entropy",
    ),
    Configuration(
        "vehicle_paper6_crnn_weighted_ce",
        "vehicle_type_paper_6",
        "crnn",
        "cross_entropy",
    ),
    Configuration(
        "vehicle_single6_cnn_weighted_ce",
        "vehicle_type_single_6",
        "cnn",
        "cross_entropy",
    ),
    Configuration(
        "vehicle_single6_crnn_weighted_ce",
        "vehicle_type_single_6",
        "crnn",
        "cross_entropy",
    ),
    Configuration(
        "vehicle_multilabel6_crnn_weighted_bce",
        "vehicle_type_multilabel_6",
        "crnn",
        "bce",
    ),
    Configuration(
        "vehicle_multilabel6_cnn_focal",
        "vehicle_type_multilabel_6",
        "cnn",
        "focal_bce",
    ),
)


def run(command: list[str]) -> None:
    print("\n> " + " ".join(command), flush=True)
    subprocess.run(command, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run a comprehensive, resumable MELAUDIS traffic-status and "
            "vehicle-type classification benchmark."
        )
    )
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--profile", choices=("smoke", "meeting", "core", "full"), default="core")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    python = sys.executable
    args.output_root.mkdir(parents=True, exist_ok=True)
    audit_dir = args.output_root / "audit"
    run(
        [
            python,
            str(Path("scripts/audit_melaudis_classification_tasks.py")),
            "--metadata",
            str(args.metadata),
            "--output-dir",
            str(audit_dir),
        ]
    )

    audit_path = audit_dir / "classification_task_audit.json"
    audit_payload = json.loads(audit_path.read_text(encoding="utf-8"))
    invalid_training_tasks = {
        task_name
        for task_name, result in audit_payload.items()
        if result.get("classes_missing_by_split", {}).get("train")
    }
    if invalid_training_tasks:
        print(
            "\nSkipping tasks with one or more classes absent from the training split: "
            + ", ".join(sorted(invalid_training_tasks))
        )
        for task_name in sorted(invalid_training_tasks):
            missing = audit_payload[task_name]["classes_missing_by_split"]["train"]
            print(f"  {task_name}: missing training classes {missing}")

    if args.profile == "smoke":
        configs = MEETING_CONFIGS
        seeds = [42]
        smoke = True
    elif args.profile == "meeting":
        configs = MEETING_CONFIGS
        seeds = args.seeds or [42]
        smoke = False
    elif args.profile == "core":
        configs = CORE_CONFIGS
        seeds = args.seeds or [42]
        smoke = False
    else:
        configs = CORE_CONFIGS
        seeds = args.seeds or [42, 43, 44]
        smoke = False

    experiments_root = args.output_root / "experiments"
    for seed in seeds:
        for config in configs:
            if config.task in invalid_training_tasks:
                print(
                    f"\nSkipping invalid configuration {config.name}: "
                    f"{config.task} has a missing training class."
                )
                continue

            output_dir = experiments_root / f"{config.name}_seed{seed}"
            metrics_path = output_dir / "metrics.json"
            if metrics_path.exists() and not args.force:
                print(f"\nSkipping completed run: {output_dir}")
                continue
            command = [
                python,
                str(Path("models/train_melaudis_classification.py")),
                "--metadata",
                str(args.metadata),
                "--task",
                config.task,
                "--architecture",
                config.architecture,
                "--loss",
                config.loss,
                "--class-weighting",
                config.class_weighting,
                "--positive-weighting",
                config.positive_weighting,
                "--seed",
                str(seed),
                "--num-workers",
                str(args.num_workers),
                "--output-dir",
                str(output_dir),
            ]
            if smoke:
                command.append("--smoke-test")
            run(command)

    if not smoke:
        run(
            [
                python,
                str(Path("models/summarize_melaudis_classification_benchmark.py")),
                "--benchmark-root",
                str(args.output_root),
            ]
        )
    print(f"\nClassification benchmark complete: {args.output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
