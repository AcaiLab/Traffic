from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path


DEFAULT_ROOT = Path("artifacts/benchmarks/melaudis_full_classification")


def flatten_metrics(path: Path, payload: dict[str, object]) -> dict[str, object]:
    kind = str(payload["kind"])
    validation = payload.get("validation", {})
    test = payload.get("test", {})
    assert isinstance(validation, dict)
    assert isinstance(test, dict)
    row: dict[str, object] = {
        "config_dir": path.parent.name,
        "task": payload["task"],
        "kind": kind,
        "architecture": payload["architecture"],
        "loss": payload["loss"],
        "seed": payload["seed"],
        "best_epoch": payload["best_epoch"],
        "elapsed_seconds": payload["elapsed_seconds"],
    }
    if kind == "multiclass":
        for split_name, metrics in (("validation", validation), ("test", test)):
            if not metrics:
                continue
            for key in (
                "accuracy",
                "balanced_accuracy",
                "macro_f1",
                "micro_f1",
                "weighted_f1",
                "macro_roc_auc_ovr",
                "macro_average_precision_ovr",
            ):
                row[f"{split_name}_{key}"] = metrics.get(key)
            per_class = metrics.get("per_class", {})
            if isinstance(per_class, dict):
                for class_name, values in per_class.items():
                    if isinstance(values, dict):
                        row[f"{split_name}_{class_name}_f1"] = values.get("f1")
                        row[f"{split_name}_{class_name}_recall"] = values.get("recall")
    else:
        for split_name, metrics in (("validation", validation), ("test", test)):
            if not metrics:
                continue
            for key in (
                "micro_f1",
                "macro_f1",
                "weighted_f1",
                "subset_accuracy",
                "hamming_loss",
                "label_ranking_average_precision",
                "macro_roc_auc",
                "mean_average_precision",
            ):
                row[f"{split_name}_{key}"] = metrics.get(key)
            per_class = metrics.get("per_class", {})
            if isinstance(per_class, dict):
                for class_name, values in per_class.items():
                    if isinstance(values, dict):
                        row[f"{split_name}_{class_name}_f1"] = values.get("f1")
                        row[f"{split_name}_{class_name}_ap"] = values.get("average_precision")
    return row


def ranking_key(row: dict[str, object]) -> float:
    if row["kind"] == "multiclass":
        value = row.get("validation_macro_f1")
    else:
        value = row.get("validation_mean_average_precision")
    return float(value) if value is not None else float("-inf")


def mean_std(values: list[float]) -> dict[str, float | int]:
    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "sample_std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Summarize a MELAUDIS full classification benchmark."
    )
    parser.add_argument("--benchmark-root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()

    metric_paths = sorted(args.benchmark_root.glob("experiments/**/metrics.json"))
    if not metric_paths:
        raise FileNotFoundError(f"No metrics.json files found under {args.benchmark_root}")

    rows: list[dict[str, object]] = []
    for path in metric_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("smoke_test"):
            continue
        rows.append(flatten_metrics(path, payload))
    if not rows:
        raise ValueError("Only smoke-test metrics were found")

    fieldnames = sorted({key for row in rows for key in row})
    all_results_path = args.benchmark_root / "classification_results.csv"
    with all_results_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    task_rows: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        task_rows[str(row["task"])].append(row)

    leaderboards: dict[str, list[dict[str, object]]] = {}
    print("\nClassification benchmark leaderboards:")
    for task, selected in sorted(task_rows.items()):
        ranked = sorted(selected, key=ranking_key, reverse=True)
        leaderboards[task] = ranked
        leaderboard_path = args.benchmark_root / f"leaderboard_{task}.csv"
        task_fields = sorted({key for row in ranked for key in row})
        with leaderboard_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=task_fields)
            writer.writeheader()
            writer.writerows(ranked)
        print(f"\n{task}:")
        for rank, row in enumerate(ranked[:10], start=1):
            score = ranking_key(row)
            print(
                f"  {rank:2d}. {row['config_dir']:<45} "
                f"seed={row['seed']} validation_score={score:.4f}"
            )

    grouped: dict[tuple[str, str, str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        config_name = str(row["config_dir"]).rsplit("_seed", 1)[0]
        key = (
            str(row["task"]),
            config_name,
            str(row["architecture"]),
            str(row["loss"]),
        )
        grouped[key].append(row)

    aggregate: dict[str, object] = {}
    for (task, config, architecture, loss), selected in grouped.items():
        metric = (
            "validation_macro_f1"
            if selected[0]["kind"] == "multiclass"
            else "validation_mean_average_precision"
        )
        test_metric = (
            "test_macro_f1"
            if selected[0]["kind"] == "multiclass"
            else "test_mean_average_precision"
        )
        validation_values = [
            float(row[metric]) for row in selected if row.get(metric) is not None
        ]
        test_values = [
            float(row[test_metric]) for row in selected if row.get(test_metric) is not None
        ]
        aggregate[f"{task}/{config}"] = {
            "task": task,
            "config": config,
            "architecture": architecture,
            "loss": loss,
            "seeds": [int(row["seed"]) for row in selected],
            "validation_primary": mean_std(validation_values),
            "test_primary": mean_std(test_values) if test_values else None,
        }

    summary = {
        "benchmark_root": str(args.benchmark_root),
        "completed_runs": len(rows),
        "tasks": sorted(task_rows),
        "seed_aggregates": aggregate,
    }
    summary_path = args.benchmark_root / "classification_benchmark_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nWrote {all_results_path}")
    print(f"Wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
