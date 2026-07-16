from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


DEFAULT_ROOT = Path(
    "artifacts/benchmarks/melaudis_count_regression"
)


def nested(metrics: dict[str, Any], *keys: str) -> Any:
    value: Any = metrics
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def result_row(path: Path, metrics: dict[str, Any]) -> dict[str, Any] | None:
    validation = metrics.get("validation")
    if not isinstance(validation, dict):
        return None
    test = metrics.get("test")
    if not isinstance(test, dict):
        test = {}

    family = metrics.get("family", "unknown")
    model_name = metrics.get("model_name", path.parent.name)
    config_name = path.parent.name
    count2 = nested(test, "per_count", "2") or {}
    count3 = nested(test, "per_count", "3") or {}

    return {
        "family": family,
        "model_name": model_name,
        "config_name": config_name,
        "selected_candidate": metrics.get("selected_candidate"),
        "loss": metrics.get("loss"),
        "sample_weighting": metrics.get("sample_weighting"),
        "amplitude_mode": metrics.get("amplitude_mode"),
        "seed": metrics.get("seed"),
        "validation_mae": validation.get("clipped_mae"),
        "validation_rmse": validation.get("clipped_rmse"),
        "validation_macro_per_count_mae": validation.get(
            "macro_per_count_mae"
        ),
        "validation_r_squared": validation.get("r_squared"),
        "validation_spearman": validation.get("spearman_correlation"),
        "test_mae": test.get("clipped_mae"),
        "test_rmse": test.get("clipped_rmse"),
        "test_macro_per_count_mae": test.get("macro_per_count_mae"),
        "test_r_squared": test.get("r_squared"),
        "test_spearman": test.get("spearman_correlation"),
        "test_count2_support": count2.get("support"),
        "test_count2_mae": count2.get("mae"),
        "test_count3_support": count3.get("support"),
        "test_count3_mae": count3.get("mae"),
        "metrics_path": str(path),
    }


def sort_value(row: dict[str, Any], key: str) -> float:
    value = row.get(key)
    return float("inf") if value is None else float(value)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Collect all regression metrics and rank configurations using "
            "validation performance only."
        )
    )
    parser.add_argument(
        "--benchmark-root",
        type=Path,
        default=DEFAULT_ROOT,
    )
    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    for path in sorted(args.benchmark_root.rglob("metrics.json")):
        try:
            metrics = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            print(f"Skipping unreadable metrics file {path}: {error}")
            continue
        row = result_row(path, metrics)
        if row is not None:
            rows.append(row)

    if not rows:
        raise SystemExit(
            f"No completed regression metrics found below {args.benchmark_root}"
        )

    by_mae = sorted(rows, key=lambda row: sort_value(row, "validation_mae"))
    by_balanced = sorted(
        rows,
        key=lambda row: sort_value(
            row,
            "validation_macro_per_count_mae",
        ),
    )

    output_json = args.benchmark_root / "regression_benchmark_summary.json"
    output_json.write_text(
        json.dumps(
            {
                "selection_warning": (
                    "Select the preferred model from validation rankings. "
                    "Do not choose a model because it has the best test score."
                ),
                "ranked_by_validation_mae": by_mae,
                "ranked_by_validation_macro_per_count_mae": by_balanced,
            },
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    write_csv(
        args.benchmark_root / "ranked_by_validation_mae.csv",
        by_mae,
    )
    write_csv(
        args.benchmark_root / "ranked_by_validation_macro_per_count_mae.csv",
        by_balanced,
    )

    print("\nTop configurations by validation MAE:")
    for rank, row in enumerate(by_mae[:10], start=1):
        print(
            f"  {rank:2d}. {str(row['config_name']):36s} "
            f"val_mae={float(row['validation_mae']):.4f} "
            f"test_mae={float(row['test_mae']):.4f}"
            if row["test_mae"] is not None
            else (
                f"  {rank:2d}. {str(row['config_name']):36s} "
                f"val_mae={float(row['validation_mae']):.4f} test=not run"
            )
        )

    print("\nTop configurations by validation macro per-count MAE:")
    for rank, row in enumerate(by_balanced[:10], start=1):
        print(
            f"  {rank:2d}. {str(row['config_name']):36s} "
            f"val_macro_count_mae="
            f"{float(row['validation_macro_per_count_mae']):.4f}"
        )

    print(f"\nWrote {output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
