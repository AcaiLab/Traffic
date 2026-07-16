from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


DEFAULT_MODEL_DIR = Path(
    "artifacts/models/"
    "melaudis_count_cnn_original_assignment_seed42"
)
DEFAULT_OUTPUT_DIR = Path(
    "artifacts/evaluation/"
    "melaudis_count_cnn_original_assignment_seed42_calibrated"
)

CLASS_NAMES = ("zero", "one", "two_or_more")


def load_predictions(path: Path) -> list[dict[str, object]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)

        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")

        required = {
            "target",
            "probability_zero",
            "probability_one",
            "probability_two_or_more",
        }
        missing = required.difference(reader.fieldnames)

        if missing:
            raise ValueError(
                "Prediction CSV is missing columns: "
                + ", ".join(sorted(missing))
            )

        rows: list[dict[str, object]] = []

        for source in reader:
            row = dict(source)
            row["target_int"] = int(source["target"])
            row["probabilities"] = (
                float(source["probability_zero"]),
                float(source["probability_one"]),
                float(source["probability_two_or_more"]),
            )
            rows.append(row)

    if not rows:
        raise ValueError(f"No rows found in {path}")

    return rows


def argmax_prediction(
    probabilities: tuple[float, float, float],
) -> int:
    return max(range(3), key=lambda index: probabilities[index])


def threshold_prediction(
    probabilities: tuple[float, float, float],
    threshold: float,
) -> int:
    probability_zero, probability_one, probability_two_plus = probabilities

    if probability_two_plus >= threshold:
        return 2

    return 0 if probability_zero >= probability_one else 1


def metrics_from_predictions(
    targets: list[int],
    predictions: list[int],
) -> dict[str, object]:
    confusion = [[0, 0, 0] for _ in range(3)]

    for target, prediction in zip(targets, predictions, strict=True):
        confusion[target][prediction] += 1

    per_class: dict[str, dict[str, float | int]] = {}
    precisions: list[float] = []
    recalls: list[float] = []
    f1_values: list[float] = []

    correct = 0
    absolute_error_sum = 0

    for target, prediction in zip(targets, predictions, strict=True):
        correct += int(target == prediction)
        absolute_error_sum += abs(target - prediction)

    for class_index, class_name in enumerate(CLASS_NAMES):
        true_positive = confusion[class_index][class_index]
        support = sum(confusion[class_index])
        predicted = sum(confusion[row][class_index] for row in range(3))

        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / support if support else 0.0

        f1 = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )

        precisions.append(precision)
        recalls.append(recall)
        f1_values.append(f1)

        per_class[class_name] = {
            "support": support,
            "predicted": predicted,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    total = len(targets)

    return {
        "examples": total,
        "accuracy": correct / total,
        "balanced_accuracy": sum(recalls) / 3.0,
        "macro_precision": sum(precisions) / 3.0,
        "macro_recall": sum(recalls) / 3.0,
        "macro_f1": sum(f1_values) / 3.0,
        "mean_absolute_error": absolute_error_sum / total,
        "confusion_matrix": confusion,
        "per_class": per_class,
    }


def evaluate_argmax(
    rows: list[dict[str, object]],
) -> dict[str, object]:
    targets = [int(row["target_int"]) for row in rows]
    predictions = [
        argmax_prediction(row["probabilities"])  # type: ignore[arg-type]
        for row in rows
    ]

    return metrics_from_predictions(targets, predictions)


def evaluate_threshold(
    rows: list[dict[str, object]],
    threshold: float,
) -> dict[str, object]:
    targets = [int(row["target_int"]) for row in rows]
    predictions = [
        threshold_prediction(
            row["probabilities"],  # type: ignore[arg-type]
            threshold,
        )
        for row in rows
    ]

    metrics = metrics_from_predictions(targets, predictions)
    metrics["two_or_more_threshold"] = threshold
    return metrics


def select_threshold(
    rows: list[dict[str, object]],
    step: float,
) -> tuple[
    float,
    dict[str, object],
    list[dict[str, float]],
]:
    if not 0.0 < step <= 1.0:
        raise ValueError("--threshold-step must be in (0, 1]")

    thresholds: list[float] = []
    value = 0.0

    while value < 1.0:
        thresholds.append(round(value, 10))
        value += step

    thresholds.append(1.0)

    best_threshold = thresholds[0]
    best_metrics = evaluate_threshold(rows, best_threshold)
    curve: list[dict[str, float]] = []

    def score(
        metrics: dict[str, object],
        threshold: float,
    ) -> tuple[float, float, float, float, float]:
        per_class = metrics["per_class"]
        assert isinstance(per_class, dict)

        rare = per_class["two_or_more"]
        assert isinstance(rare, dict)

        return (
            float(metrics["macro_f1"]),
            float(rare["f1"]),
            float(metrics["balanced_accuracy"]),
            float(rare["recall"]),
            -abs(threshold - 0.5),
        )

    for threshold in thresholds:
        metrics = evaluate_threshold(rows, threshold)

        per_class = metrics["per_class"]
        assert isinstance(per_class, dict)

        rare = per_class["two_or_more"]
        assert isinstance(rare, dict)

        curve.append(
            {
                "threshold": threshold,
                "macro_f1": float(metrics["macro_f1"]),
                "balanced_accuracy": float(
                    metrics["balanced_accuracy"]
                ),
                "accuracy": float(metrics["accuracy"]),
                "mean_absolute_error": float(
                    metrics["mean_absolute_error"]
                ),
                "two_or_more_precision": float(rare["precision"]),
                "two_or_more_recall": float(rare["recall"]),
                "two_or_more_f1": float(rare["f1"]),
            }
        )

        if score(metrics, threshold) > score(
            best_metrics,
            best_threshold,
        ):
            best_threshold = threshold
            best_metrics = metrics

    return best_threshold, best_metrics, curve


def write_curve(
    path: Path,
    curve: list[dict[str, float]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(curve[0]),
        )
        writer.writeheader()
        writer.writerows(curve)


def write_calibrated_predictions(
    path: Path,
    rows: list[dict[str, object]],
    threshold: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "filename",
        "relpath",
        "recording_group",
        "recording_split",
        "count_label",
        "target",
        "target_name",
        "probability_zero",
        "probability_one",
        "probability_two_or_more",
        "calibrated_prediction",
        "calibrated_prediction_name",
        "correct",
    ]

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            probabilities = row["probabilities"]
            assert isinstance(probabilities, tuple)

            prediction = threshold_prediction(
                probabilities,
                threshold,
            )
            target = int(row["target_int"])

            writer.writerow(
                {
                    "filename": row.get("filename", ""),
                    "relpath": row.get("relpath", ""),
                    "recording_group": row.get(
                        "recording_group",
                        "",
                    ),
                    "recording_split": row.get(
                        "recording_split",
                        "",
                    ),
                    "count_label": row.get("count_label", ""),
                    "target": target,
                    "target_name": CLASS_NAMES[target],
                    "probability_zero": probabilities[0],
                    "probability_one": probabilities[1],
                    "probability_two_or_more": probabilities[2],
                    "calibrated_prediction": prediction,
                    "calibrated_prediction_name": (
                        CLASS_NAMES[prediction]
                    ),
                    "correct": int(prediction == target),
                }
            )


def print_metrics(
    title: str,
    metrics: dict[str, object],
) -> None:
    print(f"\n{title}")
    print(
        "  accuracy              : "
        f"{float(metrics['accuracy']):.4f}"
    )
    print(
        "  balanced accuracy     : "
        f"{float(metrics['balanced_accuracy']):.4f}"
    )
    print(
        "  macro F1              : "
        f"{float(metrics['macro_f1']):.4f}"
    )
    print(
        "  mean absolute error   : "
        f"{float(metrics['mean_absolute_error']):.4f}"
    )

    per_class = metrics["per_class"]
    assert isinstance(per_class, dict)

    rare = per_class["two_or_more"]
    assert isinstance(rare, dict)

    print(
        "  two_or_more precision : "
        f"{float(rare['precision']):.4f}"
    )
    print(
        "  two_or_more recall    : "
        f"{float(rare['recall']):.4f}"
    )
    print(
        "  two_or_more F1        : "
        f"{float(rare['f1']):.4f}"
    )
    print(
        "  confusion matrix      : "
        f"{metrics['confusion_matrix']}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Select a two-or-more decision threshold on "
            "validation predictions and apply it unchanged "
            "to the test set."
        )
    )

    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument(
        "--threshold-step",
        type=float,
        default=0.001,
    )

    args = parser.parse_args()

    validation_rows = load_predictions(
        args.model_dir / "val_predictions.csv"
    )
    test_rows = load_predictions(
        args.model_dir / "test_predictions.csv"
    )

    validation_argmax = evaluate_argmax(validation_rows)
    test_argmax = evaluate_argmax(test_rows)

    (
        selected_threshold,
        validation_calibrated,
        curve,
    ) = select_threshold(
        validation_rows,
        args.threshold_step,
    )

    test_calibrated = evaluate_threshold(
        test_rows,
        selected_threshold,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    write_curve(
        args.output_dir / "validation_threshold_curve.csv",
        curve,
    )

    write_calibrated_predictions(
        args.output_dir / "test_predictions_calibrated.csv",
        test_rows,
        selected_threshold,
    )

    summary = {
        "calibration_type": (
            "validation_selected_two_or_more_decision_threshold"
        ),
        "decision_rule": (
            "Predict two_or_more when its probability is at "
            "least the validation-selected threshold; otherwise "
            "choose the larger of zero and one."
        ),
        "model_dir": str(args.model_dir),
        "threshold_step": args.threshold_step,
        "selected_threshold": selected_threshold,
        "validation_argmax": validation_argmax,
        "validation_calibrated": validation_calibrated,
        "test_argmax": test_argmax,
        "test_calibrated": test_calibrated,
    }

    output_json = args.output_dir / "metrics.json"
    output_json.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print_metrics(
        "Validation argmax baseline",
        validation_argmax,
    )

    print(
        "\nSelected validation threshold for "
        f"two_or_more: {selected_threshold:.3f}"
    )

    print_metrics(
        "Validation calibrated decision rule",
        validation_calibrated,
    )
    print_metrics(
        "Test argmax baseline",
        test_argmax,
    )
    print_metrics(
        "Test using validation-selected threshold",
        test_calibrated,
    )

    print(f"\nWrote outputs to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
