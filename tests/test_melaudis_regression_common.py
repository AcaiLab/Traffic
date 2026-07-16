from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
sys.path.insert(0, str(MODELS_DIR))

from melaudis_regression_common import regression_metrics  # noqa: E402


def test_perfect_regression_metrics() -> None:
    targets = np.array([0.0, 1.0, 2.0, 3.0])
    metrics = regression_metrics(targets, targets.copy())
    assert metrics["clipped_mae"] == 0.0
    assert metrics["clipped_rmse"] == 0.0
    assert metrics["rounded_accuracy"] == 1.0
    assert metrics["macro_per_count_mae"] == 0.0
    assert metrics["confusion_matrix_rounded"] == [
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ]


def test_predictions_are_clipped_for_reported_metrics() -> None:
    targets = np.array([0.0, 3.0])
    predictions = np.array([-2.0, 5.0])
    metrics = regression_metrics(targets, predictions)
    assert metrics["raw_mae"] == 2.0
    assert metrics["clipped_mae"] == 0.0
    assert metrics["rounded_accuracy"] == 1.0


def test_missing_count_is_reported_not_invented() -> None:
    targets = np.array([0.0, 1.0, 2.0])
    predictions = np.array([0.0, 1.0, 2.0])
    metrics = regression_metrics(targets, predictions)
    count_three = metrics["per_count"]["3"]
    assert count_three["support"] == 0
    assert count_three["mae"] is None
    assert metrics["macro_per_count_mae"] == 0.0
