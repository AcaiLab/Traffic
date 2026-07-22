from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
if str(MODELS) not in sys.path:
    sys.path.insert(0, str(MODELS))

from melaudis_classification_common import (  # noqa: E402
    TASK_SPECS,
    build_model,
    derive_multiclass_label,
    derive_multilabel_target,
    multiclass_metrics,
    multilabel_metrics,
    tune_multilabel_thresholds,
)


def base_row() -> dict[str, str]:
    return {
        "count_label": "1V",
        "traffic_state": "Moving",
        "traffic_status": "FF",
        "vehicle_types": "Car",
        "vehicle_type_coarse": "Car",
    }


def test_task_label_derivation() -> None:
    row = base_row()
    assert derive_multiclass_label(row, "traffic_status_3") == "Moving"
    assert derive_multiclass_label(row, "traffic_status_4") == "FF"
    assert derive_multiclass_label(row, "vehicle_type_paper_6") == "Car"
    assert derive_multiclass_label(row, "vehicle_type_single_6") == "Car"

    row["count_label"] = "2V"
    row["vehicle_types"] = "Car|Truck"
    target = derive_multilabel_target(row, "vehicle_type_multilabel_6")
    assert target is not None
    assert target.tolist() == [0.0, 0.0, 1.0, 0.0, 1.0, 0.0]


def test_metrics_and_threshold_tuning() -> None:
    multiclass_targets = np.array([0, 1, 2, 1])
    multiclass_probabilities = np.array(
        [
            [0.9, 0.05, 0.05],
            [0.1, 0.8, 0.1],
            [0.05, 0.1, 0.85],
            [0.2, 0.7, 0.1],
        ]
    )
    metrics = multiclass_metrics(
        multiclass_targets,
        multiclass_probabilities,
        ("A", "B", "C"),
    )
    assert metrics["macro_f1"] == 1.0

    targets = np.array([[1, 0], [1, 1], [0, 1], [0, 0]])
    probabilities = np.array([[0.9, 0.1], [0.8, 0.8], [0.2, 0.9], [0.1, 0.2]])
    thresholds = tune_multilabel_thresholds(targets, probabilities)
    multilabel = multilabel_metrics(
        targets,
        probabilities,
        ("A", "B"),
        thresholds,
    )
    assert multilabel["micro_f1"] == 1.0
    assert multilabel["mean_average_precision"] == 1.0


def test_model_forward_shapes() -> None:
    waveforms = torch.randn(1, 1, 4096)
    for architecture in ("cnn", "crnn"):
        model = build_model(
            architecture,
            sample_rate=4000,
            n_mels=32,
            outputs=6,
        )
        logits = model(waveforms)
        assert logits.shape == (1, 6)


def test_task_specs_are_complete() -> None:
    assert set(TASK_SPECS) == {
        "traffic_status_3",
        "traffic_status_4",
        "vehicle_type_paper_6",
        "vehicle_type_single_6",
        "vehicle_type_multilabel_6",
    }
