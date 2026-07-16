from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.melaudis_classification_common import (  # noqa: E402
    DEFAULT_METADATA,
    TASK_SPECS,
    count_distribution,
    load_task_rows,
    split_rows,
)


DEFAULT_OUTPUT_DIR = Path("artifacts/audit/melaudis_full_classification")


def audit_task(metadata: Path, task_name: str) -> dict[str, object]:
    rows = load_task_rows(metadata, task_name)
    splits = split_rows(rows)
    spec = TASK_SPECS[task_name]

    group_presence: dict[str, dict[str, int]] = {}
    for split, split_rows_list in splits.items():
        class_groups: dict[str, set[str]] = {name: set() for name in spec.classes}
        if spec.kind == "multiclass":
            for row in split_rows_list:
                class_groups[row["task_label"]].add(row["recording_group"])
        else:
            for row in split_rows_list:
                target = [int(value) for value in row["task_target_vector"].split("|")]
                for index, value in enumerate(target):
                    if value:
                        class_groups[spec.classes[index]].add(row["recording_group"])
        group_presence[split] = {
            name: len(class_groups[name]) for name in spec.classes
        }

    missing: dict[str, list[str]] = {}
    for split, split_rows_list in splits.items():
        counts = count_distribution(split_rows_list, task_name)
        missing[split] = [name for name, count in counts.items() if count == 0]

    count_label_distribution: dict[str, dict[str, int]] = {}
    for split, selected in splits.items():
        count_label_distribution[split] = dict(
            sorted(Counter(row["count_label"] for row in selected).items())
        )

    result: dict[str, object] = {
        "task": task_name,
        "kind": spec.kind,
        "description": spec.description,
        "classes": list(spec.classes),
        "total_rows": len(rows),
        "rows_by_split": {split: len(selected) for split, selected in splits.items()},
        "class_counts_by_split": {
            split: count_distribution(selected, task_name)
            for split, selected in splits.items()
        },
        "recording_groups_by_class_and_split": group_presence,
        "classes_missing_by_split": missing,
        "count_label_distribution_by_split": count_label_distribution,
    }

    if spec.kind == "multilabel":
        cooccurrence: dict[str, int] = defaultdict(int)
        cardinalities: Counter[int] = Counter()
        for row in rows:
            target = [int(value) for value in row["task_target_vector"].split("|")]
            active = [spec.classes[index] for index, value in enumerate(target) if value]
            cardinalities[len(active)] += 1
            cooccurrence["+".join(active)] += 1
        result["unique_type_cardinality"] = {
            str(key): value for key, value in sorted(cardinalities.items())
        }
        result["type_combinations"] = dict(
            sorted(cooccurrence.items(), key=lambda item: (-item[1], item[0]))
        )

    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit MELAUDIS traffic-status and vehicle-type classification tasks."
    )
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = {task_name: audit_task(args.metadata, task_name) for task_name in TASK_SPECS}

    summary_path = args.output_dir / "classification_task_audit.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    rows: list[dict[str, object]] = []
    for task_name, task_result in results.items():
        classes = task_result["classes"]
        counts_by_split = task_result["class_counts_by_split"]
        groups_by_split = task_result["recording_groups_by_class_and_split"]
        assert isinstance(classes, list)
        assert isinstance(counts_by_split, dict)
        assert isinstance(groups_by_split, dict)
        for split in ("train", "val", "test"):
            counts = counts_by_split[split]
            groups = groups_by_split[split]
            assert isinstance(counts, dict)
            assert isinstance(groups, dict)
            for class_name in classes:
                rows.append(
                    {
                        "task": task_name,
                        "kind": task_result["kind"],
                        "split": split,
                        "class": class_name,
                        "examples": counts[class_name],
                        "recording_groups": groups[class_name],
                        "missing": int(counts[class_name] == 0),
                    }
                )

    csv_path = args.output_dir / "classification_task_counts.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {summary_path}")
    print(f"Wrote {csv_path}")
    for task_name, result in results.items():
        print(f"\n{task_name}: {result['description']}")
        counts = result["class_counts_by_split"]
        for split in ("train", "val", "test"):
            print(f"  {split}: {counts[split]}")
        missing = result["classes_missing_by_split"]
        for split, class_names in missing.items():
            if class_names:
                print(f"  WARNING: {split} missing {class_names}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
