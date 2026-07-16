from __future__ import annotations

import argparse
import csv
import random
import re
from collections import defaultdict
from pathlib import Path


DEFAULT_INPUT_PATH = Path(
    "data/metadata/melaudis_clean_labels_index.csv"
)

DEFAULT_OUTPUT_PATH = Path(
    "data/metadata/melaudis_recording_splits.csv"
)

SPLIT_NAMES = ("train", "val", "test")


def normalize_location(value: str) -> str:
    """Normalize location names for recording-group matching."""
    return re.sub(
        r"\s+",
        "",
        value.strip().casefold(),
    )


def extract_recording_date(filename: str) -> str:
    """Extract a YYYY-MM-DD date from a MELAUDIS filename."""
    match = re.search(
        r"\d{4}-\d{2}-\d{2}",
        filename,
    )

    return match.group(0) if match else ""


def make_recording_group(row: dict[str, str]) -> str:
    """Create a conservative location-and-date recording group."""
    location = normalize_location(
        row["street_or_location"]
    )

    date = extract_recording_date(
        row["filename"]
    )

    if not location:
        raise ValueError(
            f"Missing location for {row['filename']}"
        )

    if not date:
        raise ValueError(
            f"Missing recording date for {row['filename']}"
        )

    return f"{location}|{date}"


def load_rows(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    """Read metadata rows and their CSV field names."""
    with path.open(
        newline="",
        encoding="utf-8",
    ) as handle:
        reader = csv.DictReader(handle)

        if reader.fieldnames is None:
            raise ValueError(
                f"CSV has no header: {path}"
            )

        rows = list(reader)
        fieldnames = list(reader.fieldnames)

    if not rows:
        raise ValueError(
            f"CSV contains no rows: {path}"
        )

    required_fields = {
        "filename",
        "street_or_location",
        "vehicle_present",
    }

    missing_fields = required_fields.difference(
        fieldnames
    )

    if missing_fields:
        raise ValueError(
            "Missing required fields: "
            + ", ".join(sorted(missing_fields))
        )

    return rows, fieldnames


def build_group_statistics(
    rows: list[dict[str, str]],
) -> dict[str, dict[str, object]]:
    """Collect row indices and label counts for each recording group."""
    groups: dict[str, dict[str, object]] = defaultdict(
        lambda: {
            "row_indices": [],
            "total": 0,
            "vehicle": 0,
            "background": 0,
            "excluded": 0,
        }
    )

    for index, row in enumerate(rows):
        group_id = make_recording_group(row)
        group = groups[group_id]

        row_indices = group["row_indices"]
        assert isinstance(row_indices, list)
        row_indices.append(index)

        group["total"] = int(group["total"]) + 1

        vehicle_present = row["vehicle_present"].strip()

        if vehicle_present == "1":
            group["vehicle"] = int(group["vehicle"]) + 1
        elif vehicle_present == "0":
            group["background"] = (
                int(group["background"]) + 1
            )
        else:
            group["excluded"] = (
                int(group["excluded"]) + 1
            )

    return dict(groups)


def summarize_assignment(
    group_ids: list[str],
    groups: dict[str, dict[str, object]],
    assignment: dict[str, str],
) -> dict[str, dict[str, int]]:
    """Calculate label and group counts for an assignment."""
    summary = {
        split: {
            "total": 0,
            "vehicle": 0,
            "background": 0,
            "excluded": 0,
            "groups": 0,
        }
        for split in SPLIT_NAMES
    }

    for group_id in group_ids:
        split = assignment[group_id]
        group = groups[group_id]

        summary[split]["groups"] += 1

        for field in (
            "total",
            "vehicle",
            "background",
            "excluded",
        ):
            summary[split][field] += int(
                group[field]
            )

    return summary


def score_assignment(
    group_ids: list[str],
    groups: dict[str, dict[str, object]],
    assignment: dict[str, str],
    ratios: dict[str, float],
) -> float:
    """Score how closely an assignment matches the desired proportions."""
    summary = summarize_assignment(
        group_ids,
        groups,
        assignment,
    )

    # Every split must contain multiple independent recording groups.
    if summary["val"]["groups"] < 2:
        return float("inf")

    if summary["test"]["groups"] < 2:
        return float("inf")

    # Every split must contain both binary classes.
    for split in SPLIT_NAMES:
        if summary[split]["vehicle"] == 0:
            return float("inf")

        if summary[split]["background"] == 0:
            return float("inf")

    totals = {
        field: sum(
            summary[split][field]
            for split in SPLIT_NAMES
        )
        for field in (
            "total",
            "vehicle",
            "background",
            "excluded",
            "groups",
        )
    }

    metric_weights = {
        "total": 4.0,
        "vehicle": 3.0,
        "background": 3.0,
        "excluded": 1.0,
        "groups": 0.5,
    }

    score = 0.0

    for split in SPLIT_NAMES:
        for field, weight in metric_weights.items():
            target = totals[field] * ratios[split]
            actual = summary[split][field]

            relative_error = (
                actual - target
            ) / max(target, 1.0)

            score += weight * relative_error**2

    return score


def find_balanced_assignment(
    groups: dict[str, dict[str, object]],
    *,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
    iterations: int,
) -> tuple[dict[str, str], float]:
    """Search deterministically for a balanced group assignment."""
    ratios = {
        "train": train_ratio,
        "val": val_ratio,
        "test": test_ratio,
    }

    ratio_sum = sum(ratios.values())

    if abs(ratio_sum - 1.0) > 1e-9:
        raise ValueError(
            "Train, validation, and test ratios "
            f"must sum to 1.0; received {ratio_sum}"
        )

    if any(value <= 0 for value in ratios.values()):
        raise ValueError(
            "All split ratios must be greater than zero."
        )

    # Sorting makes the search reproducible regardless of CSV row order.
    group_ids = sorted(
        groups,
        key=lambda group_id: (
            -int(groups[group_id]["total"]),
            group_id,
        ),
    )

    rng = random.Random(seed)

    choices = list(SPLIT_NAMES)
    choice_weights = [
        ratios[split]
        for split in choices
    ]

    best_assignment: dict[str, str] | None = None
    best_score = float("inf")

    for _ in range(iterations):
        assignment = {
            group_id: rng.choices(
                choices,
                weights=choice_weights,
                k=1,
            )[0]
            for group_id in group_ids
        }

        score = score_assignment(
            group_ids,
            groups,
            assignment,
            ratios,
        )

        if score < best_score:
            best_score = score
            best_assignment = assignment

    if best_assignment is None:
        raise RuntimeError(
            "Could not find a valid recording-group split."
        )

    return best_assignment, best_score


def write_output(
    path: Path,
    rows: list[dict[str, str]],
    input_fieldnames: list[str],
    assignment: dict[str, str],
) -> None:
    """Write rows with recording-safe split information."""
    output_fieldnames = []

    for field in input_fieldnames:
        if field == "split":
            output_fieldnames.append(
                "provisional_clip_split"
            )
        else:
            output_fieldnames.append(field)

    output_fieldnames.extend(
        [
            "recording_group",
            "recording_split",
        ]
    )

    output_rows = []

    for row in rows:
        group_id = make_recording_group(row)

        output_row = {}

        for field, value in row.items():
            if field == "split":
                output_row[
                    "provisional_clip_split"
                ] = value
            else:
                output_row[field] = value

        output_row["recording_group"] = group_id
        output_row["recording_split"] = assignment[
            group_id
        ]

        output_rows.append(output_row)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=output_fieldnames,
        )

        writer.writeheader()
        writer.writerows(output_rows)


def validate_no_group_leakage(
    rows: list[dict[str, str]],
    assignment: dict[str, str],
) -> None:
    """Ensure every recording group belongs to exactly one split."""
    observed: dict[str, set[str]] = defaultdict(set)

    for row in rows:
        group_id = make_recording_group(row)
        observed[group_id].add(
            assignment[group_id]
        )

    leaking_groups = {
        group_id: splits
        for group_id, splits in observed.items()
        if len(splits) != 1
    }

    if leaking_groups:
        raise RuntimeError(
            "Recording-group leakage detected: "
            f"{leaking_groups}"
        )


def print_summary(
    groups: dict[str, dict[str, object]],
    assignment: dict[str, str],
    score: float,
) -> None:
    """Print split sizes and the assigned recording groups."""
    group_ids = sorted(groups)

    summary = summarize_assignment(
        group_ids,
        groups,
        assignment,
    )

    print(f"Optimization score: {score:.6f}")
    print(f"Recording groups: {len(groups)}")

    print(
        "\nsplit   rows  vehicle  background  "
        "excluded  groups"
    )

    for split in SPLIT_NAMES:
        values = summary[split]

        print(
            f"{split:5s} "
            f"{values['total']:6d} "
            f"{values['vehicle']:8d} "
            f"{values['background']:11d} "
            f"{values['excluded']:9d} "
            f"{values['groups']:7d}"
        )

    for split in SPLIT_NAMES:
        print(f"\n{split} recording groups:")

        assigned_groups = sorted(
            (
                group_id
                for group_id in group_ids
                if assignment[group_id] == split
            ),
            key=lambda group_id: (
                -int(groups[group_id]["total"]),
                group_id,
            ),
        )

        for group_id in assigned_groups:
            group = groups[group_id]

            print(
                f"  {int(group['total']):5d}  "
                f"{group_id}"
            )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Create leakage-resistant MELAUDIS train, "
            "validation, and test splits by recording group."
        )
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
    )

    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.70,
    )

    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.15,
    )

    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.15,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=100_000,
    )

    args = parser.parse_args()

    rows, fieldnames = load_rows(args.input)
    groups = build_group_statistics(rows)

    assignment, score = find_balanced_assignment(
        groups,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        iterations=args.iterations,
    )

    validate_no_group_leakage(
        rows,
        assignment,
    )

    write_output(
        args.output,
        rows,
        fieldnames,
        assignment,
    )

    print(
        f"Wrote {len(rows)} rows to {args.output}"
    )

    print_summary(
        groups,
        assignment,
        score,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())