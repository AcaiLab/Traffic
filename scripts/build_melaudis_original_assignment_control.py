from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


DEFAULT_OLD_SPLITS = Path(
    "data/metadata/melaudis_recording_splits.csv"
)
DEFAULT_DEDUP_INDEX = Path(
    "data/metadata/melaudis_deduplicated_labels_index.csv"
)
DEFAULT_RESPLIT = Path(
    "data/metadata/melaudis_recording_splits_deduplicated.csv"
)
DEFAULT_OUTPUT = Path(
    "data/metadata/"
    "melaudis_recording_splits_deduplicated_original_assignment.csv"
)
DEFAULT_COMPARISON = Path(
    "artifacts/audit/"
    "melaudis_split_assignment_comparison.csv"
)
DEFAULT_SUMMARY = Path(
    "artifacts/audit/"
    "melaudis_original_assignment_control_summary.json"
)


def read_csv(
    path: Path,
) -> tuple[list[dict[str, str]], list[str]]:
    with path.open(
        newline="",
        encoding="utf-8",
    ) as handle:
        reader = csv.DictReader(handle)

        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")

        rows = list(reader)
        fieldnames = list(reader.fieldnames)

    if not rows:
        raise ValueError(f"No rows found in {path}")

    return rows, fieldnames


def build_old_assignment(
    rows: list[dict[str, str]],
) -> tuple[
    dict[str, tuple[str, str]],
    dict[str, str],
]:
    required = {
        "relpath",
        "recording_group",
        "recording_split",
    }

    missing = required.difference(rows[0])

    if missing:
        raise ValueError(
            "Old split CSV is missing fields: "
            + ", ".join(sorted(missing))
        )

    by_relpath: dict[str, tuple[str, str]] = {}
    group_splits: dict[str, set[str]] = defaultdict(set)

    for row in rows:
        relpath = row["relpath"].strip()
        group = row["recording_group"].strip()
        split = row["recording_split"].strip()

        if not relpath or not group or not split:
            raise ValueError(
                "Old split CSV contains an empty relpath, "
                "recording_group, or recording_split."
            )

        if relpath in by_relpath:
            raise ValueError(
                f"Duplicate relpath in old split CSV: {relpath}"
            )

        by_relpath[relpath] = (group, split)
        group_splits[group].add(split)

    leaking = {
        group: sorted(splits)
        for group, splits in group_splits.items()
        if len(splits) != 1
    }

    if leaking:
        raise ValueError(
            "Old split CSV has recording-group leakage: "
            f"{leaking}"
        )

    group_assignment = {
        group: next(iter(splits))
        for group, splits in group_splits.items()
    }

    return by_relpath, group_assignment


def make_output_fieldnames(
    input_fieldnames: list[str],
) -> list[str]:
    output: list[str] = []

    for field in input_fieldnames:
        if field == "split":
            output.append("provisional_clip_split")
        elif field not in {
            "recording_group",
            "recording_split",
        }:
            output.append(field)

    output.extend(
        [
            "recording_group",
            "recording_split",
        ]
    )

    return output


def transfer_assignments(
    dedup_rows: list[dict[str, str]],
    old_by_relpath: dict[str, tuple[str, str]],
) -> list[dict[str, str]]:
    output_rows: list[dict[str, str]] = []
    missing_relpaths: list[str] = []

    for row in dedup_rows:
        relpath = row.get("relpath", "").strip()

        if relpath not in old_by_relpath:
            missing_relpaths.append(relpath)
            continue

        group, split = old_by_relpath[relpath]

        output_row: dict[str, str] = {}

        for field, value in row.items():
            if field == "split":
                output_row[
                    "provisional_clip_split"
                ] = value
            elif field not in {
                "recording_group",
                "recording_split",
            }:
                output_row[field] = value

        output_row["recording_group"] = group
        output_row["recording_split"] = split

        output_rows.append(output_row)

    if missing_relpaths:
        preview = missing_relpaths[:20]
        raise ValueError(
            f"{len(missing_relpaths)} deduplicated rows were not "
            f"found in the old split CSV. First values: {preview}"
        )

    return output_rows


def validate_output(
    rows: list[dict[str, str]],
) -> None:
    observed: dict[str, set[str]] = defaultdict(set)
    seen_relpaths: set[str] = set()

    for row in rows:
        relpath = row["relpath"]
        group = row["recording_group"]
        split = row["recording_split"]

        if relpath in seen_relpaths:
            raise ValueError(
                f"Duplicate output relpath: {relpath}"
            )

        seen_relpaths.add(relpath)
        observed[group].add(split)

    leaking = {
        group: sorted(splits)
        for group, splits in observed.items()
        if len(splits) != 1
    }

    if leaking:
        raise ValueError(
            "Transferred output has recording-group leakage: "
            f"{leaking}"
        )


def summarize_rows(
    rows: list[dict[str, str]],
) -> dict[str, dict[str, int]]:
    summary: dict[str, dict[str, int]] = {}

    for split in ("train", "val", "test"):
        selected = [
            row
            for row in rows
            if row["recording_split"] == split
        ]

        summary[split] = {
            "rows": len(selected),
            "vehicle": sum(
                row.get("vehicle_present", "").strip() == "1"
                for row in selected
            ),
            "background": sum(
                row.get("vehicle_present", "").strip() == "0"
                for row in selected
            ),
            "excluded": sum(
                row.get("vehicle_present", "").strip()
                not in {"0", "1"}
                for row in selected
            ),
            "groups": len(
                {
                    row["recording_group"]
                    for row in selected
                }
            ),
        }

    return summary


def load_group_assignment(
    path: Path,
) -> dict[str, str]:
    rows, _ = read_csv(path)

    required = {
        "recording_group",
        "recording_split",
    }

    missing = required.difference(rows[0])

    if missing:
        raise ValueError(
            f"{path} is missing fields: "
            + ", ".join(sorted(missing))
        )

    observed: dict[str, set[str]] = defaultdict(set)

    for row in rows:
        observed[row["recording_group"]].add(
            row["recording_split"]
        )

    leaking = {
        group: sorted(splits)
        for group, splits in observed.items()
        if len(splits) != 1
    }

    if leaking:
        raise ValueError(
            f"{path} has group leakage: {leaking}"
        )

    return {
        group: next(iter(splits))
        for group, splits in observed.items()
    }


def write_comparison(
    path: Path,
    *,
    old_assignment: dict[str, str],
    new_assignment: dict[str, str],
    output_rows: list[dict[str, str]],
) -> int:
    row_counts = Counter(
        row["recording_group"]
        for row in output_rows
    )

    groups = sorted(
        set(old_assignment)
        | set(new_assignment)
    )

    comparison_rows: list[dict[str, object]] = []

    changed = 0

    for group in groups:
        old_split = old_assignment.get(group, "")
        new_split = new_assignment.get(group, "")
        is_changed = (
            bool(old_split)
            and bool(new_split)
            and old_split != new_split
        )

        changed += int(is_changed)

        comparison_rows.append(
            {
                "recording_group": group,
                "deduplicated_rows": row_counts.get(
                    group,
                    0,
                ),
                "old_split": old_split,
                "new_split": new_split,
                "changed": int(is_changed),
            }
        )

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
            fieldnames=[
                "recording_group",
                "deduplicated_rows",
                "old_split",
                "new_split",
                "changed",
            ],
        )

        writer.writeheader()
        writer.writerows(comparison_rows)

    return changed


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Create a controlled deduplicated MELAUDIS split that "
            "preserves the original recording-group assignment. "
            "This isolates deduplication from split reassignment."
        )
    )

    parser.add_argument(
        "--old-splits",
        type=Path,
        default=DEFAULT_OLD_SPLITS,
    )

    parser.add_argument(
        "--deduplicated-index",
        type=Path,
        default=DEFAULT_DEDUP_INDEX,
    )

    parser.add_argument(
        "--resplit",
        type=Path,
        default=DEFAULT_RESPLIT,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    parser.add_argument(
        "--comparison",
        type=Path,
        default=DEFAULT_COMPARISON,
    )

    parser.add_argument(
        "--summary",
        type=Path,
        default=DEFAULT_SUMMARY,
    )

    args = parser.parse_args()

    old_rows, _ = read_csv(args.old_splits)

    (
        old_by_relpath,
        old_group_assignment,
    ) = build_old_assignment(old_rows)

    dedup_rows, dedup_fieldnames = read_csv(
        args.deduplicated_index
    )

    output_rows = transfer_assignments(
        dedup_rows,
        old_by_relpath,
    )

    validate_output(output_rows)

    output_fieldnames = make_output_fieldnames(
        dedup_fieldnames
    )

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with args.output.open(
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

    new_group_assignment = load_group_assignment(
        args.resplit
    )

    changed_groups = write_comparison(
        args.comparison,
        old_assignment=old_group_assignment,
        new_assignment=new_group_assignment,
        output_rows=output_rows,
    )

    split_summary = summarize_rows(output_rows)

    summary = {
        "purpose": (
            "Controlled ablation: deduplicated rows with the "
            "original recording-group split assignment."
        ),
        "old_split_rows": len(old_rows),
        "deduplicated_rows": len(dedup_rows),
        "output_rows": len(output_rows),
        "recording_groups": len(
            {
                row["recording_group"]
                for row in output_rows
            }
        ),
        "groups_changed_by_rebuilt_split": (
            changed_groups
        ),
        "split_summary": split_summary,
        "output": str(args.output),
        "comparison": str(args.comparison),
    }

    args.summary.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.summary.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(
        f"Wrote {len(output_rows)} rows to "
        f"{args.output}"
    )
    print(
        "Recording groups changed by rebuilt split:",
        changed_groups,
    )

    print(
        "\nsplit   rows  vehicle  background  "
        "excluded  groups"
    )

    for split in ("train", "val", "test"):
        values = split_summary[split]

        print(
            f"{split:5s} "
            f"{values['rows']:6d} "
            f"{values['vehicle']:8d} "
            f"{values['background']:11d} "
            f"{values['excluded']:9d} "
            f"{values['groups']:7d}"
        )

    print(
        f"\nWrote comparison to "
        f"{args.comparison}"
    )
    print(
        f"Wrote summary to "
        f"{args.summary}"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
