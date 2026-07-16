from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


DEFAULT_INPUT_PATH = Path(
    "data/metadata/melaudis_clean_labels_index.csv"
)
DEFAULT_DUPLICATE_CSV = Path(
    "artifacts/audit/melaudis_duplicate_groups.csv"
)
DEFAULT_OUTPUT_PATH = Path(
    "data/metadata/melaudis_deduplicated_labels_index.csv"
)
DEFAULT_REPORT_PATH = Path(
    "artifacts/audit/melaudis_deduplication_report.csv"
)
DEFAULT_SUMMARY_PATH = Path(
    "artifacts/audit/melaudis_deduplication_summary.json"
)

CORE_LABEL_FIELDS = (
    "is_background",
    "vehicle_present",
    "vehicle_count",
    "count_label",
)

DESCRIPTIVE_LABEL_FIELDS = (
    "traffic_status",
    "traffic_state",
    "vehicle_types",
    "vehicle_type_primary",
    "vehicle_type_coarse",
    "direction",
    "lanes",
    "street_or_location",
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


def load_canonical_duplicate_groups(
    path: Path,
) -> dict[str, list[str]]:
    rows, fieldnames = read_csv(path)

    required = {
        "hash_type",
        "hash",
        "relpath",
    }

    missing = required.difference(fieldnames)

    if missing:
        raise ValueError(
            "Duplicate CSV is missing required columns: "
            + ", ".join(sorted(missing))
        )

    groups: dict[str, list[str]] = defaultdict(list)

    for row in rows:
        if row["hash_type"] != "canonical_mono_audio":
            continue

        hash_value = row["hash"].strip()
        relpath = row["relpath"].strip()

        if not hash_value or not relpath:
            raise ValueError(
                "Canonical duplicate row has an empty hash or relpath."
            )

        groups[hash_value].append(relpath)

    normalized: dict[str, list[str]] = {}

    for hash_value, relpaths in groups.items():
        unique_relpaths = sorted(set(relpaths))

        if len(unique_relpaths) < 2:
            raise ValueError(
                "Canonical duplicate group unexpectedly contains fewer "
                f"than two files: {hash_value}"
            )

        normalized[hash_value] = unique_relpaths

    return normalized


def unique_values(
    rows: list[dict[str, str]],
    field: str,
) -> list[str]:
    return sorted(
        {
            row.get(field, "").strip()
            for row in rows
        }
    )


def serialize_values(
    values: dict[str, list[str]],
) -> str:
    return json.dumps(
        values,
        sort_keys=True,
        separators=(",", ":"),
    )


def write_report(
    path: Path,
    rows: list[dict[str, object]],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = [
        "canonical_group",
        "canonical_mono_sha256",
        "files_in_group",
        "group_action",
        "row_action",
        "core_label_conflict",
        "descriptive_label_conflict",
        "core_label_values",
        "descriptive_label_values",
        "relpath",
        "filename",
        "section",
        "is_background",
        "vehicle_present",
        "vehicle_count",
        "count_label",
        "traffic_status",
        "traffic_state",
        "vehicle_types",
        "vehicle_type_primary",
        "vehicle_type_coarse",
        "direction",
        "lanes",
        "street_or_location",
    ]

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)


def write_output(
    path: Path,
    rows: list[dict[str, str]],
    fieldnames: list[str],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_fieldnames = list(fieldnames)

    for field in (
        "canonical_duplicate_hash",
        "canonical_duplicate_group_size",
        "deduplication_action",
    ):
        if field not in output_fieldnames:
            output_fieldnames.append(field)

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
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Build a conservative MELAUDIS index by removing every "
            "label-conflicting canonical duplicate group and collapsing "
            "each fully consistent duplicate group to one representative."
        )
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
    )

    parser.add_argument(
        "--duplicate-csv",
        type=Path,
        default=DEFAULT_DUPLICATE_CSV,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
    )

    parser.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_REPORT_PATH,
    )

    parser.add_argument(
        "--summary",
        type=Path,
        default=DEFAULT_SUMMARY_PATH,
    )

    args = parser.parse_args()

    rows, fieldnames = read_csv(args.input)

    required_input_fields = {
        "relpath",
        "filename",
        *CORE_LABEL_FIELDS,
        *DESCRIPTIVE_LABEL_FIELDS,
    }

    missing_input_fields = required_input_fields.difference(
        fieldnames
    )

    if missing_input_fields:
        raise ValueError(
            "Input metadata is missing required columns: "
            + ", ".join(sorted(missing_input_fields))
        )

    rows_by_relpath: dict[str, dict[str, str]] = {}

    for row in rows:
        relpath = row["relpath"].strip()

        if not relpath:
            raise ValueError(
                "Input metadata contains an empty relpath."
            )

        if relpath in rows_by_relpath:
            raise ValueError(
                f"Input metadata contains duplicate relpath: {relpath}"
            )

        rows_by_relpath[relpath] = row

    duplicate_groups = load_canonical_duplicate_groups(
        args.duplicate_csv
    )

    all_duplicate_relpaths: set[str] = set()
    excluded_conflict_relpaths: set[str] = set()
    representative_by_relpath: dict[
        str,
        tuple[str, int],
    ] = {}

    report_rows: list[dict[str, object]] = []

    core_conflict_groups = 0
    descriptive_conflict_groups = 0
    any_conflict_groups = 0
    consistent_groups_collapsed = 0

    for group_number, (
        hash_value,
        relpaths,
    ) in enumerate(
        sorted(duplicate_groups.items()),
        start=1,
    ):
        missing_relpaths = [
            relpath
            for relpath in relpaths
            if relpath not in rows_by_relpath
        ]

        if missing_relpaths:
            raise ValueError(
                "Duplicate audit references relpaths missing from "
                f"{args.input}: {missing_relpaths}"
            )

        overlap = all_duplicate_relpaths.intersection(
            relpaths
        )

        if overlap:
            raise ValueError(
                "A relpath appears in more than one canonical "
                f"duplicate group: {sorted(overlap)}"
            )

        all_duplicate_relpaths.update(relpaths)

        group_rows = [
            rows_by_relpath[relpath]
            for relpath in relpaths
        ]

        core_values = {
            field: unique_values(group_rows, field)
            for field in CORE_LABEL_FIELDS
        }

        descriptive_values = {
            field: unique_values(group_rows, field)
            for field in DESCRIPTIVE_LABEL_FIELDS
        }

        core_conflict = any(
            len(values) > 1
            for values in core_values.values()
        )

        descriptive_conflict = any(
            len(values) > 1
            for values in descriptive_values.values()
        )

        any_conflict = (
            core_conflict
            or descriptive_conflict
        )

        if core_conflict:
            core_conflict_groups += 1

        if descriptive_conflict:
            descriptive_conflict_groups += 1

        if any_conflict:
            any_conflict_groups += 1
            group_action = (
                "exclude_entire_conflicting_group"
            )
            excluded_conflict_relpaths.update(
                relpaths
            )
            representative_relpath = None
        else:
            consistent_groups_collapsed += 1
            group_action = (
                "keep_one_consistent_representative"
            )
            representative_relpath = min(relpaths)
            representative_by_relpath[
                representative_relpath
            ] = (
                hash_value,
                len(relpaths),
            )

        core_values_text = serialize_values(
            core_values
        )

        descriptive_values_text = serialize_values(
            descriptive_values
        )

        for relpath in relpaths:
            row = rows_by_relpath[relpath]

            if any_conflict:
                row_action = (
                    "exclude_conflicting_duplicate"
                )
            elif relpath == representative_relpath:
                row_action = (
                    "keep_consistent_representative"
                )
            else:
                row_action = (
                    "remove_redundant_duplicate"
                )

            report_rows.append(
                {
                    "canonical_group": group_number,
                    "canonical_mono_sha256": (
                        hash_value
                    ),
                    "files_in_group": len(relpaths),
                    "group_action": group_action,
                    "row_action": row_action,
                    "core_label_conflict": int(
                        core_conflict
                    ),
                    "descriptive_label_conflict": int(
                        descriptive_conflict
                    ),
                    "core_label_values": (
                        core_values_text
                    ),
                    "descriptive_label_values": (
                        descriptive_values_text
                    ),
                    "relpath": relpath,
                    "filename": row.get(
                        "filename",
                        "",
                    ),
                    "section": row.get(
                        "section",
                        "",
                    ),
                    "is_background": row.get(
                        "is_background",
                        "",
                    ),
                    "vehicle_present": row.get(
                        "vehicle_present",
                        "",
                    ),
                    "vehicle_count": row.get(
                        "vehicle_count",
                        "",
                    ),
                    "count_label": row.get(
                        "count_label",
                        "",
                    ),
                    "traffic_status": row.get(
                        "traffic_status",
                        "",
                    ),
                    "traffic_state": row.get(
                        "traffic_state",
                        "",
                    ),
                    "vehicle_types": row.get(
                        "vehicle_types",
                        "",
                    ),
                    "vehicle_type_primary": row.get(
                        "vehicle_type_primary",
                        "",
                    ),
                    "vehicle_type_coarse": row.get(
                        "vehicle_type_coarse",
                        "",
                    ),
                    "direction": row.get(
                        "direction",
                        "",
                    ),
                    "lanes": row.get(
                        "lanes",
                        "",
                    ),
                    "street_or_location": row.get(
                        "street_or_location",
                        "",
                    ),
                }
            )

    write_report(
        args.report,
        report_rows,
    )

    output_rows: list[dict[str, str]] = []
    redundant_duplicates_removed = 0

    for row in rows:
        relpath = row["relpath"].strip()

        if relpath in excluded_conflict_relpaths:
            continue

        if (
            relpath in all_duplicate_relpaths
            and relpath not in representative_by_relpath
        ):
            redundant_duplicates_removed += 1
            continue

        output_row = dict(row)

        if relpath in representative_by_relpath:
            hash_value, group_size = (
                representative_by_relpath[relpath]
            )

            output_row[
                "canonical_duplicate_hash"
            ] = hash_value

            output_row[
                "canonical_duplicate_group_size"
            ] = str(group_size)

            output_row[
                "deduplication_action"
            ] = "kept_consistent_representative"
        else:
            output_row[
                "canonical_duplicate_hash"
            ] = ""

            output_row[
                "canonical_duplicate_group_size"
            ] = ""

            output_row[
                "deduplication_action"
            ] = "unique_audio"

        output_rows.append(output_row)

    conflict_rows_excluded = len(
        excluded_conflict_relpaths
    )

    total_rows_removed = (
        len(rows) - len(output_rows)
    )

    expected_removed = (
        conflict_rows_excluded
        + redundant_duplicates_removed
    )

    if total_rows_removed != expected_removed:
        raise RuntimeError(
            "Internal row-removal accounting mismatch: "
            f"{total_rows_removed} != {expected_removed}"
        )

    write_output(
        args.output,
        output_rows,
        fieldnames,
    )

    summary = {
        "policy": (
            "Exclude every canonical duplicate group with any "
            "core or descriptive metadata conflict; otherwise "
            "keep one deterministic representative."
        ),
        "input_rows": len(rows),
        "canonical_duplicate_groups": len(
            duplicate_groups
        ),
        "rows_in_canonical_duplicate_groups": len(
            all_duplicate_relpaths
        ),
        "core_label_conflict_groups": (
            core_conflict_groups
        ),
        "descriptive_label_conflict_groups": (
            descriptive_conflict_groups
        ),
        "any_conflict_groups_excluded": (
            any_conflict_groups
        ),
        "rows_excluded_due_to_conflict": (
            conflict_rows_excluded
        ),
        "consistent_duplicate_groups_collapsed": (
            consistent_groups_collapsed
        ),
        "redundant_duplicate_rows_removed": (
            redundant_duplicates_removed
        ),
        "total_rows_removed": total_rows_removed,
        "output_rows": len(output_rows),
        "output_written": True,
        "output": str(args.output),
        "report": str(args.report),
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
        f"Wrote {len(output_rows)} conservative "
        f"deduplicated rows to {args.output}"
    )
    print(
        "Conflict groups excluded:",
        any_conflict_groups,
    )
    print(
        "Rows excluded due to conflicts:",
        conflict_rows_excluded,
    )
    print(
        "Consistent duplicate groups collapsed:",
        consistent_groups_collapsed,
    )
    print(
        "Redundant duplicate rows removed:",
        redundant_duplicates_removed,
    )
    print(
        "Total rows removed:",
        total_rows_removed,
    )
    print(
        f"Wrote detailed report to {args.report}"
    )
    print(
        f"Wrote summary to {args.summary}"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
