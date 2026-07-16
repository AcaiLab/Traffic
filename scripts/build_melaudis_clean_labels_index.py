from __future__ import annotations

import argparse
import csv
import hashlib
import re
from collections import Counter
from pathlib import Path

# Support both:
#   python scripts/build_melaudis_clean_labels_index.py
#   python -m scripts.build_melaudis_clean_labels_index
if __package__:
    from .melaudis_labels import (
        parse_melaudis_labels,
        tokenize_filename,
    )
else:
    from melaudis_labels import (
        parse_melaudis_labels,
        tokenize_filename,
    )


DEFAULT_DATA_DIR = Path("data/extracted")
DEFAULT_OUT_PATH = Path(
    "data/metadata/melaudis_clean_labels_index.csv"
)

AUDIO_EXTENSIONS = {
    ".wav",
    ".wave",
    ".flac",
    ".mp3",
    ".m4a",
    ".aac",
}

STATUS_TOKENS = {"FF", "TJN", "TJF", "IDLING"}
HEAVY_TYPES = {"Bus", "Truck"}


def stable_split(relpath: str) -> str:
    """Create a deterministic provisional clip-level split.

    This is retained for compatibility with the original index. It should not
    be used for final evaluation because adjacent clips from one recording can
    end up in different splits.
    """
    value = int(
        hashlib.sha1(relpath.encode("utf-8")).hexdigest()[:8],
        16,
    ) % 100

    if value < 70:
        return "train"

    if value < 85:
        return "val"

    return "test"


def find_status_token(tokens: list[str]) -> str | None:
    """Return the first traffic-status token in a filename."""
    return next(
        (
            token
            for token in tokens
            if token.upper() in STATUS_TOKENS
        ),
        None,
    )


def extract_direction(tokens: list[str]) -> str:
    """Extract RL or LR direction when present."""
    return next(
        (
            token.upper()
            for token in tokens
            if token.upper() in {"RL", "LR"}
        ),
        "",
    )


def extract_lanes(tokens: list[str]) -> str:
    """Extract lane labels such as L1, L2, or L3."""
    return ",".join(
        token.upper()
        for token in tokens
        if re.fullmatch(
            r"L[123]+",
            token,
            flags=re.IGNORECASE,
        )
    )


def extract_location(
    tokens: list[str],
    *,
    is_background: bool,
) -> str:
    """Infer the street or recording location from the filename."""
    if not tokens:
        return ""

    if is_background:
        if tokens[0].upper() == "BG" and len(tokens) > 1:
            return tokens[1]

        return ""

    status_token = find_status_token(tokens)

    if status_token is None:
        return ""

    status_index = tokens.index(status_token)

    if status_index > 0:
        return tokens[status_index - 1]

    return ""


def primary_vehicle_type(
    vehicle_types: tuple[str, ...],
    *,
    is_background: bool,
) -> str:
    """Create a single vehicle-type summary label."""
    if is_background:
        return "BG"

    if len(vehicle_types) == 1:
        return vehicle_types[0]

    if len(vehicle_types) > 1:
        return "multi"

    return ""


def coarse_vehicle_type(
    vehicle_types: tuple[str, ...],
    *,
    is_background: bool,
) -> str:
    """Create a coarse vehicle-type label."""
    if is_background:
        return "BG"

    if len(vehicle_types) > 1:
        return "multi"

    if len(vehicle_types) == 1:
        vehicle_type = vehicle_types[0]

        if vehicle_type in HEAVY_TYPES:
            return "Heavy"

        return vehicle_type

    return ""


def csv_value(value: int | None) -> int | str:
    """Represent a nullable integer as a blank CSV cell."""
    return "" if value is None else value


def parse_audio(root: Path, path: Path) -> dict[str, object]:
    """Create one clean-label metadata row for an audio file."""
    labels = parse_melaudis_labels(path)
    tokens = tokenize_filename(path)

    relpath = path.relative_to(root).as_posix()

    is_idling = any(
        token.upper() == "IDLING"
        for token in tokens
    )

    if labels.is_background:
        traffic_state = "BG"
    elif is_idling:
        traffic_state = "Idling"
    else:
        traffic_state = "Moving"

    vehicle_type_primary = primary_vehicle_type(
        labels.vehicle_types,
        is_background=labels.is_background,
    )

    vehicle_type_coarse = coarse_vehicle_type(
        labels.vehicle_types,
        is_background=labels.is_background,
    )

    return {
        "relpath": relpath,
        "path": str(path),
        "filename": path.name,
        "section": (
            "background"
            if labels.is_background
            else "vehicles"
        ),
        "split": stable_split(relpath),
        "traffic_status": labels.traffic_status,
        "traffic_state": traffic_state,
        "is_background": int(labels.is_background),
        "vehicle_present": csv_value(
            labels.vehicle_present
        ),
        "vehicle_count": csv_value(
            labels.vehicle_count
        ),
        "count_label": labels.count_label,
        "vehicle_types": "|".join(
            labels.vehicle_types
        ),
        "vehicle_type_primary": vehicle_type_primary,
        "vehicle_type_coarse": vehicle_type_coarse,
        "direction": extract_direction(tokens),
        "lanes": extract_lanes(tokens),
        "street_or_location": extract_location(
            tokens,
            is_background=labels.is_background,
        ),
        "parse_ok": int(labels.parse_ok),
        "parse_warnings": "|".join(
            labels.parse_warnings
        ),
        "tokens": "|".join(tokens),
    }


def print_summary(rows: list[dict[str, object]]) -> None:
    """Print label counts for validation."""
    count_labels = Counter(
        str(row["count_label"]) or "<missing>"
        for row in rows
    )

    traffic_statuses = Counter(
        str(row["traffic_status"]) or "<missing>"
        for row in rows
    )

    vehicle_presence = Counter(
        (
            str(row["vehicle_present"])
            if row["vehicle_present"] != ""
            else "<excluded>"
        )
        for row in rows
    )

    parse_failures = sum(
        int(row["parse_ok"]) == 0
        for row in rows
    )

    warning_rows = sum(
        bool(row["parse_warnings"])
        for row in rows
    )

    print(f"Total rows: {len(rows)}")
    print(f"Parse failures: {parse_failures}")
    print(f"Rows with warnings: {warning_rows}")

    print("Counts by count_label:")
    for label, count in count_labels.most_common():
        print(f"  {label}: {count}")

    print("Counts by traffic_status:")
    for label, count in traffic_statuses.most_common():
        print(f"  {label}: {count}")

    print("Counts by vehicle_present:")
    for label, count in vehicle_presence.most_common():
        print(f"  {label}: {count}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Build a MELAUDIS metadata index using the shared "
            "clean-label parser."
        )
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_PATH,
    )

    args = parser.parse_args()

    audio_paths = sorted(
        path
        for path in args.data_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in AUDIO_EXTENSIONS
    )

    if not audio_paths:
        raise SystemExit(
            f"No audio files found under {args.data_dir}"
        )

    rows = [
        parse_audio(args.data_dir, path)
        for path in audio_paths
    ]

    args.out.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with args.out.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {args.out}")
    print_summary(rows)

    print(
        "Note: the split column is provisional and clip-level. "
        "Use recording-group-aware splits for final experiments."
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())