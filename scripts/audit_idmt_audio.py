from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import soundfile as sf


DEFAULT_INPUT_PATH = Path(
    "data/idmt/metadata/idmt_catalog.csv"
)

DEFAULT_OUTPUT_CSV = Path(
    "artifacts/audit/idmt_audio_audit.csv"
)

DEFAULT_OUTPUT_JSON = Path(
    "artifacts/audit/idmt_audio_summary.json"
)


def make_event_key(filename: str) -> str:
    """Remove microphone information from an IDMT filename."""
    stem = Path(filename).stem
    is_background = stem.endswith("-BG")

    if is_background:
        stem = stem[:-3]

    parts = stem.split("_")

    if len(parts) < 3:
        return filename

    # IDMT pairs the same event using ME and SE microphones.
    event_key = "_".join(parts[:-2])

    if is_background:
        event_key += "-BG"

    return event_key


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(
        newline="",
        encoding="utf-8",
    ) as handle:
        reader = csv.DictReader(handle)

        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")

        required = {
            "filename",
            "path",
            "vehicle_present",
            "microphone_type",
            "channels",
        }

        missing = required.difference(reader.fieldnames)

        if missing:
            raise ValueError(
                "Missing required fields: "
                + ", ".join(sorted(missing))
            )

        rows = list(reader)

    if not rows:
        raise ValueError(f"No rows found in {path}")

    return rows


def inspect_file(
    row: dict[str, str],
    *,
    full_read: bool,
) -> dict[str, object]:
    path = Path(row["path"])

    result: dict[str, object] = {
        "filename": row["filename"],
        "path": str(path),
        "vehicle_present": row["vehicle_present"],
        "vehicle_type": row.get("vehicle_type", ""),
        "location": row.get("location", ""),
        "weather": row.get("weather", ""),
        "microphone_type": row["microphone_type"],
        "metadata_channels": row["channels"],
        "eusipco_split": row.get("eusipco_split", ""),
        "event_key": make_event_key(row["filename"]),
        "status": "",
        "issues": "",
        "sample_rate_hz": "",
        "actual_channels": "",
        "frames": "",
        "frames_read": "",
        "duration_seconds": "",
        "format": "",
        "subtype": "",
        "endian": "",
        "nonfinite_samples": "",
    }

    if not path.exists():
        result["status"] = "error"
        result["issues"] = "file missing"
        return result

    issues: list[str] = []

    try:
        with sf.SoundFile(str(path), mode="r") as handle:
            sample_rate = int(handle.samplerate)
            channels = int(handle.channels)
            frames = int(len(handle))

            duration = (
                frames / sample_rate
                if sample_rate > 0
                else 0.0
            )

            result["sample_rate_hz"] = sample_rate
            result["actual_channels"] = channels
            result["frames"] = frames
            result["duration_seconds"] = round(duration, 6)
            result["format"] = handle.format
            result["subtype"] = handle.subtype
            result["endian"] = handle.endian

            if sample_rate <= 0:
                issues.append("invalid sample rate")

            if channels <= 0:
                issues.append("invalid channel count")

            if frames <= 0:
                issues.append("no audio frames")

            if full_read:
                frames_read = 0
                nonfinite_samples = 0

                while True:
                    block = handle.read(
                        65_536,
                        dtype="float32",
                        always_2d=True,
                    )

                    if block.shape[0] == 0:
                        break

                    frames_read += int(block.shape[0])
                    nonfinite_samples += int(
                        np.size(block)
                        - np.isfinite(block).sum()
                    )

                result["frames_read"] = frames_read
                result["nonfinite_samples"] = (
                    nonfinite_samples
                )

                if frames_read != frames:
                    issues.append(
                        "decoded frame count does not match header"
                    )

                if nonfinite_samples:
                    issues.append(
                        "non-finite audio samples"
                    )

    except Exception as exc:
        result["status"] = "error"
        result["issues"] = (
            f"{type(exc).__name__}: {exc}"
        )
        return result

    result["status"] = "warning" if issues else "ok"
    result["issues"] = "|".join(issues)

    return result


def summarize(
    results: list[dict[str, object]],
    *,
    full_read: bool,
) -> dict[str, object]:
    status_counts = Counter(
        str(row["status"])
        for row in results
    )

    successful = [
        row
        for row in results
        if row["status"] != "error"
    ]

    durations = [
        float(row["duration_seconds"])
        for row in successful
    ]

    event_counts = Counter(
        str(row["event_key"])
        for row in successful
    )

    recordings_per_event = Counter(
        str(count)
        for count in event_counts.values()
    )

    issue_counts: Counter[str] = Counter()

    for row in results:
        for issue in str(row["issues"]).split("|"):
            if issue:
                issue_counts[issue] += 1

    def count_field(field: str) -> dict[str, int]:
        return dict(
            Counter(
                str(row[field])
                for row in successful
            )
        )

    label_channel_counts = Counter(
        (
            str(row["vehicle_present"]),
            str(row["actual_channels"]),
        )
        for row in successful
    )

    microphone_label_counts = Counter(
        (
            str(row["microphone_type"]),
            str(row["vehicle_present"]),
        )
        for row in successful
    )

    errors = [
        {
            "filename": row["filename"],
            "error": row["issues"],
        }
        for row in results
        if row["status"] == "error"
    ]

    return {
        "total_rows": len(results),
        "full_audio_read": full_read,
        "status_counts": dict(status_counts),
        "error_count": len(errors),
        "first_errors": errors[:50],
        "sample_rate_counts": count_field(
            "sample_rate_hz"
        ),
        "actual_channel_counts": count_field(
            "actual_channels"
        ),
        "format_counts": count_field("format"),
        "subtype_counts": count_field("subtype"),
        "endian_counts": count_field("endian"),
        "duration_seconds": {
            "minimum": min(durations)
            if durations
            else None,
            "maximum": max(durations)
            if durations
            else None,
            "mean": (
                sum(durations) / len(durations)
                if durations
                else None
            ),
        },
        "label_by_actual_channels": {
            f"label={label},channels={channels}": count
            for (label, channels), count
            in sorted(label_channel_counts.items())
        },
        "microphone_by_label": {
            f"microphone={microphone},label={label}": count
            for (microphone, label), count
            in sorted(microphone_label_counts.items())
        },
        "unique_acoustic_events": len(event_counts),
        "recordings_per_event": dict(
            sorted(
                recordings_per_event.items(),
                key=lambda item: int(item[0]),
            )
        ),
        "issue_counts": dict(issue_counts),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Audit IDMT WAV files using SoundFile, including "
            "IEEE floating-point WAV recordings."
        )
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
    )

    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
    )

    parser.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_OUTPUT_JSON,
    )

    parser.add_argument(
        "--full-read",
        action="store_true",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=min(
            4,
            max(1, os.cpu_count() or 1),
        ),
    )

    args = parser.parse_args()

    rows = load_rows(args.input)

    if args.limit > 0:
        rows = rows[: args.limit]

    results: list[dict[str, object]] = []

    with ThreadPoolExecutor(
        max_workers=args.workers
    ) as executor:
        futures = [
            executor.submit(
                inspect_file,
                row,
                full_read=args.full_read,
            )
            for row in rows
        ]

        for completed, future in enumerate(
            as_completed(futures),
            start=1,
        ):
            results.append(future.result())

            if completed % 1_000 == 0:
                print(
                    f"Audited {completed}/{len(rows)} files",
                    flush=True,
                )

    results.sort(
        key=lambda row: str(row["filename"])
    )

    args.output_csv.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with args.output_csv.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(results[0].keys()),
        )

        writer.writeheader()
        writer.writerows(results)

    summary = summarize(
        results,
        full_read=args.full_read,
    )

    args.output_json.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output_json.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(
        f"Wrote {len(results)} rows to "
        f"{args.output_csv}"
    )

    print(
        f"Wrote summary to {args.output_json}"
    )

    print(
        "Status counts:",
        summary["status_counts"],
    )

    return 1 if summary["error_count"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
