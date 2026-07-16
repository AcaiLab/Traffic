from __future__ import annotations

import argparse
import csv
import json
import os
import wave
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


DEFAULT_INPUT_PATH = Path(
    "data/metadata/melaudis_recording_splits.csv"
)

DEFAULT_DATA_ROOT = Path("data/extracted")

DEFAULT_OUTPUT_CSV = Path(
    "artifacts/audit/melaudis_audio_audit.csv"
)

DEFAULT_OUTPUT_JSON = Path(
    "artifacts/audit/melaudis_audio_summary.json"
)


def load_rows(path: Path) -> list[dict[str, str]]:
    """Load metadata rows from the recording-safe split CSV."""
    with path.open(
        newline="",
        encoding="utf-8",
    ) as handle:
        reader = csv.DictReader(handle)

        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")

        rows = list(reader)

    if not rows:
        raise ValueError(f"CSV contains no rows: {path}")

    required = {
        "filename",
        "relpath",
        "recording_group",
        "recording_split",
        "count_label",
        "vehicle_present",
    }

    missing = required.difference(reader.fieldnames)

    if missing:
        raise ValueError(
            "Missing required CSV columns: "
            + ", ".join(sorted(missing))
        )

    return rows


def resolve_audio_path(
    row: dict[str, str],
    data_root: Path,
) -> Path:
    """Resolve an audio path using the CSV path or relative path."""
    candidates: list[Path] = []

    stored_path = row.get("path", "").strip()

    if stored_path:
        candidates.append(Path(stored_path))

    relpath = row.get("relpath", "").strip()

    if relpath:
        candidates.append(data_root / Path(relpath))

    for candidate in candidates:
        if candidate.exists():
            return candidate

    if candidates:
        return candidates[0]

    return data_root / row["filename"]


def read_all_frames(
    handle: wave.Wave_read,
    *,
    channels: int,
    sample_width: int,
    chunk_frames: int = 65_536,
) -> int:
    """Read the entire WAV payload without storing it in memory."""
    frame_size = channels * sample_width

    if frame_size <= 0:
        return 0

    frames_read = 0

    while True:
        payload = handle.readframes(chunk_frames)

        if not payload:
            break

        frames_read += len(payload) // frame_size

    return frames_read


def inspect_audio(
    row: dict[str, str],
    *,
    data_root: Path,
    full_read: bool,
    min_duration: float,
    max_duration: float,
) -> dict[str, object]:
    """Inspect one WAV file and return its audit result."""
    audio_path = resolve_audio_path(row, data_root)

    result: dict[str, object] = {
        "filename": row["filename"],
        "relpath": row["relpath"],
        "resolved_path": str(audio_path),
        "recording_group": row["recording_group"],
        "recording_split": row["recording_split"],
        "count_label": row["count_label"],
        "vehicle_present": row["vehicle_present"],
        "status": "",
        "issues": "",
        "exists": int(audio_path.exists()),
        "file_size_bytes": "",
        "channels": "",
        "sample_rate_hz": "",
        "sample_width_bytes": "",
        "frame_count": "",
        "frames_read": "",
        "duration_seconds": "",
        "compression_type": "",
        "compression_name": "",
    }

    issues: list[str] = []

    if not audio_path.exists():
        result["status"] = "error"
        result["issues"] = "file missing"
        return result

    try:
        result["file_size_bytes"] = audio_path.stat().st_size

        with wave.open(str(audio_path), "rb") as handle:
            channels = handle.getnchannels()
            sample_rate = handle.getframerate()
            sample_width = handle.getsampwidth()
            frame_count = handle.getnframes()
            compression_type = handle.getcomptype()
            compression_name = handle.getcompname()

            duration = (
                frame_count / sample_rate
                if sample_rate > 0
                else 0.0
            )

            result["channels"] = channels
            result["sample_rate_hz"] = sample_rate
            result["sample_width_bytes"] = sample_width
            result["frame_count"] = frame_count
            result["duration_seconds"] = round(duration, 6)
            result["compression_type"] = compression_type
            result["compression_name"] = compression_name

            if channels <= 0:
                issues.append("invalid channel count")

            if sample_rate <= 0:
                issues.append("invalid sample rate")

            if sample_width <= 0:
                issues.append("invalid sample width")

            if frame_count <= 0:
                issues.append("no audio frames")

            if duration < min_duration:
                issues.append("duration below expected range")

            if duration > max_duration:
                issues.append("duration above expected range")

            if full_read:
                frames_read = read_all_frames(
                    handle,
                    channels=channels,
                    sample_width=sample_width,
                )

                result["frames_read"] = frames_read

                if frames_read != frame_count:
                    issues.append(
                        "decoded frame count does not match header"
                    )

    except (OSError, EOFError, wave.Error) as exc:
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
    """Create a JSON-serializable audit summary."""
    durations = [
        float(result["duration_seconds"])
        for result in results
        if result["duration_seconds"] != ""
    ]

    status_counts = Counter(
        str(result["status"])
        for result in results
    )

    sample_rate_counts = Counter(
        str(result["sample_rate_hz"])
        for result in results
        if result["sample_rate_hz"] != ""
    )

    channel_counts = Counter(
        str(result["channels"])
        for result in results
        if result["channels"] != ""
    )

    sample_width_counts = Counter(
        str(result["sample_width_bytes"])
        for result in results
        if result["sample_width_bytes"] != ""
    )

    compression_counts = Counter(
        str(result["compression_type"])
        for result in results
        if result["compression_type"] != ""
    )

    split_counts = Counter(
        str(result["recording_split"])
        for result in results
    )

    issue_counts: Counter[str] = Counter()

    for result in results:
        for issue in str(result["issues"]).split("|"):
            if issue:
                issue_counts[issue] += 1

    duration_summary: dict[str, float | None]

    if durations:
        duration_summary = {
            "minimum": min(durations),
            "maximum": max(durations),
            "mean": sum(durations) / len(durations),
        }
    else:
        duration_summary = {
            "minimum": None,
            "maximum": None,
            "mean": None,
        }

    return {
        "total_rows": len(results),
        "full_audio_read": full_read,
        "status_counts": dict(status_counts),
        "recording_split_counts": dict(split_counts),
        "sample_rate_counts": dict(sample_rate_counts),
        "channel_counts": dict(channel_counts),
        "sample_width_counts": dict(sample_width_counts),
        "compression_counts": dict(compression_counts),
        "duration_seconds": duration_summary,
        "issue_counts": dict(issue_counts),
    }


def write_csv(
    path: Path,
    results: list[dict[str, object]],
) -> None:
    """Write detailed per-file audit results."""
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
            fieldnames=list(results[0].keys()),
        )

        writer.writeheader()
        writer.writerows(results)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Open and validate MELAUDIS WAV files using "
            "the recording-safe metadata index."
        )
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
    )

    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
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
        help=(
            "Read every audio frame instead of checking "
            "only the WAV header."
        ),
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Audit only the first N rows; zero means all rows.",
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, max(1, os.cpu_count() or 1)),
    )

    parser.add_argument(
        "--min-duration",
        type=float,
        default=1.5,
    )

    parser.add_argument(
        "--max-duration",
        type=float,
        default=2.5,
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
                inspect_audio,
                row,
                data_root=args.data_root,
                full_read=args.full_read,
                min_duration=args.min_duration,
                max_duration=args.max_duration,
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
        key=lambda result: (
            str(result["recording_split"]),
            str(result["relpath"]),
        )
    )

    write_csv(args.output_csv, results)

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
        f"Wrote {len(results)} audit rows to "
        f"{args.output_csv}"
    )

    print(
        f"Wrote summary to {args.output_json}"
    )

    print(
        "Status counts:",
        summary["status_counts"],
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())