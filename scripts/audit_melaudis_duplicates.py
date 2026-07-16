from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import wave
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np


DEFAULT_INPUT_PATH = Path("data/metadata/melaudis_recording_splits.csv")
DEFAULT_DATA_ROOT = Path("data/extracted")
DEFAULT_OUTPUT_CSV = Path("artifacts/audit/melaudis_duplicate_groups.csv")
DEFAULT_OUTPUT_JSON = Path("artifacts/audit/melaudis_duplicate_summary.json")


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")

        required = {
            "filename",
            "relpath",
            "path",
            "recording_group",
            "recording_split",
        }
        missing = required.difference(reader.fieldnames)
        if missing:
            raise ValueError(
                "Missing required columns: " + ", ".join(sorted(missing))
            )

        rows = list(reader)

    if not rows:
        raise ValueError(f"No rows found in {path}")
    return rows


def resolve_audio_path(row: dict[str, str], data_root: Path) -> Path:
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

    raise ValueError(f"No usable path for {row.get('filename', '<unknown>')}")


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_mono_hash(path: Path) -> tuple[str, int, int, int]:
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        sample_rate = handle.getframerate()
        sample_width = handle.getsampwidth()
        frame_count = handle.getnframes()
        compression = handle.getcomptype()
        payload = handle.readframes(frame_count)

    if compression != "NONE":
        raise ValueError(f"Compressed WAV is unsupported: {path}")
    if sample_width != 2:
        raise ValueError(
            f"Expected 16-bit PCM, got {sample_width} bytes: {path}"
        )
    if channels < 1:
        raise ValueError(f"Invalid channel count {channels}: {path}")

    audio = np.frombuffer(payload, dtype="<i2").astype(np.float32)
    if audio.size % channels != 0:
        raise ValueError(f"PCM payload does not align to channels: {path}")

    frames = audio.reshape(-1, channels)
    mono = (
        frames.mean(axis=1, dtype=np.float32) / np.float32(32768.0)
    ).astype("<f4", copy=False)

    digest = hashlib.sha256()
    digest.update(int(sample_rate).to_bytes(8, "little", signed=False))
    digest.update(int(mono.size).to_bytes(8, "little", signed=False))
    digest.update(mono.tobytes(order="C"))

    return digest.hexdigest(), sample_rate, channels, int(mono.size)


def inspect_row(
    index: int,
    row: dict[str, str],
    *,
    data_root: Path,
) -> dict[str, object]:
    path = resolve_audio_path(row, data_root)

    result: dict[str, object] = {
        "index": index,
        "filename": row["filename"],
        "relpath": row["relpath"],
        "resolved_path": str(path),
        "recording_group": row["recording_group"],
        "recording_split": row["recording_split"],
        "vehicle_present": row.get("vehicle_present", ""),
        "count_label": row.get("count_label", ""),
        "raw_sha256": "",
        "canonical_mono_sha256": "",
        "sample_rate_hz": "",
        "channels": "",
        "mono_samples": "",
        "status": "",
        "error": "",
    }

    try:
        if not path.exists():
            raise FileNotFoundError(path)

        result["raw_sha256"] = sha256_file(path)
        canonical_hash, sample_rate, channels, mono_samples = canonical_mono_hash(path)
        result["canonical_mono_sha256"] = canonical_hash
        result["sample_rate_hz"] = sample_rate
        result["channels"] = channels
        result["mono_samples"] = mono_samples
        result["status"] = "ok"
    except Exception as exc:
        result["status"] = "error"
        result["error"] = f"{type(exc).__name__}: {exc}"

    return result


def find_duplicate_groups(
    results: list[dict[str, object]],
    *,
    hash_field: str,
    hash_type: str,
) -> list[dict[str, object]]:
    groups: dict[str, list[dict[str, object]]] = defaultdict(list)

    for row in results:
        value = str(row[hash_field])
        if row["status"] == "ok" and value:
            groups[value].append(row)

    output: list[dict[str, object]] = []
    duplicate_group_number = 0

    for hash_value, members in sorted(groups.items()):
        if len(members) < 2:
            continue

        duplicate_group_number += 1
        splits = sorted({str(member["recording_split"]) for member in members})
        recording_groups = sorted(
            {str(member["recording_group"]) for member in members}
        )
        cross_split = len(splits) > 1
        cross_recording_group = len(recording_groups) > 1

        for member in sorted(
            members,
            key=lambda row: (
                str(row["recording_split"]),
                str(row["recording_group"]),
                str(row["relpath"]),
            ),
        ):
            output.append(
                {
                    "hash_type": hash_type,
                    "duplicate_group": duplicate_group_number,
                    "hash": hash_value,
                    "files_in_group": len(members),
                    "cross_split": int(cross_split),
                    "cross_recording_group": int(cross_recording_group),
                    "splits": "|".join(splits),
                    "recording_groups": "|".join(recording_groups),
                    "filename": member["filename"],
                    "relpath": member["relpath"],
                    "resolved_path": member["resolved_path"],
                    "recording_group": member["recording_group"],
                    "recording_split": member["recording_split"],
                    "vehicle_present": member["vehicle_present"],
                    "count_label": member["count_label"],
                    "sample_rate_hz": member["sample_rate_hz"],
                    "channels": member["channels"],
                    "mono_samples": member["mono_samples"],
                }
            )

    return output


def summarize_duplicate_rows(
    duplicate_rows: list[dict[str, object]],
) -> dict[str, int]:
    group_info: dict[tuple[str, int], dict[str, object]] = {}

    for row in duplicate_rows:
        key = (str(row["hash_type"]), int(row["duplicate_group"]))
        group_info.setdefault(
            key,
            {
                "files": int(row["files_in_group"]),
                "cross_split": bool(int(row["cross_split"])),
                "cross_recording_group": bool(
                    int(row["cross_recording_group"])
                ),
            },
        )

    return {
        "duplicate_groups": len(group_info),
        "files_in_duplicate_groups": sum(
            int(info["files"]) for info in group_info.values()
        ),
        "cross_split_groups": sum(
            bool(info["cross_split"]) for info in group_info.values()
        ),
        "cross_recording_group_groups": sum(
            bool(info["cross_recording_group"]) for info in group_info.values()
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Audit exact MELAUDIS audio duplicates using raw-file SHA-256 "
            "and decoded mono-audio SHA-256."
        )
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, max(1, os.cpu_count() or 1)),
    )
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    rows = load_rows(args.input)
    if args.limit > 0:
        rows = rows[: args.limit]

    results: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(
                inspect_row,
                index,
                row,
                data_root=args.data_root,
            )
            for index, row in enumerate(rows)
        ]

        for completed, future in enumerate(as_completed(futures), start=1):
            results.append(future.result())
            if completed % 1_000 == 0:
                print(f"Hashed {completed}/{len(rows)} files", flush=True)

    results.sort(key=lambda row: int(row["index"]))
    errors = [row for row in results if row["status"] != "ok"]

    raw_duplicate_rows = find_duplicate_groups(
        results,
        hash_field="raw_sha256",
        hash_type="raw_file",
    )
    canonical_duplicate_rows = find_duplicate_groups(
        results,
        hash_field="canonical_mono_sha256",
        hash_type="canonical_mono_audio",
    )
    duplicate_rows = raw_duplicate_rows + canonical_duplicate_rows
    duplicate_rows.sort(
        key=lambda row: (
            str(row["hash_type"]),
            int(row["duplicate_group"]),
            str(row["recording_split"]),
            str(row["relpath"]),
        )
    )

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "hash_type",
        "duplicate_group",
        "hash",
        "files_in_group",
        "cross_split",
        "cross_recording_group",
        "splits",
        "recording_groups",
        "filename",
        "relpath",
        "resolved_path",
        "recording_group",
        "recording_split",
        "vehicle_present",
        "count_label",
        "sample_rate_hz",
        "channels",
        "mono_samples",
    ]

    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(duplicate_rows)

    raw_summary = summarize_duplicate_rows(raw_duplicate_rows)
    canonical_summary = summarize_duplicate_rows(canonical_duplicate_rows)

    summary = {
        "total_rows": len(results),
        "successfully_hashed": len(results) - len(errors),
        "error_count": len(errors),
        "first_errors": [
            {"filename": row["filename"], "error": row["error"]}
            for row in errors[:50]
        ],
        "raw_file_duplicates": raw_summary,
        "canonical_mono_audio_duplicates": canonical_summary,
        "leakage_detected": bool(
            raw_summary["cross_split_groups"]
            or canonical_summary["cross_split_groups"]
        ),
        "output_csv": str(args.output_csv),
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print()
    print(f"Wrote duplicate details to {args.output_csv}")
    print(f"Wrote summary to {args.output_json}")
    print("Raw duplicate groups:", raw_summary["duplicate_groups"])
    print("Raw cross-split groups:", raw_summary["cross_split_groups"])
    print(
        "Canonical duplicate groups:",
        canonical_summary["duplicate_groups"],
    )
    print(
        "Canonical cross-split groups:",
        canonical_summary["cross_split_groups"],
    )
    print("Leakage detected:", summary["leakage_detected"])

    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
