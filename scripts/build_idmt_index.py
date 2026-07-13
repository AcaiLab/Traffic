import argparse
import csv
from pathlib import Path


DEFAULT_DATA_DIR = Path("data/idmt/extracted/IDMT_Traffic/IDMT_Traffic")
DEFAULT_OUT_PATH = Path("data/idmt/metadata/idmt_catalog.csv")
VEHICLE_CODES = {
    "B": "bus",
    "C": "car",
    "M": "motorcycle",
    "T": "truck",
}
DIRECTION_CODES = {
    "L": "left",
    "R": "right",
}
DAYTIME_CODES = {
    "M": "morning",
    "A": "afternoon",
}
WEATHER_CODES = {
    "D": "dry",
    "W": "wet",
}
MICROPHONE_CODES = {
    "SE": "sE8",
    "ME": "MEMS",
}


def read_list(path: Path) -> list[str]:
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def parse_filename(filename: str) -> dict:
    stem = filename.removesuffix(".wav")
    background = stem.endswith("-BG")
    if background:
        stem = stem[:-3]

    parts = stem.split("_")
    if background:
        if len(parts) != 6:
            raise ValueError(f"Unexpected background filename format: {filename}")
        date, location, speed_limit, sample_position, microphone_code, channels = parts
        daytime_code = weather_code = vehicle_direction_code = ""
    else:
        if len(parts) != 9:
            raise ValueError(f"Unexpected vehicle filename format: {filename}")
        (
            date,
            location,
            speed_limit,
            sample_position,
            daytime_code,
            weather_code,
            vehicle_direction_code,
            microphone_code,
            channels,
        ) = parts

    vehicle_code = vehicle_direction_code[:1]
    direction_code = vehicle_direction_code[1:2]

    return {
        "filename": filename,
        "date": date,
        "location": location,
        "speed_limit": speed_limit,
        "sample_position": sample_position,
        "daytime": DAYTIME_CODES.get(daytime_code, ""),
        "weather": WEATHER_CODES.get(weather_code, ""),
        "vehicle_present": int(not background),
        "vehicle_type": "background"
        if background
        else VEHICLE_CODES.get(vehicle_code, "unknown"),
        "direction": "" if background else DIRECTION_CODES.get(direction_code, "unknown"),
        "microphone_type": MICROPHONE_CODES.get(microphone_code, microphone_code),
        "microphone_code": microphone_code,
        "channels": channels,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    args = parser.parse_args()

    annotation_dir = args.data_dir / "annotation"
    audio_dir = args.data_dir / "audio"
    all_files = read_list(annotation_dir / "idmt_traffic_all.txt")
    train_files = set(read_list(annotation_dir / "eusipco_2021_train.txt"))
    test_files = set(read_list(annotation_dir / "eusipco_2021_test.txt"))

    rows = []
    missing = []
    for filename in all_files:
        path = audio_dir / filename
        if not path.exists():
            missing.append(filename)
        row = parse_filename(filename)
        row["relpath"] = str(path.relative_to(args.data_dir))
        row["path"] = str(path)
        if filename in train_files:
            row["eusipco_split"] = "train"
        elif filename in test_files:
            row["eusipco_split"] = "test"
        else:
            row["eusipco_split"] = ""
        rows.append(row)

    if missing:
        raise SystemExit(f"{len(missing)} annotated audio files are missing")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {args.out}")
    for field in (
        "vehicle_present",
        "vehicle_type",
        "direction",
        "location",
        "speed_limit",
        "microphone_type",
        "weather",
        "eusipco_split",
    ):
        counts: dict[str, int] = {}
        for row in rows:
            counts[row[field]] = counts.get(row[field], 0) + 1
        print(f"Counts by {field}:")
        for key, value in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
            label = "<missing>" if key == "" else key
            print(f"  {label}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
