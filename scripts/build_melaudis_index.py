import argparse
import csv
import hashlib
import re
from pathlib import Path


DEFAULT_DATA_DIR = Path("data/extracted")
DEFAULT_OUT_PATH = Path("data/metadata/melaudis_catalog.csv")
AUDIO_EXTENSIONS = {".wav", ".wave", ".flac", ".mp3", ".m4a", ".aac"}
STATUS_TOKENS = {"FF", "TJN", "TJF", "BG"}
VEHICLE_TOKENS = ("Bic", "MC", "Car", "Bus", "Truck", "Tram")
HEAVY_TYPES = {"Bus", "Truck"}


def split_tokens(path: Path) -> list[str]:
    text = path.stem
    tokens = [token for token in re.split(r"[^A-Za-z0-9]+", text) if token]
    return tokens


def stable_split(relpath: str) -> str:
    value = int(hashlib.sha1(relpath.encode("utf-8")).hexdigest()[:8], 16) % 100
    if value < 70:
        return "train"
    if value < 85:
        return "val"
    return "test"


def normalize_status(token: str | None, is_bg: bool) -> str:
    if is_bg:
        return "BG"
    if token is None:
        return ""
    if token.lower() == "idling":
        return "Idling"
    return token.upper()


def parse_audio(root: Path, path: Path) -> dict:
    relpath = str(path.relative_to(root))
    tokens = split_tokens(path)
    upper_tokens = [token.upper() for token in tokens]
    path_upper = relpath.upper()

    is_bg = "BG" in upper_tokens or "MELAUDIS_BG" in path_upper or "/BG" in path_upper
    status_token = next((t for t in tokens if t.upper() in STATUS_TOKENS), None)
    status = normalize_status(status_token, is_bg)

    count_token = next(
        (t.upper() for t in tokens if re.fullmatch(r"(?:[123]V|NOV)", t.upper())),
        None,
    )
    if count_token == "NOV":
        vehicle_count = 0
    elif count_token:
        vehicle_count = int(count_token[0])
    else:
        vehicle_count = 0 if is_bg else None

    vehicle_types = []
    for vehicle_type in VEHICLE_TOKENS:
        if any(re.search(vehicle_type, token, flags=re.IGNORECASE) for token in tokens):
            vehicle_types.append(vehicle_type)
    is_idling = any(token.lower() == "idling" for token in tokens)
    vehicle_present = (
        bool(vehicle_types)
        or (vehicle_count or 0) > 0
        or is_idling
        or (not is_bg and status != "BG")
    )
    traffic_state = "BG" if is_bg else ("Idling" if is_idling else "Moving")

    direction = next((t.upper() for t in tokens if t.upper() in {"RL", "LR"}), "")
    lanes = ",".join(t.upper() for t in tokens if re.fullmatch(r"L[123]+", t.upper()))
    street = ""
    if status_token and status_token in tokens:
        idx = tokens.index(status_token)
        if idx > 0:
            street = tokens[idx - 1]

    section = "background" if is_bg else "vehicles"
    if "VEHICLE" in path_upper:
        section = "vehicles"

    if len(vehicle_types) == 1:
        vehicle_type_primary = vehicle_types[0]
    elif len(vehicle_types) > 1:
        vehicle_type_primary = "multi"
    elif is_bg:
        vehicle_type_primary = "BG"
    else:
        vehicle_type_primary = ""

    vehicle_type_coarse = vehicle_type_primary
    if any(v in HEAVY_TYPES for v in vehicle_types):
        vehicle_type_coarse = "Heavy" if len(vehicle_types) == 1 else "multi"

    return {
        "relpath": relpath,
        "path": str(path),
        "filename": path.name,
        "section": section,
        "split": stable_split(relpath),
        "traffic_status": status,
        "traffic_state": traffic_state,
        "vehicle_present": int(vehicle_present),
        "vehicle_count": "" if vehicle_count is None else vehicle_count,
        "vehicle_types": "|".join(vehicle_types),
        "vehicle_type_primary": vehicle_type_primary,
        "vehicle_type_coarse": vehicle_type_coarse,
        "direction": direction,
        "lanes": lanes,
        "street_or_location": street,
        "tokens": "|".join(tokens),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    args = parser.parse_args()

    audio_paths = sorted(
        path
        for path in args.data_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
    )
    if not audio_paths:
        raise SystemExit(f"No audio files found under {args.data_dir}")

    rows = [parse_audio(args.data_dir, path) for path in audio_paths]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {args.out}")
    print("Counts by traffic_status:")
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["traffic_status"]] = counts.get(row["traffic_status"], 0) + 1
    for key, value in sorted(counts.items()):
        print(f"  {key or '<missing>'}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
