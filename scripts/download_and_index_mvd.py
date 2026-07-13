import argparse
import csv
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests


DATASETS = {
    "mvd": {
        "folder_url": "https://drive.google.com/drive/folders/1VhPQAoAWs4TFDOEXauBQIZrCCM4_0qt9?usp=share_link",
        "inventory": "mvd_gdrive_files.json",
        "subdir": "mvd_original",
    },
    "mvda": {
        "folder_url": "https://drive.google.com/drive/folders/1Uu-Ed0jhHw0s3RHGTYxUqq_olxSucSHJ?usp=share_link",
        "inventory": "mvda_gdrive_files.json",
        "subdir": "mvda_augmented",
    },
}

LABELS = {
    "C": ("car", 1),
    "M": ("motorcycle", 1),
    "T": ("truck", 1),
    "N": ("background", 0),
}


def load_inventory(path: Path) -> list[dict]:
    data = json.loads(path.read_text())
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return data


def target_path(root: Path, subdir: str, rel_path: str) -> Path:
    parts = Path(rel_path).parts
    if parts and parts[0].lower() in {"mvd", "mvda"}:
        parts = parts[1:]
    return root / subdir / Path(*parts)


def download_one(item: dict, out_path: Path, retries: int = 4) -> tuple[str, str]:
    if out_path.exists() and out_path.stat().st_size > 0:
        return str(out_path), "exists"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".part")
    for attempt in range(retries):
        try:
            with requests.get(item["url"], stream=True, timeout=60) as response:
                response.raise_for_status()
                with tmp_path.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            handle.write(chunk)
            tmp_path.replace(out_path)
            return str(out_path), "downloaded"
        except Exception as exc:
            if tmp_path.exists():
                tmp_path.unlink()
            if attempt == retries - 1:
                return str(out_path), f"failed:{exc}"
            time.sleep(1.5 * (attempt + 1))
    return str(out_path), "failed"


def parse_filename(path: Path, dataset: str) -> dict:
    stem = path.stem
    match = re.match(r"Recording_(?P<recording>[A-Za-z0-9]+)_(?P<mic>[A-Za-z]+)_(?P<label>[CMNT])$", stem)
    if not match:
        return {
            "dataset": dataset,
            "path": str(path),
            "filename": path.name,
            "recording_id": "",
            "augmentation": "",
            "microphone": "",
            "label_code": "",
            "vehicle_type": "",
            "vehicle_present": "",
            "parse_ok": False,
        }
    recording = match.group("recording")
    augmentation = ""
    aug_match = re.match(r"(?P<base>\d+)(?P<aug>A\d+)$", recording)
    if aug_match:
        recording = aug_match.group("base")
        augmentation = aug_match.group("aug")
    label_code = match.group("label")
    vehicle_type, vehicle_present = LABELS[label_code]
    return {
        "dataset": dataset,
        "path": str(path),
        "filename": path.name,
        "recording_id": recording,
        "augmentation": augmentation,
        "microphone": match.group("mic"),
        "label_code": label_code,
        "vehicle_type": vehicle_type,
        "vehicle_present": vehicle_present,
        "parse_ok": True,
    }


def write_catalog(dataset: str, root: Path, out_csv: Path) -> list[dict]:
    rows = [parse_filename(path, dataset) for path in sorted(root.rglob("*.wav"))]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "dataset",
        "path",
        "filename",
        "recording_id",
        "augmentation",
        "microphone",
        "label_code",
        "vehicle_type",
        "vehicle_present",
        "parse_ok",
    ]
    with out_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/external/raw/mvd"))
    parser.add_argument("--metadata-dir", type=Path, default=Path("data/external/metadata"))
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--index", action="store_true")
    parser.add_argument("--index-root", type=Path, default=None)
    args = parser.parse_args()

    spec = DATASETS[args.dataset]
    inventory_path = args.raw_dir / "catalogs" / spec["inventory"]
    out_root = args.raw_dir / spec["subdir"]
    if args.download:
        items = load_inventory(inventory_path)
        failures = []
        counts = {"exists": 0, "downloaded": 0, "failed": 0}
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = []
            for item in items:
                futures.append(pool.submit(download_one, item, target_path(args.raw_dir, spec["subdir"], item["path"])))
            for index, future in enumerate(as_completed(futures), start=1):
                path, status = future.result()
                key = "failed" if status.startswith("failed") else status
                counts[key] = counts.get(key, 0) + 1
                if key == "failed":
                    failures.append({"path": path, "status": status})
                if index % 250 == 0 or index == len(futures):
                    print(f"{args.dataset}: {index}/{len(futures)} {counts}", flush=True)
        if failures:
            fail_path = args.raw_dir / "catalogs" / f"{args.dataset}_download_failures.json"
            fail_path.write_text(json.dumps(failures, indent=2))
            raise SystemExit(f"{len(failures)} downloads failed; see {fail_path}")

    if args.index:
        rows = write_catalog(
            args.dataset,
            args.index_root or out_root,
            args.metadata_dir / f"{args.dataset}_catalog.csv",
        )
        label_counts = {}
        for row in rows:
            label_counts[row["vehicle_type"]] = label_counts.get(row["vehicle_type"], 0) + 1
        print(f"Wrote {len(rows)} rows for {args.dataset}: {label_counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
