import argparse
import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path


RECORD_ID = "7551553"
API_URL = f"https://zenodo.org/api/records/{RECORD_ID}"
DEFAULT_OUT_DIR = Path("data/idmt/raw")
DEFAULT_METADATA_PATH = Path("data/idmt/metadata/zenodo_record_7551553.json")


def human_bytes(value: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(value)
    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{value} B"


def md5sum(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def download(file_info: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    destination = out_dir / file_info["key"]
    partial = destination.with_suffix(destination.suffix + ".part")
    expected_size = int(file_info["size"])
    expected_md5 = file_info["checksum"].split(":", 1)[1]
    url = file_info["links"]["self"]

    if destination.exists() and destination.stat().st_size == expected_size:
        if md5sum(destination) == expected_md5:
            print(f"OK: {destination} already exists and checksum matches")
            return destination
        print(f"Checksum mismatch for {destination}; re-downloading")
        destination.unlink()

    resume_at = partial.stat().st_size if partial.exists() else 0
    request = urllib.request.Request(url)
    if resume_at:
        request.add_header("Range", f"bytes={resume_at}-")

    mode = "ab" if resume_at else "wb"
    with urllib.request.urlopen(request, timeout=180) as response:
        status = getattr(response, "status", None)
        if resume_at and status == 200:
            print("Server ignored Range request; restarting partial download")
            resume_at = 0
            mode = "wb"

        started = time.time()
        last_report = 0.0
        downloaded = resume_at
        with partial.open(mode) as handle:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
                downloaded += len(chunk)
                now = time.time()
                if now - last_report >= 5:
                    elapsed = max(now - started, 1e-6)
                    rate = (downloaded - resume_at) / elapsed
                    pct = 100 * downloaded / expected_size
                    print(
                        f"{file_info['key']}: {pct:5.1f}% "
                        f"({human_bytes(downloaded)}/{human_bytes(expected_size)}, "
                        f"{human_bytes(int(rate))}/s)",
                        flush=True,
                    )
                    last_report = now

    if partial.stat().st_size != expected_size:
        raise RuntimeError(
            f"Expected {expected_size} bytes but got {partial.stat().st_size}"
        )
    actual_md5 = md5sum(partial)
    if actual_md5 != expected_md5:
        raise RuntimeError(f"MD5 mismatch: {actual_md5} != {expected_md5}")

    os.replace(partial, destination)
    print(f"Downloaded and verified: {destination}")
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", default=API_URL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--metadata-path", type=Path, default=DEFAULT_METADATA_PATH)
    args = parser.parse_args()

    record = fetch_json(args.api_url)
    args.metadata_path.parent.mkdir(parents=True, exist_ok=True)
    args.metadata_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"Record: {record['title']} ({record['doi']})")
    for file_info in record["files"]:
        print(
            f"- {file_info['key']} "
            f"({human_bytes(int(file_info['size']))}, {file_info['checksum']})"
        )
        download(file_info, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
