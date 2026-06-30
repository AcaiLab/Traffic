import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


ARTICLE_ID = "27115870"
API_URL = f"https://api.figshare.com/v2/articles/{ARTICLE_ID}"
DEFAULT_OUT_DIR = Path("data/raw")
DEFAULT_METADATA_PATH = Path("data/metadata/figshare_article_27115870.json")


def md5sum(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_article(api_url: str) -> dict:
    with urllib.request.urlopen(api_url, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def selected_files(files: list[dict], selection: str) -> list[dict]:
    if selection == "all":
        return files
    needles = {
        "bg": ["bg"],
        "vehicles": ["vehicle"],
    }[selection]
    return [f for f in files if any(n in f["name"].lower() for n in needles)]


def human_bytes(value: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(value)
    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{value} B"


def download_file(file_info: dict, out_dir: Path, retries: int = 5) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    destination = out_dir / file_info["name"]
    partial = destination.with_suffix(destination.suffix + ".part")
    expected_size = int(file_info["size"])
    expected_md5 = file_info.get("computed_md5") or file_info.get("supplied_md5")

    if destination.exists() and destination.stat().st_size == expected_size:
        if not expected_md5 or md5sum(destination) == expected_md5:
            print(f"OK: {destination} already exists and checksum matches")
            return destination
        print(f"Checksum mismatch for existing {destination}; re-downloading")
        destination.unlink()

    for attempt in range(1, retries + 1):
        resume_at = partial.stat().st_size if partial.exists() else 0
        request = urllib.request.Request(file_info["download_url"])
        mode = "ab" if resume_at else "wb"
        if resume_at:
            request.add_header("Range", f"bytes={resume_at}-")

        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                status = getattr(response, "status", None)
                if resume_at and status == 200:
                    print("Server ignored Range request; restarting partial download")
                    resume_at = 0
                    mode = "wb"
                total = expected_size
                downloaded = resume_at
                started = time.time()
                last_report = 0.0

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
                            pct = 100 * downloaded / total if total else 0
                            print(
                                f"{file_info['name']}: {pct:5.1f}% "
                                f"({human_bytes(downloaded)}/{human_bytes(total)}, "
                                f"{human_bytes(int(rate))}/s)",
                                flush=True,
                            )
                            last_report = now

            if partial.stat().st_size != expected_size:
                raise RuntimeError(
                    f"Expected {expected_size} bytes but got {partial.stat().st_size}"
                )
            if expected_md5:
                actual_md5 = md5sum(partial)
                if actual_md5 != expected_md5:
                    raise RuntimeError(
                        f"MD5 mismatch for {partial}: {actual_md5} != {expected_md5}"
                    )
            os.replace(partial, destination)
            print(f"Downloaded and verified: {destination}")
            return destination
        except (urllib.error.URLError, TimeoutError, RuntimeError) as exc:
            print(f"Attempt {attempt}/{retries} failed for {file_info['name']}: {exc}")
            if attempt == retries:
                raise
            time.sleep(2 * attempt)

    raise RuntimeError(f"Failed to download {file_info['name']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", default=API_URL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--metadata-path", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument(
        "--files",
        choices=["all", "bg", "vehicles"],
        default="all",
        help="Subset to download.",
    )
    args = parser.parse_args()

    article = fetch_article(args.api_url)
    args.metadata_path.parent.mkdir(parents=True, exist_ok=True)
    args.metadata_path.write_text(json.dumps(article, indent=2), encoding="utf-8")

    files = selected_files(article["files"], args.files)
    if not files:
        print(f"No files matched --files={args.files}", file=sys.stderr)
        return 1

    print(f"Article: {article['title']} ({article['doi']})")
    print(f"Downloading {len(files)} file(s) into {args.out_dir}")
    for file_info in files:
        print(
            f"- {file_info['name']} "
            f"({human_bytes(int(file_info['size']))}, md5={file_info.get('computed_md5')})"
        )

    for file_info in files:
        download_file(file_info, args.out_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
