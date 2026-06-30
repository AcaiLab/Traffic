import argparse
import zipfile
from pathlib import Path


DEFAULT_RAW_DIR = Path("data/idmt/raw")
DEFAULT_EXTRACT_DIR = Path("data/idmt/extracted")


def extract_zip(path: Path, out_dir: Path, force: bool = False) -> Path:
    destination = out_dir / path.stem
    marker = destination / ".extracted"
    if marker.exists() and not force:
        print(f"OK: {path.name} already extracted at {destination}")
        return destination

    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as archive:
        archive.extractall(destination)
    marker.write_text(f"Extracted from {path}\n", encoding="utf-8")
    print(f"Extracted {path} to {destination}")
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--extract-dir", type=Path, default=DEFAULT_EXTRACT_DIR)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    archives = sorted(args.raw_dir.glob("*.zip"))
    if not archives:
        raise SystemExit(f"No .zip archives found in {args.raw_dir}")
    for archive in archives:
        extract_zip(archive, args.extract_dir, args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
