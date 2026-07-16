import argparse
import shutil
import subprocess
from pathlib import Path


DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_EXTRACT_DIR = Path("data/extracted")


def sanitize_stem(path: Path) -> str:
    return path.stem.replace(" ", "_").replace("__", "_")


def find_extractor() -> str:
    for candidate in ("unar", "unrar", "7z", "bsdtar"):
        found = shutil.which(candidate)
        if found:
            return found
    raise RuntimeError(
        "No RAR extractor found. Install one of: unar, unrar, 7z, or bsdtar."
    )


def command_for(extractor: str, archive: Path, destination: Path) -> list[str]:
    name = Path(extractor).stem.lower()
    if name == "unar":
        return [extractor, "-f", "-o", str(destination), str(archive)]
    if name == "unrar":
        return [extractor, "x", "-o+", str(archive), str(destination) + "/"]
    if name == "7z":
        return [extractor, "x", "-y", f"-o{destination}", str(archive)]
    if name == "bsdtar":
        return [extractor, "-xf", str(archive), "-C", str(destination)]
    raise RuntimeError(f"Unsupported extractor: {extractor}")


def extract_archive(archive: Path, extract_dir: Path, force: bool = False) -> Path:
    destination = extract_dir / sanitize_stem(archive)
    marker = destination / ".extracted"
    if marker.exists() and not force:
        print(f"OK: {archive.name} already extracted at {destination}")
        return destination

    if destination.exists() and force:
        shutil.rmtree(destination)
    destination.mkdir(parents=True, exist_ok=True)

    extractor = find_extractor()
    command = command_for(extractor, archive, destination)
    print(f"Extracting {archive} with {Path(extractor).name}")
    subprocess.run(command, check=True)
    marker.write_text(f"Extracted from {archive}\n", encoding="utf-8")
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--extract-dir", type=Path, default=DEFAULT_EXTRACT_DIR)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    archives = sorted(args.raw_dir.glob("*.rar"))
    if not archives:
        raise SystemExit(f"No .rar archives found in {args.raw_dir}")

    for archive in archives:
        extract_archive(archive, args.extract_dir, force=args.force)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
