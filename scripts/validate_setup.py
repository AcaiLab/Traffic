import argparse
from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = {"dataset", "path", "split", "vehicle_present", "vehicle_type"}
REQUIRED_DATASETS = {"melaudis", "idmt", "mvd", "mvda"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=Path("data/metadata/unified_traffic_catalog_v2.csv"))
    parser.add_argument("--allow-missing-audio", action="store_true")
    args = parser.parse_args()
    frame = pd.read_csv(args.catalog, low_memory=False)
    missing_columns = REQUIRED_COLUMNS - set(frame.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")
    present_datasets = set(frame["dataset"].dropna().astype(str))
    missing_datasets = REQUIRED_DATASETS - present_datasets
    if missing_datasets:
        raise ValueError(f"Missing clean-benchmark datasets: {sorted(missing_datasets)}")
    failures = []
    for dataset in sorted(REQUIRED_DATASETS):
        subset = frame[frame["dataset"].astype(str) == dataset]
        split_counts = subset["split"].astype(str).value_counts().to_dict()
        if split_counts.get("train", 0) == 0 or split_counts.get("test", 0) == 0:
            failures.append(f"{dataset}: train/test split missing")
        if subset["vehicle_present"].dropna().nunique() < 2:
            failures.append(f"{dataset}: detection labels do not contain both classes")
        fine = subset["vehicle_type"].dropna().astype(str)
        fine = fine[~fine.isin(["background", "bg", "vehicle", "unknown"])]
        if fine.nunique() < 2:
            failures.append(f"{dataset}: insufficient vehicle-type classes")
        readable = subset["path"].astype(str).map(lambda value: Path(value).is_file()).sum()
        print(f"{dataset}: rows={len(subset):,}, splits={split_counts}, readable_audio={readable:,}")
        if readable != len(subset) and not args.allow_missing_audio:
            failures.append(f"{dataset}: {len(subset) - readable:,} audio paths are unreadable")
    if failures:
        raise ValueError("Setup validation failed:\n- " + "\n- ".join(failures))
    print("Setup validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
