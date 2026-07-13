import argparse
from pathlib import Path

import numpy as np
import pandas as pd


TYPE_MAP = {
    "bg": "background",
    "background": "background",
    "car": "car",
    "truck": "truck",
    "bus": "bus",
    "mc": "motorcycle",
    "motorcycle": "motorcycle",
    "bic": "bicycle",
    "bicycle": "bicycle",
    "tram": "tram",
    "multi": "multi",
}
STATE_MAP = {
    "bg": "background",
    "background": "background",
    "moving": "moving",
    "idling": "idling",
    "ff": "free_flow",
    "tj": "traffic_jam",
    "tjf": "traffic_jam",
    "tjn": "traffic_jam",
}
COLS = [
    "dataset",
    "path",
    "split",
    "location",
    "sensor",
    "domain_id",
    "vehicle_present",
    "vehicle_count",
    "vehicle_type",
    "traffic_state",
    "count_total",
    "count_car",
    "count_commercial",
    "weak_engine",
    "weak_traffic_noise",
    "weak_siren",
    "weak_vehicle_horn",
    "weak_vehicle",
    "source_catalog",
    "exists",
]


def norm(value: object, mapping: dict[str, str] | None = None) -> object:
    if pd.isna(value):
        return np.nan
    key = str(value).strip().lower()
    if key in {"", "nan", "none", "unknown"}:
        return np.nan
    return mapping.get(key, key) if mapping else key


def rows_from_melaudis(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    out = pd.DataFrame(index=df.index)
    out["dataset"] = pd.Series("melaudis", index=df.index)
    out["path"] = df["path"]
    out["split"] = df["split"].map(lambda v: norm(v))
    out["location"] = df.get("street_or_location", pd.Series(np.nan, index=df.index))
    out["sensor"] = np.nan
    out["domain_id"] = out["location"]
    out["vehicle_present"] = df["vehicle_present"].astype("Int64")
    out["vehicle_count"] = pd.to_numeric(df.get("vehicle_count"), errors="coerce")
    type_col = "vehicle_type_primary" if "vehicle_type_primary" in df.columns else "vehicle_type"
    out["vehicle_type"] = df[type_col].map(lambda v: norm(v, TYPE_MAP))
    state_col = "traffic_state" if "traffic_state" in df.columns else "traffic_status"
    out["traffic_state"] = df[state_col].map(lambda v: norm(v, STATE_MAP))
    out["count_total"] = np.nan
    out["count_car"] = np.nan
    out["count_commercial"] = np.nan
    out["weak_engine"] = np.nan
    out["weak_traffic_noise"] = np.nan
    out["weak_siren"] = np.nan
    out["weak_vehicle_horn"] = np.nan
    out["weak_vehicle"] = out["vehicle_present"]
    out["source_catalog"] = pd.Series(str(path), index=df.index)
    out["exists"] = out["path"].map(lambda p: Path(str(p)).exists())
    return out[COLS]


def rows_from_idmt(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    out = pd.DataFrame(index=df.index)
    out["dataset"] = pd.Series("idmt", index=df.index)
    out["path"] = df["path"]
    out["split"] = df.get("eusipco_split", pd.Series(np.nan, index=df.index)).map(lambda v: norm(v))
    out["location"] = df.get("location", pd.Series(np.nan, index=df.index))
    out["sensor"] = df.get("microphone_code", pd.Series(np.nan, index=df.index))
    out["domain_id"] = out["location"].astype(str) + "_" + out["sensor"].astype(str)
    out["vehicle_present"] = df["vehicle_present"].astype("Int64")
    out["vehicle_count"] = np.nan
    out["vehicle_type"] = df["vehicle_type"].map(lambda v: norm(v, TYPE_MAP))
    out["traffic_state"] = np.nan
    out["count_total"] = np.nan
    out["count_car"] = np.nan
    out["count_commercial"] = np.nan
    out["weak_engine"] = np.nan
    out["weak_traffic_noise"] = np.nan
    out["weak_siren"] = np.nan
    out["weak_vehicle_horn"] = np.nan
    out["weak_vehicle"] = out["vehicle_present"]
    out["source_catalog"] = pd.Series(str(path), index=df.index)
    out["exists"] = out["path"].map(lambda p: Path(str(p)).exists())
    return out[COLS]


def rows_from_dcase(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    car = pd.to_numeric(df["label_car_left"], errors="coerce") + pd.to_numeric(
        df["label_car_right"], errors="coerce"
    )
    commercial = pd.to_numeric(df["label_cv_left"], errors="coerce") + pd.to_numeric(
        df["label_cv_right"], errors="coerce"
    )
    total = car + commercial
    out = pd.DataFrame(index=df.index)
    out["dataset"] = pd.Series("dcase", index=df.index)
    out["path"] = df["path"]
    out["split"] = df["split"].map(lambda v: norm(v))
    out["location"] = df["location"]
    out["sensor"] = df["location"]
    out["domain_id"] = df["location"]
    out["vehicle_present"] = (total > 0).astype("Int64")
    out["vehicle_count"] = total.astype(float)
    out["vehicle_type"] = np.nan
    out["traffic_state"] = np.nan
    out["count_total"] = total.astype(float)
    out["count_car"] = car.astype(float)
    out["count_commercial"] = commercial.astype(float)
    out["weak_engine"] = np.nan
    out["weak_traffic_noise"] = np.nan
    out["weak_siren"] = np.nan
    out["weak_vehicle_horn"] = np.nan
    out["weak_vehicle"] = out["vehicle_present"]
    out["source_catalog"] = pd.Series(str(path), index=df.index)
    out["exists"] = df["exists"].astype(bool) if "exists" in df.columns else out["path"].map(lambda p: Path(str(p)).exists())
    return out[COLS]


def split_from_group(value: object) -> str:
    key = str(value)
    bucket = sum(ord(char) for char in key) % 10
    if bucket < 7:
        return "train"
    if bucket < 8:
        return "val"
    return "test"


def rows_from_mvd_like(path: Path, dataset: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    out = pd.DataFrame(index=df.index)
    out["dataset"] = pd.Series(dataset, index=df.index)
    out["path"] = df["path"]
    out["split"] = df["recording_id"].map(split_from_group)
    out["location"] = np.nan
    out["sensor"] = df.get("microphone", pd.Series(np.nan, index=df.index))
    out["domain_id"] = out["sensor"]
    out["vehicle_present"] = df["vehicle_present"].astype("Int64")
    out["vehicle_count"] = np.nan
    out["vehicle_type"] = df["vehicle_type"].map(lambda v: norm(v, TYPE_MAP))
    out["traffic_state"] = np.nan
    out["count_total"] = np.nan
    out["count_car"] = np.nan
    out["count_commercial"] = np.nan
    out["weak_engine"] = np.nan
    out["weak_traffic_noise"] = np.nan
    out["weak_siren"] = np.nan
    out["weak_vehicle_horn"] = np.nan
    out["weak_vehicle"] = out["vehicle_present"]
    out["source_catalog"] = pd.Series(str(path), index=df.index)
    out["exists"] = out["path"].map(lambda p: Path(str(p)).exists())
    return out[COLS]


def rows_from_mavd_events(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    out = pd.DataFrame(index=df.index)
    out["dataset"] = pd.Series("mavd_event", index=df.index)
    out["path"] = df["path"]
    out["split"] = df["split"].map(lambda v: "val" if norm(v) == "validate" else norm(v))
    out["location"] = df.get("source_recording", pd.Series(np.nan, index=df.index)).map(
        lambda p: Path(str(p)).stem if not pd.isna(p) else np.nan
    )
    out["sensor"] = np.nan
    out["domain_id"] = out["location"]
    out["vehicle_present"] = df["vehicle_present"].astype("Int64")
    out["vehicle_count"] = np.nan
    out["vehicle_type"] = df["vehicle_type"].map(lambda v: norm(v, TYPE_MAP))
    out["traffic_state"] = np.nan
    out["count_total"] = np.nan
    out["count_car"] = np.nan
    out["count_commercial"] = np.nan
    out["weak_engine"] = np.nan
    out["weak_traffic_noise"] = np.nan
    out["weak_siren"] = np.nan
    out["weak_vehicle_horn"] = np.nan
    out["weak_vehicle"] = out["vehicle_present"]
    out["source_catalog"] = pd.Series(str(path), index=df.index)
    out["exists"] = out["path"].map(lambda p: Path(str(p)).exists())
    return out[COLS]


def rows_from_sonyc(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    out = pd.DataFrame(index=df.index)
    out["dataset"] = pd.Series("sonyc_ust", index=df.index)
    out["path"] = df.get("audio_archive", pd.Series(np.nan, index=df.index)).astype(str) + "::" + df.get(
        "audio_member", pd.Series(np.nan, index=df.index)
    ).astype(str)
    out["split"] = df["split"].map(lambda v: "val" if norm(v) == "validate" else norm(v))
    out["location"] = df.get("borough", pd.Series(np.nan, index=df.index))
    out["sensor"] = df.get("sensor_id", pd.Series(np.nan, index=df.index))
    out["domain_id"] = out["sensor"]
    out["vehicle_present"] = np.nan
    out["vehicle_count"] = np.nan
    out["vehicle_type"] = np.nan
    out["traffic_state"] = np.nan
    out["count_total"] = np.nan
    out["count_car"] = np.nan
    out["count_commercial"] = np.nan
    out["weak_engine"] = df.get("1_engine_presence", pd.Series(np.nan, index=df.index))
    out["weak_traffic_noise"] = np.nan
    out["weak_siren"] = df.get("5-3_siren_presence", pd.Series(np.nan, index=df.index))
    out["weak_vehicle_horn"] = df.get("5-1_car-horn_presence", pd.Series(np.nan, index=df.index))
    out["weak_vehicle"] = out["weak_engine"]
    out["source_catalog"] = pd.Series(str(path), index=df.index)
    out["exists"] = df.get("audio_exists_in_archive", pd.Series(False, index=df.index)).astype(bool)
    return out[COLS]


def rows_from_fsd50k(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    out = pd.DataFrame(index=df.index)
    out["dataset"] = pd.Series("fsd50k", index=df.index)
    out["path"] = df["audio_archive_set"].astype(str) + "::" + df["audio_filename"].astype(str)
    out["split"] = df["split"].map(lambda v: norm(v))
    out["location"] = np.nan
    out["sensor"] = np.nan
    out["domain_id"] = "freesound"
    out["vehicle_present"] = df["vehicle"].astype("Int64")
    out["vehicle_count"] = np.nan
    out["vehicle_type"] = pd.Series(np.nan, index=df.index, dtype=object)
    for col, label in [("car", "car"), ("truck", "truck"), ("bus", "bus"), ("motorcycle", "motorcycle")]:
        out.loc[df[col].astype(bool), "vehicle_type"] = label
    out["traffic_state"] = np.nan
    out["count_total"] = np.nan
    out["count_car"] = np.nan
    out["count_commercial"] = np.nan
    out["weak_engine"] = df["engine"].astype("Int64")
    out["weak_traffic_noise"] = df["traffic_noise"].astype("Int64")
    out["weak_siren"] = df["siren"].astype("Int64")
    out["weak_vehicle_horn"] = df["vehicle_horn"].astype("Int64")
    out["weak_vehicle"] = df["vehicle"].astype("Int64")
    out["source_catalog"] = pd.Series(str(path), index=df.index)
    out["exists"] = True
    return out[COLS]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--melaudis", type=Path, default=Path("data/metadata/melaudis_catalog.csv"))
    parser.add_argument("--idmt", type=Path, default=Path("data/idmt/metadata/idmt_catalog.csv"))
    parser.add_argument("--dcase", type=Path, default=Path("data/external/metadata/dcase2024_task10_catalog.csv"))
    parser.add_argument("--mvd", type=Path, default=Path("data/external/metadata/mvd_catalog.csv"))
    parser.add_argument("--mvda", type=Path, default=Path("data/external/metadata/mvda_catalog.csv"))
    parser.add_argument("--mavd-events", type=Path, default=Path("data/external/metadata/mavd_event_catalog.csv"))
    parser.add_argument("--sonyc", type=Path, default=Path("data/external/metadata/sonyc_ust_catalog.csv"))
    parser.add_argument("--fsd50k", type=Path, default=Path("data/external/metadata/fsd50k_catalog.csv"))
    parser.add_argument("--out", type=Path, default=Path("data/metadata/unified_traffic_catalog.csv"))
    parser.add_argument("--no-dcase", action="store_true")
    args = parser.parse_args()

    frames = []
    if args.melaudis.exists():
        frames.append(rows_from_melaudis(args.melaudis))
    if args.idmt.exists():
        frames.append(rows_from_idmt(args.idmt))
    if args.dcase.exists() and not args.no_dcase:
        frames.append(rows_from_dcase(args.dcase))
    if args.mvd.exists():
        frames.append(rows_from_mvd_like(args.mvd, "mvd"))
    if args.mvda.exists():
        frames.append(rows_from_mvd_like(args.mvda, "mvda"))
    if args.mavd_events.exists():
        frames.append(rows_from_mavd_events(args.mavd_events))
    if args.sonyc.exists():
        frames.append(rows_from_sonyc(args.sonyc))
    if args.fsd50k.exists():
        frames.append(rows_from_fsd50k(args.fsd50k))
    if not frames:
        raise FileNotFoundError("No input catalogs found")

    unified = pd.concat(frames, ignore_index=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    unified.to_csv(args.out, index=False)
    print(f"Wrote {len(unified):,} rows to {args.out}")
    print(unified.groupby("dataset").size().to_string())
    print("\nAvailable split rows:")
    print(unified.groupby(["dataset", "split"], dropna=False).size().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
