import argparse
import zipfile
from pathlib import Path

import joblib
import librosa
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm


DEFAULT_CATALOG = Path("data/metadata/melaudis_catalog.csv")
DEFAULT_MODEL_DIR = Path("outputs/models")
DEFAULT_FEATURE_CACHE = Path("data/metadata/baseline_features.npz")
MISSING_LABELS = {"", "nan", "none", "unknown"}
TYPE_LABELS = {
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
STATUS_LABELS = {
    "bg": "background",
    "background": "background",
    "ff": "free_flow",
    "tj": "traffic_jam",
    "tjf": "traffic_jam",
    "tjn": "traffic_jam",
    "moving": "moving",
    "idling": "idling",
}


def load_audio_features(path: str, sample_rate: int, n_mels: int) -> np.ndarray:
    y, sr = librosa.load(path, sr=sample_rate, mono=True, duration=2.0)
    if y.size == 0:
        raise ValueError(f"Empty audio: {path}")
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, fmax=sr // 2)
    log_mel = librosa.power_to_db(mel, ref=np.max)
    mfcc = librosa.feature.mfcc(S=log_mel, n_mfcc=20)
    zcr = librosa.feature.zero_crossing_rate(y)
    rms = librosa.feature.rms(y=y)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)

    matrices = [log_mel, mfcc, zcr, rms, centroid, bandwidth, rolloff]
    stats = []
    for matrix in matrices:
        stats.append(np.mean(matrix, axis=1))
        stats.append(np.std(matrix, axis=1))
        stats.append(np.percentile(matrix, 10, axis=1))
        stats.append(np.percentile(matrix, 90, axis=1))
    return np.concatenate(stats).astype(np.float32)


def feature_matrix(
    catalog: pd.DataFrame,
    cache_path: Path,
    sample_rate: int,
    n_mels: int,
    refresh: bool,
) -> np.ndarray:
    paths = catalog["path"].astype(str).tolist()
    if cache_path.exists() and not refresh:
        try:
            cached = np.load(cache_path, allow_pickle=True)
            if list(cached["paths"]) == paths:
                return cached["features"]
        except (OSError, ValueError, zipfile.BadZipFile):
            cache_path.unlink(missing_ok=True)

    features = []
    for path in tqdm(paths, desc="Extracting audio features"):
        features.append(load_audio_features(path, sample_rate, n_mels))
    matrix = np.vstack(features)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, paths=np.array(paths, dtype=object), features=matrix)
    return matrix


def normalize_label(value: object, mapping: dict[str, str] | None = None) -> object:
    if pd.isna(value):
        return np.nan
    key = str(value).strip().lower()
    if key in MISSING_LABELS:
        return np.nan
    if mapping is not None:
        return mapping.get(key, key)
    return key


def normalize_catalog(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    if "split" not in data.columns:
        if "eusipco_split" in data.columns:
            data["split"] = data["eusipco_split"]
        else:
            data["split"] = ""

    data["split"] = data["split"].map(lambda value: normalize_label(value))
    if "vehicle_present" in data.columns:
        data["vehicle_present"] = data["vehicle_present"].astype(int)

    if "vehicle_type" in data.columns:
        data["vehicle_type_normalized"] = data["vehicle_type"].map(
            lambda value: normalize_label(value, TYPE_LABELS)
        )
    elif "vehicle_type_primary" in data.columns:
        data["vehicle_type_normalized"] = data["vehicle_type_primary"].map(
            lambda value: normalize_label(value, TYPE_LABELS)
        )

    if "traffic_state" in data.columns:
        data["traffic_state_normalized"] = data["traffic_state"].map(
            lambda value: normalize_label(value, STATUS_LABELS)
        )
    if "traffic_status" in data.columns:
        data["traffic_status_normalized"] = data["traffic_status"].map(
            lambda value: normalize_label(value, STATUS_LABELS)
        )
    return data


def prepare_task(df: pd.DataFrame, task: str) -> tuple[pd.DataFrame, pd.Series, bool]:
    data = normalize_catalog(df)
    is_regression = False
    if task == "detection":
        target = data["vehicle_present"].astype(int)
    elif task == "count_regression":
        if "vehicle_count" not in data.columns:
            raise ValueError("count_regression requires a vehicle_count column")
        data = data[data["vehicle_count"].notna() & (data["vehicle_count"] != "")]
        target = data["vehicle_count"].astype(float)
        is_regression = True
    elif task == "vehicle_type":
        if "vehicle_type_normalized" not in data.columns:
            raise ValueError(
                "vehicle_type requires vehicle_type or vehicle_type_primary"
            )
        data = data[
            data["vehicle_type_normalized"].notna()
            & data["vehicle_type_normalized"].ne("background")
        ]
        target = data["vehicle_type_normalized"]
    elif task == "traffic_status":
        if "traffic_state_normalized" in data.columns:
            data = data[data["traffic_state_normalized"].notna()]
            target = data["traffic_state_normalized"]
        elif "traffic_status_normalized" in data.columns:
            data = data[data["traffic_status_normalized"].notna()]
            target = data["traffic_status_normalized"]
        else:
            raise ValueError(
                "traffic_status requires traffic_state or traffic_status columns"
            )
    else:
        raise ValueError(f"Unknown task: {task}")
    return data, target, is_regression


def cache_for_catalog(
    cache_path: Path,
    catalog_path: Path,
    task: str,
    sample_rate: int,
    n_mels: int,
) -> Path:
    return cache_path.with_name(
        f"{cache_path.stem}_{catalog_path.stem}_{task}_{sample_rate}_{n_mels}.npz"
    )


def sample_task_data(
    task_df: pd.DataFrame,
    target: pd.Series,
    max_samples: int | None,
) -> tuple[pd.DataFrame, pd.Series]:
    if not max_samples or max_samples >= len(task_df):
        return task_df, target

    task_df = task_df.assign(_target=target.to_numpy())
    split_count = max(task_df["split"].nunique(), 1)
    per_split = max(max_samples // split_count, 1)
    samples = []
    for _, group in task_df.groupby("split", sort=False):
        samples.append(group.sample(n=min(len(group), per_split), random_state=42))
    task_df = pd.concat(samples, ignore_index=True)
    target = task_df["_target"]
    return task_df.drop(columns=["_target"]), target


def keep_splits(
    task_df: pd.DataFrame,
    target: pd.Series,
    splits: set[str],
) -> tuple[pd.DataFrame, pd.Series]:
    mask = task_df["split"].isin(splits).to_numpy()
    return task_df.loc[mask].reset_index(drop=True), target.loc[mask].reset_index(drop=True)


def split_masks(task_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    train_mask = task_df["split"].eq("train").to_numpy()
    test_mask = task_df["split"].eq("test").to_numpy()
    if not train_mask.any():
        raise ValueError("No training rows found; expected split=train")
    if not test_mask.any():
        raise ValueError("No test rows found; expected split=test")
    return train_mask, test_mask


def train_model(x_train: np.ndarray, y_train: pd.Series, is_regression: bool):
    if is_regression:
        model = make_pipeline(
            StandardScaler(),
            RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
        )
    else:
        model = make_pipeline(
            StandardScaler(),
            RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=-1,
            ),
        )
    model.fit(x_train, y_train)
    return model


def evaluate_model(model, x_test: np.ndarray, y_test: pd.Series, is_regression: bool) -> None:
    prediction = model.predict(x_test)
    if is_regression:
        print(f"MAE: {mean_absolute_error(y_test, prediction):.4f}")
        print(f"RMSE: {np.sqrt(mean_squared_error(y_test, prediction)):.4f}")
        print(f"R2: {r2_score(y_test, prediction):.4f}")
    else:
        print(f"Accuracy: {accuracy_score(y_test, prediction):.4f}")
        print(classification_report(y_test, prediction, zero_division=0))
        labels = sorted(pd.Series(y_test).dropna().unique())
        print("Confusion matrix:")
        print(confusion_matrix(y_test, prediction, labels=labels))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument(
        "--train-catalog",
        type=Path,
        default=None,
        help="Optional catalog to train from; overrides --catalog.",
    )
    parser.add_argument(
        "--test-catalog",
        type=Path,
        default=None,
        help="Optional second catalog for cross-dataset transfer evaluation.",
    )
    parser.add_argument("--task", choices=["detection", "count_regression", "vehicle_type", "traffic_status"], default="detection")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--feature-cache", type=Path, default=DEFAULT_FEATURE_CACHE)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--n-mels", type=int, default=64)
    parser.add_argument("--refresh-features", action="store_true")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional stratified sample size for a quick smoke run.",
    )
    args = parser.parse_args()

    train_catalog_path = args.train_catalog or args.catalog
    train_catalog = pd.read_csv(train_catalog_path)
    train_df, train_target, is_regression = prepare_task(train_catalog, args.task)
    if args.test_catalog:
        train_df, train_target = keep_splits(train_df, train_target, {"train"})
    else:
        train_df, train_target = keep_splits(train_df, train_target, {"train", "test"})
    train_df, train_target = sample_task_data(train_df, train_target, args.max_samples)
    train_features = feature_matrix(
        train_df,
        cache_for_catalog(
            args.feature_cache,
            train_catalog_path,
            args.task,
            args.sample_rate,
            args.n_mels,
        ),
        args.sample_rate,
        args.n_mels,
        args.refresh_features,
    )

    if args.test_catalog:
        train_mask = train_df["split"].eq("train").to_numpy()
        if not train_mask.any():
            raise ValueError("No training rows found; expected split=train")
        x_train = train_features[train_mask]
        y_train = train_target.iloc[train_mask]

        test_catalog = pd.read_csv(args.test_catalog)
        test_df, test_target, test_is_regression = prepare_task(test_catalog, args.task)
        if test_is_regression != is_regression:
            raise ValueError("Train and test catalogs disagree on task type")
        test_split_mask = test_df["split"].eq("test")
        if test_split_mask.any():
            test_df = test_df.loc[test_split_mask].reset_index(drop=True)
            test_target = test_target.loc[test_split_mask].reset_index(drop=True)
        test_df, test_target = sample_task_data(test_df, test_target, args.max_samples)
        test_features = feature_matrix(
            test_df,
            cache_for_catalog(
                args.feature_cache,
                args.test_catalog,
                args.task,
                args.sample_rate,
                args.n_mels,
            ),
            args.sample_rate,
            args.n_mels,
            args.refresh_features,
        )
        x_test = test_features
        y_test = test_target
    else:
        train_mask, test_mask = split_masks(train_df)
        x_train, x_test = train_features[train_mask], train_features[test_mask]
        y_train, y_test = train_target.iloc[train_mask], train_target.iloc[test_mask]

    print(f"Training rows: {len(y_train)}")
    print(f"Evaluation rows: {len(y_test)}")
    model = train_model(x_train, y_train, is_regression)
    evaluate_model(model, x_test, y_test, is_regression)

    args.model_dir.mkdir(parents=True, exist_ok=True)
    model_name = f"{args.task}_{train_catalog_path.stem}_random_forest"
    if args.test_catalog:
        model_name += f"_transfer_to_{args.test_catalog.stem}"
    if args.max_samples:
        model_name += f"_sample{args.max_samples}"
    model_path = args.model_dir / f"{model_name}.joblib"
    joblib.dump(model, model_path)
    print(f"Saved model to {model_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
