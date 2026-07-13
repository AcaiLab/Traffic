import argparse
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoProcessor

from run_segment_foundation_transformer import MODEL_ALIASES, batch_embeddings, infer_sample_rate, resolve_device


def output_path(root: Path, view: str, dataset: str, split: str) -> Path:
    if dataset in {"melaudis", "idmt"}:
        name = {"melaudis": "MELAUDIS", "idmt": "IDMT"}[dataset]
        return root / f"{view}_{name}_detection_{split}_full.npz"
    return root / f"{view}_{dataset}_relational_{split}_full.npz"


def label_for(row: pd.Series) -> str:
    vehicle_type = str(row.get("vehicle_type", "")).strip().lower()
    if vehicle_type and vehicle_type not in {"nan", "none", "background", "bg"}:
        return vehicle_type
    return "vehicle" if int(float(row.get("vehicle_present", 0))) == 1 else "background"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=Path("data/metadata/unified_traffic_catalog_v2.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/metadata/foundation_embeddings"))
    parser.add_argument("--datasets", nargs="+", default=["melaudis", "idmt", "mvd", "mvda"])
    parser.add_argument("--views", nargs="+", choices=["ast", "clap"], default=["ast", "clap"])
    parser.add_argument("--splits", nargs="+", default=["train", "test"])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--duration", type=float, default=2.0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    frame = pd.read_csv(args.catalog, low_memory=False)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    for view in args.views:
        processor = AutoProcessor.from_pretrained(MODEL_ALIASES[view], local_files_only=args.local_files_only)
        model = AutoModel.from_pretrained(MODEL_ALIASES[view], local_files_only=args.local_files_only).to(device).eval()
        sample_rate = infer_sample_rate(processor, 16000)
        for dataset in args.datasets:
            for split in args.splits:
                out = output_path(args.out_dir, view, dataset, split)
                if out.exists() and not args.overwrite:
                    print(f"Reuse {out}")
                    continue
                rows = frame[(frame["dataset"].astype(str) == dataset) & (frame["split"].astype(str) == split)].copy()
                rows = rows[rows["path"].astype(str).map(lambda value: Path(value).exists())].reset_index(drop=True)
                if rows.empty:
                    raise ValueError(f"No readable {dataset}/{split} audio rows")
                chunks = []
                paths = rows["path"].astype(str).tolist()
                for start in tqdm(range(0, len(paths), args.batch_size), desc=f"{view}:{dataset}:{split}"):
                    batch_paths = paths[start : start + args.batch_size]
                    audio = [librosa.load(path, sr=sample_rate, mono=True, duration=args.duration)[0] for path in batch_paths]
                    chunks.append(batch_embeddings(audio, processor, model, view, sample_rate, device))
                labels = rows.apply(label_for, axis=1).to_numpy(dtype=str)
                np.savez_compressed(out, features=np.vstack(chunks), paths=np.asarray(paths), labels=labels)
                print(f"Wrote {out} ({len(paths)} rows)")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
