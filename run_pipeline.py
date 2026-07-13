import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable


def run(command: list[str]) -> None:
    print("\n$", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["catalog", "embeddings", "benchmark", "all"], default="all")
    parser.add_argument("--smoke", action="store_true", help="Run one dataset, one seed, one epoch, and small caps")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--embedding-device", default="auto")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--skip-embeddings", action="store_true", help="Reuse existing clip and segment caches")
    args = parser.parse_args()
    requested = {args.stage} if args.stage != "all" else {"catalog", "embeddings", "benchmark"}
    catalog = Path("data/metadata/unified_traffic_catalog_v2.csv")
    if "catalog" in requested:
        run([PYTHON, "scripts/build_unified_traffic_catalog.py", "--no-dcase", "--out", str(catalog)])
        run([PYTHON, "scripts/validate_setup.py", "--catalog", str(catalog)])
    if "embeddings" in requested and not args.skip_embeddings:
        command = [PYTHON, "scripts/prepare_clip_embeddings.py", "--catalog", str(catalog), "--device", args.embedding_device]
        if args.local_files_only:
            command.append("--local-files-only")
        run(command)
    if "benchmark" in requested:
        datasets = ["mvd"] if args.smoke else ["melaudis", "idmt", "mvd", "mvda"]
        seeds = ["0"] if args.smoke else ["0", "1", "2"]
        variants = [
            "logistic_regression", "random_forest", "single_task_mlp",
            "one_head_marginal", "one_head_marginal_aux", "clip_mtl",
            "clip_adapter_mtl", "segment_transformer", "segment_transformer_attnpool",
            "hybrid_gated_adapter", "hybrid_gated_adapter_attnpool",
            "hybrid_gated_adapter_class_gate", "proposed_class_gated_multires_mtl",
        ]
        command = [
            PYTHON, "scripts/run_hybrid_relational_evidence.py",
            "--catalog", str(catalog), "--datasets", *datasets, "--seeds", *seeds,
            "--variants", *variants, "--device", args.device,
            "--embedding-device", args.embedding_device,
        ]
        if args.smoke:
            command += ["--train-cap", "48", "--test-cap", "32", "--epochs", "1", "--rf-trees", "20"]
        if args.local_files_only:
            command.append("--local-files-only")
        run(command)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
