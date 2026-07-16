# Traffic Project

Utilities and benchmarks for acoustic traffic monitoring.

## Setup

Create and activate a Python environment, then install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

MELAUDIS archives use RAR format. Install 7-Zip, `unrar`, `unar`, or
`bsdtar` and make sure the extractor is available on `PATH`.

## Quick verification

Run the unit tests and compile the Python source files:

```bash
python -m pytest -q
python -m compileall scripts models tests
```

## MELAUDIS workflow

The MELAUDIS runner can download the dataset, extract it, prepare metadata,
audit the data, run the tests, and execute short model checks:

```bash
python run_melaudis_pipeline.py --stage all --profile smoke
```

Add `--include-idmt` to download IDMT Traffic and run the binary transfer
evaluation. Add `--cpu` when CUDA should not be used.

The smoke profile checks the complete workflow with small subsets and one
training epoch. It does not replace the full benchmarks.

```bash
python run_melaudis_pipeline.py --stage models --profile core
python run_melaudis_pipeline.py --stage models --profile full
```

See [`docs/melaudis_benchmarks.md`](docs/melaudis_benchmarks.md) for the data
flow, model profiles, outputs, and individual commands.

## Unified traffic benchmark

`run_pipeline.py` is the entry point for the existing unified catalog,
embedding, and foundation-model benchmark workflow. A short check can be run
with:

```bash
python run_pipeline.py --smoke
```

## Legacy Colab export

`colab_for_the_acoustic_traffic_monitoring_project.py` is a historical Colab
export. It contains notebook shell commands and is not used by either pipeline
entry point.

## Generated files

Downloaded data, extracted audio, generated metadata, checkpoints, and
benchmark outputs are excluded from Git. Generated outputs are written below
`data/` and `artifacts/`.
