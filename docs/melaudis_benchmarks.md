# MELAUDIS Benchmark Workflow

This workflow prepares MELAUDIS audio metadata and evaluates several acoustic
traffic-monitoring tasks. The commands are designed to run from the repository
root.

## Tasks

The model code covers:

- vehicle presence versus background;
- vehicle-count classification;
- vehicle-count regression;
- a vehicle-only one-versus-two-or-more count model;
- traffic-status classification;
- single-label vehicle-type classification;
- multilabel vehicle-type recognition;
- optional binary transfer evaluation on IDMT Traffic.

## One-command workflow

After installing the requirements, run a short end-to-end check:

```bash
python run_melaudis_pipeline.py --stage all --profile smoke
```

This command performs the following stages:

1. downloads and verifies the MELAUDIS archives;
2. extracts the audio files;
3. parses labels and builds the initial metadata index;
4. creates recording-group train, validation, and test assignments;
5. audits exact and canonical audio duplicates;
6. removes conflicting duplicate groups and collapses consistent copies;
7. writes a deduplicated split while preserving the original group assignment;
8. runs the audio and classification-task audits;
9. runs the tests and compiles the Python files;
10. runs short checks for the main model families.

The downloader and extractor are resumable. Existing model outputs are skipped
unless `--force` is supplied.

## Pipeline stages

Run a single stage when the data or outputs already exist:

```bash
python run_melaudis_pipeline.py --stage download
python run_melaudis_pipeline.py --stage prepare
python run_melaudis_pipeline.py --stage verify
python run_melaudis_pipeline.py --stage models --profile smoke
```

Use `--dry-run` to print the commands without executing them:

```bash
python run_melaudis_pipeline.py --stage all --profile smoke --dry-run
```

## Model profiles

### Smoke

```bash
python run_melaudis_pipeline.py --stage models --profile smoke
```

Runs small, one-epoch checks for:

- binary vehicle detection;
- three-class count classification;
- vehicle-only one-versus-two-or-more classification;
- count regression;
- traffic-status and vehicle-type classification.

Smoke runs are intended to catch loading, shape, dependency, and output errors.
They skip test-partition evaluation where the individual trainer supports that
behavior.

### Core

```bash
python run_melaudis_pipeline.py --stage models --profile core
```

Runs the standard binary, count, regression, and classification benchmarks and
calibrates the two-or-more count threshold from validation predictions.

### Full

```bash
python run_melaudis_pipeline.py --stage models --profile full
```

Runs the extended regression configurations and the multi-seed classification
benchmark. This profile can take many hours and requires considerably more disk
space than the smoke profile.

## Optional IDMT Traffic evaluation

Add `--include-idmt` to include IDMT Traffic in the download, preparation, and
model stages:

```bash
python run_melaudis_pipeline.py \
    --stage all \
    --profile smoke \
    --include-idmt
```

The smoke profile evaluates a limited IDMT subset. Core and full profiles use
the complete IDMT metadata index.

## Data flow

The main generated metadata files are:

- `data/metadata/melaudis_clean_labels_index.csv`
- `data/metadata/melaudis_recording_splits.csv`
- `data/metadata/melaudis_deduplicated_labels_index.csv`
- `data/metadata/melaudis_recording_splits_deduplicated.csv`
- `data/metadata/melaudis_recording_splits_deduplicated_original_assignment.csv`

The last file is the default input for the benchmark runners.

## Outputs

Generated files are not committed to Git.

- data audits: `artifacts/audit/`
- smoke checks: `artifacts/verification/melaudis/`
- benchmark results: `artifacts/benchmarks/`
- model checkpoints and predictions: beneath each model output directory

Each training run writes a metrics file and, where applicable, predictions,
training history, and a validation-selected checkpoint.

## Evaluation behavior

- recording groups remain separated across train, validation, and test;
- conflicting canonical duplicate groups are excluded;
- consistent duplicate copies are collapsed to one representative;
- checkpoints and configurations are selected using validation data;
- test metrics are computed after validation-based selection;
- missing class support is reported rather than filled in or inferred.

Some tasks have limited or missing support in a split. The classification audit
prints those cases, and the benchmark runner skips a task when a class is absent
from the training split.

## Manual verification

```bash
python -m pytest -q
python -m compileall scripts models tests run_melaudis_pipeline.py
python models/run_melaudis_classification_benchmark.py --help
python models/run_melaudis_regression_benchmark.py --help
```

## Requirements and system tools

Python packages are listed in `requirements.txt`. MELAUDIS extraction also
requires one RAR extractor available on `PATH`: 7-Zip, `unrar`, `unar`, or
`bsdtar`.
