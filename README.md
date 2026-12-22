# nncompress — Neural Network Compression Toolkit

A modular Python toolkit for compressing and benchmarking PyTorch neural
networks. Load a trained model, measure its baseline, apply a compression
technique, and compare the result against the original on predictive quality,
storage size, sparsity, latency, throughput and (where supported) FLOPs.

> **Status: Phase 0 — project skeleton.**
> The environment, configuration schema, CLI and test harness are in place.
> No compression method is implemented yet, and **no benchmark numbers are
> claimed anywhere in this repository**. Results are added only after they are
> measured on the hardware documented in
> [docs/environment.md](docs/environment.md).

## Why this project

Compression techniques are easy to apply and easy to misreport. A pruned model
with 90% zero weights is still the same size on disk; an "INT8" model can be
slower than FP32 on a given CPU; a quantized model can lose more accuracy than
the paper promised. This project is built around measuring those claims
honestly:

- **Measured, not assumed.** Every speed and size claim comes from a recorded
  run on a documented machine.
- **Separated concerns.** Compression code never contains evaluation code, so
  the thing being measured cannot influence the measurement.
- **Reproducible by construction.** Seeds, configs, environment snapshots and
  result files are saved together.
- **Explicit about limits.** Unsupported operators, unavailable backends and
  non-comparable measurements are reported, not hidden.

## Architecture

```
                        ┌──────────────────────────────────┐
                        │  CLI: main.py / `nncompress`     │
                        └────────────────┬─────────────────┘
                                         │
        ┌────────────────────────────────┼────────────────────────────────┐
        │                                │                                │
┌───────▼─────────┐            ┌─────────▼─────────┐            ┌─────────▼─────────┐
│  datasets/      │            │  models/          │            │  compression/     │
│  CIFAR-10 load  │            │  ResNet-18 CIFAR  │            │  quantization     │
│  preprocessing  │            │  checkpoint I/O   │            │  pruning          │
│  splits         │            │                   │            │  distillation     │
└───────┬─────────┘            └─────────┬─────────┘            └─────────┬─────────┘
        │                                │                                │
        └────────────────┬───────────────┴────────────────┬───────────────┘
                         │                                │
                ┌────────▼─────────┐            ┌─────────▼─────────┐
                │  evaluation/     │            │  experiments/     │
                │  metrics         │            │  configs (YAML)   │
                │  model size      │            │  results (JSON)   │
                │  latency         │            │  reports (CSV)    │
                │  benchmarking    │            │                   │
                └────────┬─────────┘            └─────────┬─────────┘
                         │                                │
                ┌────────▼────────────────────────────────▼─────────┐
                │        dashboard/ (Streamlit, Phase 7)            │
                │        calls the same library functions           │
                └───────────────────────────────────────────────────┘
```

The dashboard and the CLI are both thin front ends over the same library
functions; compression logic is never duplicated in the UI.

## Repository structure

```text
nn-compression-tool/
├── nncompress/                 # the importable package
│   ├── __init__.py             # version only; cheap to import
│   ├── cli.py                  # argparse CLI (version, env, config-check)
│   ├── config.py               # validated YAML experiment schema
│   ├── environment.py          # software/hardware snapshot for reports
│   ├── paths.py                # pathlib-based artifact locations
│   ├── seeding.py              # deterministic seeding helpers
│   ├── utils/device.py         # device resolution with explicit errors
│   ├── models/                 # Phase 1: architectures + checkpoint loading
│   ├── datasets/               # Phase 1: CIFAR-10 loading
│   ├── evaluation/             # Phase 1/5: metrics, size, latency, benchmark
│   └── compression/            # Phases 2-4: quantization, pruning, distillation
├── experiments/
│   ├── configs/                # YAML experiment definitions (tracked)
│   └── results/                # per-run JSON/CSV output (git-ignored)
├── checkpoints/                # trained weights (git-ignored)
├── reports/                    # generated plots and summaries (git-ignored)
├── dashboard/                  # Phase 7: Streamlit app
├── scripts/                    # Phase 1+: train_baseline.py, run_experiment.py
├── tests/                      # pytest suite
├── docs/environment.md         # setup guide and tested environment
├── main.py                     # CLI entry point
├── pyproject.toml              # packaging + tool configuration
├── requirements*.txt           # pinned dependency sets
└── conftest.py                 # lets pytest import the package from a clone
```

**Why a single `nncompress/` package instead of the flat `compression/`,
`evaluation/`, `models/` layout?** Top-level packages named `models`,
`datasets` and `evaluation` are generic enough to collide with other installed
packages (for example Hugging Face's `datasets`), and they make an editable
install ambiguous. Nesting them under one package keeps the same module names
and responsibilities while making imports unambiguous (`from
nncompress.compression import quantization`).

## Installation

Full details, including CUDA and Apple Silicon notes, are in
[docs/environment.md](docs/environment.md).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# CPU-only PyTorch first, so pip does not pull the multi-GB CUDA build
pip install --index-url https://download.pytorch.org/whl/cpu \
    torch==2.16.0 torchvision==0.29.2

pip install -r requirements-dev.txt
pip install -e .
```

## Quick start

```bash
python main.py version
python main.py env
python main.py config-check experiments/configs/example_baseline.yaml
pytest
```

Expected output shape (values depend on your machine):

```text
$ python main.py env
nncompress_version    : 0.1.0
python_version        : 3.12.3
platform              : Linux-...-x86_64-with-glibc2.39
cpu_count             : 16
torch_version         : 2.16.0+cpu
torch_cuda_available  : False
...
```

```text
$ python main.py config-check experiments/configs/example_baseline.yaml
OK  experiments/configs/example_baseline.yaml
    name   : baseline_resnet18_cifar10
    method : baseline
    seed   : 42
    params : 5 key(s)
```

## Experiment configuration

Experiments are described by small YAML files so a run can be reproduced from
the file alone:

```yaml
schema_version: 1
name: baseline_resnet18_cifar10
method: baseline
seed: 42
description: Reference configuration for the uncompressed baseline.
params:
  dataset: cifar10
  model: resnet18_cifar10
  batch_size: 128
  device: auto
```

`name` and `method` are restricted to a slug pattern because they become
artifact filenames. Unknown top-level keys are rejected rather than ignored, so
a typo fails loudly instead of silently running with a default.

## Roadmap

| Phase | Scope | Status |
| --- | --- | --- |
| 0 | Environment, skeleton, config schema, CLI, tests | **done** |
| 1 | CIFAR-10 loading, CIFAR ResNet-18, baseline training and evaluation | next |
| 2 | Quantization (FP16, dynamic INT8, static INT8) | planned |
| 3 | Pruning (global, layer-wise, structured) + fine-tuning | planned |
| 4 | Knowledge distillation | planned |
| 5 | Unified benchmarking engine, CSV/JSON reports, plots | planned |
| 6 | Constraint-based strategy recommendation | planned |
| 7 | Streamlit dashboard | planned |
| 8 | Finalization, documentation, example results | planned |

## Design principles

- **Checkpoint size ≠ runtime memory.** They are measured and labelled
  separately.
- **Sparsity ≠ smaller files.** Unstructured pruning zeroes values without
  shrinking dense tensors; sparsity and storage are reported as distinct
  metrics.
- **Quantization ≠ faster.** Speedups are measured per device and backend, and
  a model is only called INT8 when the backend actually executes INT8 kernels.
- **No test-set leakage.** Calibration and model selection use a validation
  split; the test split is reserved for final numbers.
- **No fabricated results.** Anything not measured is reported as unavailable.

## Known limitations

- Only the Phase 0 skeleton exists; there is no compression functionality yet.
- The reference machine has no CUDA GPU, so GPU paths are implemented but not
  benchmarked.
- The configuration schema is versioned and will grow as methods are added;
  files written by a newer schema are rejected rather than misread.

## License

MIT — see [LICENSE](LICENSE).
# nn-compression-tool
