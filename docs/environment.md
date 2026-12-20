# Environment Setup

This guide covers creating an isolated environment, installing the right
PyTorch build for your hardware, and verifying the installation.

## 1. Prerequisites

| Requirement | Minimum | Notes |
| --- | --- | --- |
| Python | 3.10 | 3.12 is what this project is tested on |
| pip | 23+ | `python -m pip install --upgrade pip` |
| Disk | ~3 GB | CPU wheels + CIFAR-10 (~170 MB) + checkpoints |
| OS | Linux, macOS, Windows | Linux/Ubuntu 24.04 is the tested platform |

Check your interpreter:

```bash
python3 --version
```

## 2. Create a virtual environment

Never install into the system interpreter. On Ubuntu 24.04 the system Python is
marked *externally managed* (PEP 668), so `pip install` outside a virtual
environment fails by design.

```bash
# from the repository root
python3 -m venv .venv
source .venv/bin/activate          # Linux / macOS
# .venv\Scripts\activate           # Windows (PowerShell)

python -m pip install --upgrade pip
```

If `python3 -m venv` reports a missing `ensurepip`, install the venv package:

```bash
sudo apt install python3.12-venv   # Debian / Ubuntu
```

## 3. Install PyTorch for your hardware

### CPU only (default for this project)

```bash
pip install --index-url https://download.pytorch.org/whl/cpu \
    torch==2.16.0 torchvision==0.29.2
```

The CPU wheels are roughly 200 MB. Installing `torch` from PyPI on Linux
instead pulls the CUDA build plus several gigabytes of `nvidia-*` packages,
which is pointless on a machine without an NVIDIA GPU.

### NVIDIA GPU (CUDA)

Pick the CUDA version matching your driver from
<https://pytorch.org/get-started/locally/>, for example:

```bash
pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu124
```

Verify with `nvidia-smi` and `python -c "import torch; print(torch.cuda.is_available())"`.

### Apple Silicon (MPS)

The default macOS wheels include the MPS backend; no special index is needed.
The toolkit accepts `device: mps`, but the initial benchmark target is CPU.

## 4. Install the toolkit

```bash
pip install -r requirements.txt        # core runtime dependencies
pip install -r requirements-dev.txt    # + pytest, for running the tests
pip install -e .                       # install nncompress in editable mode
```

`pip install -e .` is optional: `python main.py ...` works from a clone without
it. It is what provides the `nncompress` console command.

The dashboard dependencies are separate so the core install stays light:

```bash
pip install -r requirements-dashboard.txt
```

## 5. Verify the installation

```bash
python main.py version
python main.py env
python main.py config-check experiments/configs/example_baseline.yaml
pytest
```

`python main.py env` prints the exact software/hardware snapshot that every
benchmark result will embed, so reported numbers can always be traced back to
the machine that produced them.

## 6. Tested environment

The numbers in this repository's reports come from this machine. Results on
other hardware are not comparable without re-running the benchmarks.

| Component | Version |
| --- | --- |
| OS | Ubuntu 24.04.2 LTS (kernel 7.0.0-44-generic), x86_64 |
| CPU | 13th Gen Intel Core i5-1340P, 16 hardware threads |
| GPU | Intel Iris Xe (integrated) — **no CUDA** |
| RAM | 15 GiB |
| Python | 3.12.3 |
| PyTorch | 2.16.0+cpu |
| torchvision | 0.29.2+cpu |
| NumPy | 2.5.5 |
| pandas | 3.1.2 |
| Matplotlib | 3.11.2 |
| pytest | 9.2.0 |

Because this machine has no NVIDIA GPU, all latency and throughput figures are
CPU figures. CUDA code paths are written and guarded, but are not exercised by
the reported benchmarks.

## 7. Environment variables

| Variable | Purpose | Default |
| --- | --- | --- |
| `NNCOMPRESS_ROOT` | Override the project root used to locate artifacts | nearest ancestor with `pyproject.toml` |
| `NNCOMPRESS_DATA_DIR` | Where datasets are downloaded | `<root>/data` |

## 8. Troubleshooting

**`error: externally-managed-environment`** — you are installing outside a
virtual environment. Activate `.venv` first (step 2).

**`ModuleNotFoundError: No module named 'torch'`** — the virtual environment is
not active, or PyTorch was installed into a different interpreter. Check with
`which python` and `python -c "import sys; print(sys.prefix)"`.

**`torch.cuda.is_available()` is `False`** — expected on this machine. Either
the wheel is the CPU build, or no NVIDIA driver is present. The toolkit raises a
clear error if you explicitly request `cuda`; it never silently falls back.

**Very slow `pip install torch`** — you are probably downloading the CUDA build
from PyPI. Use the CPU index URL shown in step 3.

**CIFAR-10 download fails** — the dataset is fetched from
<https://www.cs.toronto.edu/~kriz/cifar.html> on first use. If the network is
restricted, download `cifar-10-python.tar.gz` manually and place it in
`$NNCOMPRESS_DATA_DIR` (default `data/`).
