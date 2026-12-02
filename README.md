# qsceom-spectroscopy

## Overview

`qsceom-spectroscopy` is a Python library and command-line tool for Auger,
X-ray absorption (XAS), X-ray photoelectron (XPS), and resonant Auger (RAES)
spectroscopy. A YAML configuration selects the workflow and reference method
(FCI, VQE, or GQE, depending on the workflow). GQE runs read a self-contained
`last.ckpt`; this package does not train circuits.
Created and implemented by Shunsuke Yamamoto.

## Contents

- [`src/qsceom_spectroscopy/`](src/qsceom_spectroscopy/): CLI and spectroscopy
  implementation. The quantum Auger calculation and its diagnostics are in
  [`auger/qsceom.py`](src/qsceom_spectroscopy/auger/qsceom.py) and
  [`auger/diagnostics.py`](src/qsceom_spectroscopy/auger/diagnostics.py).
- [`examples/`](examples/): runnable cases with YAML and supporting files in
  `input/`, reference outputs in `expected/`, and a `run.sbatch` script.
- [`reference/gqe-auger/`](reference/gqe-auger/): supporting data and analysis
  for the GQE Auger study.

Cite this software using [`CITATION.cff`](CITATION.cff). The project code is
[Apache-2.0](LICENSE), copyright 2026 the paper authors and software
contributors. The bundled OpenMolcas `OCA.dat` retains its original copyright
notice and [LGPL-2.1-only license](LICENSES/LGPL-2.1-only.txt). The separate
GQE training implementation was originally authored by Kohei Nakaji, with the
base version provided by Ryota Kemmoku and manuscript workflow modifications
by Shunsuke Yamamoto.

## Installation

Python 3.10 or later is required. From the repository root, create a virtual
environment (Python 3.12 is used below):

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e ".[plot]"
```

For VQE or GQE, install the CUDA-Q dependencies in the same environment:

```bash
.venv/bin/python -m pip install -c constraints.txt -e ".[cudaq,plot]"
```

For GQE, include the checkpoint reader:

```bash
.venv/bin/python -m pip install -c constraints.txt -e ".[cudaq,plot,gqe-checkpoint]"
```

For transpiled reference-circuit gate counts (`qsceom-resources`), include the
`resource` extra:

```bash
.venv/bin/python -m pip install -c constraints.txt -e ".[cudaq,plot,gqe-checkpoint,resource]"
```

See the [H2O GQE example](examples/h2o-auger-gqe/README.md) for bundled and
newly trained checkpoints.

## Running

From the repository root, copy an example to `runs/` so its inputs and
reference outputs remain unchanged. The H2O Auger FCI example does not need
CUDA-Q.

```bash
mkdir -p runs
cp -a examples/h2o-auger-fci runs/h2o-auger-fci-001
cd runs/h2o-auger-fci-001
```

### Direct execution

On a machine where interactive computation is permitted:

```bash
../../.venv/bin/qsceom --config input/config.yaml --output output
```

### Slurm

Adjust the resource requests in `run.sbatch` for your cluster, including the
partition, account, and GPU requests if needed. Submit from the copied run
directory:

```bash
mkdir -p slurm_logs
sbatch run.sbatch
```

Both methods write results to `output/`. Compare them with the reference
files in `expected/`. Slurm job logs are written to `slurm_logs/`.

## Circuit resource counts

With `.[cudaq,resource]` installed (plus `gqe-checkpoint` for `.ckpt` inputs),
`qsceom-resources` reports logical and Qiskit-transpiled gate counts (`all_to_all`
and bidirectional `lnn`, optimization level 3, SABRE, `{rz, sx, x, cx}`) directly
from a GQE checkpoint, saved VQE parameter JSON, Pauli-rotation sequence JSON,
or workflow YAML:

```bash
.venv/bin/qsceom-resources examples/h2o-auger-gqe/input/artifacts/last.ckpt
.venv/bin/qsceom-resources \
  examples/h2o-auger-vqe/input/config.yaml \
  examples/h2o-auger-gqe/input/config.yaml \
  --output runs/gate_counts.csv
```

