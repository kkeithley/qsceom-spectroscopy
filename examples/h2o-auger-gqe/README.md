# H2O Auger GQE example

This example uses the selected circuit from a 2500-epoch GRPO run with seed
2749185631 (`configs/paper.yaml` in `gqe-cudaq-auger`). The bundled
`input/artifacts/last.ckpt` stores the saved training orbitals, paired
Hamiltonian, operator pool, and selected 60-token `exp(+i theta P)` sequence
without model or optimizer weights.

Install the checkpoint dependency from the repository root:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -c constraints.txt -e ".[cudaq,plot,gqe-checkpoint]"
```

From the example directory, run `qsceom --config input/config.yaml --output output`
with that environment active. The `expected/` directory
contains the verified 112-transition spectrum, diagnostics and reusable NPZ
bundle. Its reference energy is -75.0119979944205 Hartree and its spectrum
maximum is 505.4939236994 eV. The GQE target-(N,Ms) weight is 0.9999424991.
Training history, numerical comparisons and provenance are under
`reference/gqe-auger/` relative to the repository root.

## Use a new GQE training run

The current companion trainer stores raw `training_inputs` inside
`extra_info` of `models/last.ckpt`. The existing selected token sequence is
stored beside them. The spectroscopy runtime reconstructs the exact orbitals,
and token rotations from this single file. No GPT-2 model is built. It evaluates
RHF metadata at the saved density without optimizing or changing the orbitals,
then builds the Hamiltonian in that basis for the ordinary GQE/q-sc-EOM/OCA
pipeline.

For a run trained after the embedded-input change, copy one data file:

```bash
training_run=../gqe-cudaq-auger/runs/h2o-002/output
run_dir=runs/h2o-auger-gqe-002
mkdir -p "$run_dir/input/artifacts" "$run_dir/slurm_logs"
cp examples/h2o-auger-gqe/input/config.yaml "$run_dir/input/config.yaml"
cp examples/h2o-auger-gqe/run.sbatch "$run_dir/"
cp "$training_run/models/last.ckpt" "$run_dir/input/artifacts/"
cd "$run_dir"
sbatch run.sbatch
```

Add your cluster's partition and node options to `sbatch` as appropriate.
For a different molecule, update geometry, basis, orbital-space and task settings.
The input config must agree with the embedded molecule and orbital partition.
The state energy and downstream q-sc-EOM matrices are evaluated in double
precision (`fp64`). Older checkpoints without embedded `training_inputs` are
not supported.

## Training and reproducibility

The manuscript results use a 2500-epoch GQE run with learning rate `5e-7`, 200
initial replay samples, and seed `2749185631` (PySCF 2.12.1, CUDA-Q 0.14.0,
PyTorch 2.11.0, NVIDIA H200 GPU); the downstream spectroscopy calculation used
CUDA-Q 0.15.0.

The molecular-orbital coefficients, active-space Hamiltonian, and operator pool
used during training are stored alongside the selected token sequence in
`last.ckpt`. Downstream q-sc-EOM and OCA calculations replay these saved inputs
directly in the same molecular-orbital basis so that spectroscopy results are
deterministic and independent of GPU training hardware.
