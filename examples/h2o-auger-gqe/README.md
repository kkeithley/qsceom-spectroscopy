# H2O Auger GQE example

This example uses the selected circuit from a 2500-epoch GRPO run with seed
2749185631. The bundled `input/artifacts/last.ckpt` combines the saved training
orbitals, paired Hamiltonian, and 60 canonical `exp(+i theta P)` rotations.
It is a lightweight replay checkpoint converted from archived inputs and
contains no model or optimizer weights. It cannot resume training.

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
The checkpoint's float32 training energy is recorded as provenance; the state
energy is evaluated in fp64. Do not combine this input with a separate circuit,
Hamiltonian, or SCF checkpoint. Older checkpoints without embedded inputs are
not supported. Only use checkpoints from trusted sources.

## Training and reproducibility

The manuscript results use a single GQE training run: 2500 epochs, learning
rate 5e-7, 200 initial replay samples, and random seed 2749185631. The run used
PySCF 2.12.1, CUDA-Q 0.14.0, PyTorch 2.11.0, and an NVIDIA H200 GPU. The
subsequent spectroscopy calculation used CUDA-Q 0.15.0.

The molecular-orbital coefficients, active-space Hamiltonian, and mapping
between tokens and Pauli rotations used during training were saved together
with the selected circuit. The spectroscopy calculation reuses these artifacts
in the same orbital basis, without orbital-sign search or energy fitting.

In the training code used for this run, the random seed was set after model
construction. Specifying that seed alone therefore does not guarantee exact
reproduction of the initial model weights or the training trajectory.
Reproduction of the downstream q-sc-EOM/OCA results uses the saved circuit,
orbitals, and Hamiltonian rather than regenerating the circuit through training.
