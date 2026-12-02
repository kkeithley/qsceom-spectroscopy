# LiH XAS GQE example

This example reproduces the Supporting Information LiH X-ray absorption
spectroscopy (XAS) calculation using the selected 20-token circuit from a
100-epoch GRPO run with seed 2749185631 (`configs/paper_lih.yaml` in
`gqe-cudaq-auger`). The bundled `input/artifacts/last.ckpt` stores the saved
training orbitals, paired Hamiltonian, operator pool, and selected 20-token
`exp(+i theta P)` sequence without model or optimizer weights.

Copy this complete directory to `runs/`, enter the copied directory, inspect
`input/config.yaml`, and run `sbatch run.sbatch` (adding cluster-specific
partition and node flags as needed) or run `qsceom --config input/config.yaml
--output output` with the `[cudaq,plot,gqe-checkpoint]` environment active.
Fresh files are written to `output/`, with `expected/` retained for comparison.

In double precision, the 10-qubit frozen-core circuit replays at
`-7.880970931095393` Ha (`1.126` mHa above `CASCI(2e,5o)` =
`-7.882096599921154` Ha), with target `(N,M_S)` sector weight `0.9999148086`.
Restoring the Li `1s` core orbital gives a 12-qubit CVS-EE q-sc-EOM calculation
across the `C2v` `A1`, `B1`, and `B2` blocks, producing 46 transitions and a
Gaussian-broadened (`HWHM = 0.4` eV) XAS curve peaking at `58.010` eV. Training
history and metadata are under `reference/gqe-auger/`.

