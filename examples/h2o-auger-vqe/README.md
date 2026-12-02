# H2O Auger VQE example

Copy this complete directory to `runs/`, enter the copied directory, inspect
`input/config.yaml`, and run `sbatch run.sbatch`. The saved UCCSD parameters are
under `input/artifacts/`. Fresh files are written to `output/`, with `expected/`
retained for comparison. The Slurm script calls the ordinary
`qsceom --config ...` command; the YAML selects the Auger workflow.
