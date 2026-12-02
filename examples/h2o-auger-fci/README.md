# H2O Auger FCI example

Copy this complete directory to `runs/`, enter the copied directory, inspect
`input/config.yaml`, and run `sbatch run.sbatch`. Fresh files are written to
`output/`; `expected/` is the checked-in FCI reference for comparison. The
Slurm script calls the ordinary `qsceom --config ...` command; the YAML selects
the Auger workflow.
