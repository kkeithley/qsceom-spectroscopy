# Examples

Each directory is a normal `qsceom` calculation, not a special paper workflow.
The H2O Auger examples and the LiH XAS example use the molecular models,
selected GQE circuits, and saved VQE parameters from the Auger manuscript and
its Supporting Information. All quantum examples use the portable `qpp-cpu`
backend with double-precision statevector evaluation.

The two CO examples exercise the ordinary FCI resonant-Auger workflow in an
STO-3G basis at the C and O K edges:

- `co-c1s-raes-fci`
- `co-o1s-raes-fci`

To keep the checkout clean, copy a complete directory to the ignored `runs/`
directory and submit it from there:

```bash
mkdir -p runs
cp -a examples/h2o-auger-vqe runs/h2o-auger-vqe-001
cd runs/h2o-auger-vqe-001
sbatch run.sbatch
```

`input/` is the complete calculation input, `output/` is created by a run, and
`expected/` is a read-only published-result snapshot for comparison.

Slurm is optional. From a copied example directory, the corresponding
interactive command is:

```bash
../../.venv/bin/qsceom --config input/config.yaml --output output
```

The Slurm templates intentionally omit site-specific partition, account, and
node names. Add those directives for the local cluster before submission.
