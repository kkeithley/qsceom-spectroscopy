# Fixed-sector projection sensitivity

`run_sector_projection_diagnostic.py` keeps the raw q-sc-EOM eigenvectors
fixed, masks each vector into the target particle-number and `M_S` sector,
renormalizes it, and recomputes diagonal energies and Auger amplitudes. The
projected vectors are not re-diagonalized; this is a sensitivity diagnostic,
not a projected q-sc-EOM method.

The checked-in state, stick, spectrum, and summary files are the accepted
outputs used for the manuscript appendix and its supporting sensitivity
metrics. The calculation is state-vector based and should be submitted through
the site-appropriate batch system rather than run on a login node.

Example invocation from the repository root:

```bash
python reference/gqe-auger/analysis/sector_projection/run_sector_projection_diagnostic.py \
  --config examples/h2o-auger-gqe/input/config.yaml \
  --output runs/sector-projection
```
