# Manuscript reference data

This directory contains only manuscript-specific material that is not part of
the ordinary library examples:

- `PROVENANCE.yaml`: key artifact hashes, verified values, and scope limits;
- `paper_manifest.yaml`: mapping from manuscript figures/tables to public inputs;
- `training_history.csv`: the H2O best-so-far GQE history used for Fig. 2;
- `lih_training_history.csv`: the LiH best-so-far GQE history used for Supporting Information Fig. 5;
- `analysis/`: fixed-sector sensitivity and CASCI state matching;
- `resource_analysis/`: circuit and measurement-resource estimates;

The inputs for Figures 3 and 4 and Tables 2 and 3 cover only the methods
distributed here, not external literature or experimental comparisons.

Runnable configs, GQE replay checkpoints, saved VQE parameters, and expected
workflow outputs are under `examples/`. GQE training and trainer checkpoints
are maintained separately in [`gqe-cudaq-auger`](https://github.com/kkeithley/gqe-cudaq-auger)
and are not reproduced here.

The Moddeman experimental digitization and intermediate literature
transcriptions are not redistributed; cite the original publications.
