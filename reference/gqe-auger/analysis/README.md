# Manuscript diagnostics

This directory contains the fixed numerical diagnostics used by the associated
manuscript. They are supporting analyses, not runtime modules of the installed
package.

- `casci_state_matching/` records the one-to-one, same-spin/same-irrep
  assignment between exact-sector-projected GQE q-sc-EOM states and
  core-filled CASCI states.
- `sector_projection/` records target fixed-`(N,M_S)` weights and the
  a-posteriori projection sensitivity of the Auger spectrum.

Both analyses start from the selected H2O circuit and ordinary public workflow
configuration. Their scripts intentionally write to a new output directory and
refuse to overwrite existing results.
