# CASCI state matching

`run_fci_state_matching.py` projects the retained GQE q-sc-EOM vectors into the
target `(N=8,M_S=0)` sector for state identification only, constructs the
same-model core-filled CASCI states, and performs a maximum-total-squared-
overlap Hungarian assignment independently within each spin and `C2v` irrep.
Tabulated GQE energies and intensities remain the unprojected workflow values.
For the strongly mixed `2a1^-1 1b2^-1` singlet channel, determinant-resolved
analysis identifies GQE `B2` root 9 (`W2h=0.507760`, total 2h weight
`0.507931`) and CASCI singlet `B2` root 22 (`W2h=0.560966`, total 2h weight
`0.574118`); their squared overlap is `0.391005`.

The checked-in CSV/NPZ/JSON files are the accepted outputs used to construct
the CASCI columns and overlap diagnostics of the manuscript channel table.
The calculation is state-vector based and should be submitted through the
site-appropriate batch system rather than run on a login node.

Example invocation from the repository root:

```bash
python reference/gqe-auger/analysis/casci_state_matching/run_fci_state_matching.py \
  --gqe-config examples/h2o-auger-gqe/input/config.yaml \
  --fci-config examples/h2o-auger-fci/input/config.yaml \
  --channel-map reference/gqe-auger/analysis/casci_state_matching/channel_map.csv \
  --table2-source reference/gqe-auger/analysis/casci_state_matching/table2_channels.csv \
  --output runs/casci-state-matching
```
