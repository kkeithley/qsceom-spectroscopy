# Resource-analysis data

`gate_counts.csv` contains logical gate counts for active/full and
HF/unitary-only circuit variants. The depth column is intentionally left blank
because no hardware-aware depth is claimed. `reported_table1.csv` records the
energy, frozen-core FCI error, and VQE-relative error rows printed in manuscript
Table 2, together with the logical (pre-transpilation) gate counts. The
transpiled gate counts printed in Table 2 are in `transpiled_gate_counts.csv`.

For the selected GRPO-configured H2O run, each of the 60 tokens is one Pauli
rotation. Under the same logical decomposition as VQE, the selected GQE circuit
contains 1,076 gates including 528 CNOTs, versus 2,628 gates and 1,504 CNOTs
for the selected VQE circuit. These are state-preparation counts for unequal-
energy selected circuits; they exclude training, measurements, finite-shot
costs, connectivity, and hardware compilation.

`vqe_compilation_sequence.json` preserves the 204 ordered Pauli rotations
obtained by exact Clifford-frame conjugation of the production UCCSD
decomposition used for the manuscript. Its statevector is checked numerically
against the production CUDA-Q VQE state before use; hashes are not compared.
Reordering commuting factors gives an equivalent state but can change compiler
costs; the library's UCCSD constructor (`qiskit_transpilation.py`) emits this
same CUDA-Q Clifford-frame Pauli order directly.

The saved VQE parameters used by the downstream spectrum agree with the VQE
energy printed in Table 2; the verified values are summarized in
`../PROVENANCE.yaml`.

`measurement_workload.csv` records formal expectation-value reconstruction
counts. The total is 47,140: 3,244 for IP/DIP M matrices and 43,896 for the
transition RDM. One count is one scalar expectation value of one Hermitian
operator on one basis or superposition state. The scope excludes S2 and
orbital-number matrices as well as Pauli expansion, grouping, shots,
state-preparation overhead, uncertainty, connectivity, and hardware mapping.

`build_hardware_aware_metrics.py` is the short, top-level reproduction script.
It constructs the production reference unitaries from `src/`, asks CUDA-Q to
count their logical resources, constructs concise operator-level Qiskit
circuits with `PauliEvolutionGate`, and verifies their statevectors and VQE
Hamiltonian energy against the production calculation before transpilation. The
Qiskit construction is isolated in
`src/qsceom_spectroscopy/solvers/qiskit_transpilation.py`; the unrelated Pauli
measurement analysis is isolated in `measurement_resources.py`.

The verified 12-qubit circuits are transpiled with Qiskit 2.2.3/rustworkx
0.18.1, optimization level 3, SABRE layout/routing, and seed 2749185631 to
an unconstrained fully connected target and a bidirectional linear coupling map with the
common basis-gate set `rz sx x cx`.
The fully connected target isolates basis translation and compiler
optimization from connectivity-induced routing; the linear target adds a
restrictive routing constraint. No optimization over transpiler seeds is
performed. Gate totals and depths are unweighted, count `rz` as a gate, and do
not use durations, calibration data, or error rates. The resulting four
target--method rows are written to `transpiled_gate_counts.csv`.

For measurements, `measurement_resources.py` regenerates the full 14-qubit STO-3G Hamiltonian
and the symmetry-resolved spin-adapted Auger operators, removes identity terms,
merges duplicate Pauli strings needed on the same prepared state, and applies
`SparsePauliOp.group_commuting(qubit_wise=True)`. The detailed and summarized
results are written to `pauli_grouping_by_stage.csv` and
`pauli_measurement_counts.csv`; full provenance and exclusions are recorded in
`hardware_aware_metrics.json`. This is an offline resource analysis, the QWC
group count is heuristic rather than guaranteed minimal, and the grouped
measurements were not used for the noiseless state-vector spectra. QWC settings
remain pre-shot counts and exclude variances, covariances, measurement-basis
gates, and q-sc-EOM excitation/superposition-state preparation.

Run the analysis from the repository root with the resource and GQE checkpoint extras installed:

```bash
python -m pip install -e '.[cudaq,resource,gqe-checkpoint]'
python reference/gqe-auger/resource_analysis/build_hardware_aware_metrics.py
```
