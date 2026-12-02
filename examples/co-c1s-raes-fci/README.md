# CO C 1s RAES FCI example

This example computes the resonant Auger spectrum of CO at the C K edge with
the ordinary FCI workflow and an STO-3G molecular basis. In the pinned PySCF
canonical-MO ordering, spatial orbital 1 is the C 1s orbital.

The two inactive orbitals, selected B2-singlet root 0, and kinetic-energy axis
are chosen to compare against the corresponding fixed-orbital OpenMolcas
`RASSCF/CIOnly -> RASSI -> AugerOca` calculation. Root numbering is applied
after the FCI core-excited states are filtered by spin and spatial symmetry.

Copy this complete directory below `runs/`, enter the copied directory, and
run `sbatch run.sbatch`. Fresh files are written to `output/`; `expected/`
contains the checked-in FCI reference generated from the same input.
