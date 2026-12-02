"""Molecule setup stage shared by all spectroscopy workflows."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class MoleculeSetup:
    """SCF-level molecule data in the full spatial-orbital basis.

    `ao_dipole_integrals_au[axis, ao_i, ao_j]` uses PySCF's length-gauge
    position operator in atomic units.
    """

    geometry: tuple[tuple[str, tuple[float, float, float]], ...]
    basis: str
    charge: int
    multiplicity: int
    use_symmetry: bool
    point_group: str | None
    full_spatial_orbital_count: int
    electron_counts_full: tuple[int, int]
    mo_coefficients: np.ndarray
    mo_occupation_numbers: np.ndarray
    mo_energies_hartree: np.ndarray
    ao_dipole_integrals_au: np.ndarray
    spatial_irrep_labels_full: tuple[str, ...]
    spatial_irrep_ids_full: tuple[int, ...]
    nuclear_repulsion_energy_hartree: float
    pyscf_molecule: Any
    pyscf_mean_field: Any
    openfermion_molecule: Any | None = None
    orbital_checkpoint: dict[str, str] | None = None


def build_molecule_setup(
    *,
    geometry: tuple[tuple[str, tuple[float, float, float]], ...],
    basis: str,
    charge: int,
    multiplicity: int,
    use_symmetry: bool,
    point_group: str | None,
    build_openfermion_molecule: bool,
    scf_checkpoint_path: str | None = None,
    training_inputs: dict[str, Any] | None = None,
) -> MoleculeSetup:
    """Build SCF data, or use saved RHF orbitals without rerunning SCF.

    A checkpoint preserves its orbital order and signs for all later stages.
    """

    if scf_checkpoint_path is not None and training_inputs is not None:
        raise ValueError("Specify only one orbital source: SCF or GQE checkpoint")

    from qsceom_spectroscopy.chemistry.symmetry_utils import (
        build_symmetry_molecule,
        get_irrep_labels,
    )

    symmetry_argument: bool | str
    if use_symmetry and point_group is not None:
        symmetry_argument = point_group
    else:
        symmetry_argument = bool(use_symmetry)

    if training_inputs is not None:
        from qsceom_spectroscopy.flow.saved_orbitals import restore_training_rhf

        pyscf_molecule, pyscf_mean_field = restore_training_rhf(
            training_inputs, geometry=geometry, basis=basis, charge=charge,
            multiplicity=multiplicity, symmetry=symmetry_argument,
        )
    elif scf_checkpoint_path is None:
        pyscf_molecule, pyscf_mean_field = build_symmetry_molecule(
            list(geometry),
            basis,
            charge=charge,
            multiplicity=multiplicity,
            symmetry=symmetry_argument,
        )
    else:
        from qsceom_spectroscopy.flow.saved_orbitals import load_saved_rhf

        pyscf_molecule, pyscf_mean_field = load_saved_rhf(
            scf_checkpoint_path,
            geometry=geometry,
            basis=basis,
            charge=charge,
            multiplicity=multiplicity,
            symmetry=symmetry_argument,
        )

    spatial_irrep_labels_full: tuple[str, ...]
    spatial_irrep_ids_full: tuple[int, ...]
    if use_symmetry:
        spatial_irrep_labels_full = tuple(get_irrep_labels(pyscf_molecule, pyscf_mean_field))
        spatial_irrep_ids_full = tuple(int(value) for value in pyscf_mean_field.orbsym)
        point_group_name = point_group or str(getattr(pyscf_molecule, "groupname", "C1"))
    else:
        spatial_orbital_count = int(pyscf_mean_field.mo_coeff.shape[1])
        spatial_irrep_labels_full = tuple("A" for _ in range(spatial_orbital_count))
        spatial_irrep_ids_full = tuple(0 for _ in range(spatial_orbital_count))
        point_group_name = "C1"

    openfermion_molecule = None
    if build_openfermion_molecule:
        # Reuse the symmetry-aware SCF calculation above.  Running
        # ``openfermionpyscf.run_pyscf`` here used to perform a second,
        # independent SCF calculation and could therefore put VQE and GQE in
        # different MO bases.  ``PyscfMolecularData`` computes its integrals
        # lazily from the attached PySCF objects, so no electronic-structure
        # calculation is repeated.
        from openfermionpyscf import PyscfMolecularData

        openfermion_molecule = PyscfMolecularData(
            list(geometry),
            basis,
            multiplicity,
            charge,
        )
        openfermion_molecule._pyscf_data["mol"] = pyscf_molecule
        openfermion_molecule._pyscf_data["scf"] = pyscf_mean_field
        openfermion_molecule.nuclear_repulsion = float(pyscf_molecule.energy_nuc())
        openfermion_molecule.hf_energy = float(pyscf_mean_field.e_tot)
        openfermion_molecule.n_orbitals = int(pyscf_mean_field.mo_coeff.shape[1])
        openfermion_molecule.n_electrons = int(sum(pyscf_molecule.nelec))
        openfermion_molecule.orbital_energies = np.asarray(
            pyscf_mean_field.mo_energy,
            dtype=float,
        )

    ao_dipole_integrals_au = np.asarray(
        pyscf_molecule.intor("int1e_r", comp=3),
        dtype=float,
    )

    orbital_checkpoint = None
    if scf_checkpoint_path is not None:
        orbital_checkpoint = {
            "path": str(Path(scf_checkpoint_path).resolve()),
            "sha256": hashlib.sha256(Path(scf_checkpoint_path).read_bytes()).hexdigest(),
        }

    return MoleculeSetup(
        geometry=geometry,
        basis=basis,
        charge=int(charge),
        multiplicity=int(multiplicity),
        use_symmetry=bool(use_symmetry),
        point_group=point_group_name,
        full_spatial_orbital_count=int(pyscf_mean_field.mo_coeff.shape[1]),
        electron_counts_full=tuple(int(value) for value in pyscf_molecule.nelec),
        mo_coefficients=np.asarray(pyscf_mean_field.mo_coeff, dtype=float),
        mo_occupation_numbers=np.asarray(pyscf_mean_field.mo_occ, dtype=float),
        mo_energies_hartree=np.asarray(pyscf_mean_field.mo_energy, dtype=float),
        ao_dipole_integrals_au=ao_dipole_integrals_au,
        spatial_irrep_labels_full=spatial_irrep_labels_full,
        spatial_irrep_ids_full=spatial_irrep_ids_full,
        nuclear_repulsion_energy_hartree=float(pyscf_molecule.energy_nuc()),
        pyscf_molecule=pyscf_molecule,
        pyscf_mean_field=pyscf_mean_field,
        openfermion_molecule=openfermion_molecule,
        orbital_checkpoint=orbital_checkpoint,
    )


__all__ = ["MoleculeSetup", "build_molecule_setup"]
