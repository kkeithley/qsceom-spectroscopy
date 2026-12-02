"""Shared active-space integral builder for FCI spectroscopy workflows."""

from __future__ import annotations

import numpy as np

from qsceom_spectroscopy.flow import MoleculeSetup, OrbitalSpace


def build_fci_space_integrals(
    molecule_setup: MoleculeSetup,
    *,
    active_spatial_orbitals: tuple[int, ...],
    active_electron_counts: tuple[int, int],
    frozen_core_spatial_orbitals: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, tuple[int, int], tuple[int, ...]]:
    """Return MO integrals for an explicitly specified FCI active space."""

    from pyscf import ao2mo

    active_coefficients = molecule_setup.mo_coefficients[:, list(active_spatial_orbitals)]
    frozen_coefficients = molecule_setup.mo_coefficients[:, list(frozen_core_spatial_orbitals)]

    frozen_in_active_space = set(int(index) for index in frozen_core_spatial_orbitals).issubset(
        set(int(index) for index in active_spatial_orbitals)
    )

    if len(frozen_core_spatial_orbitals) > 0 and not frozen_in_active_space:
        frozen_density = 2.0 * frozen_coefficients @ frozen_coefficients.T.conj()
        effective_core_potential = molecule_setup.pyscf_mean_field.get_veff(
            molecule_setup.pyscf_molecule,
            frozen_density,
        )
        if np.asarray(effective_core_potential).ndim == 3:
            effective_core_potential = np.mean(np.asarray(effective_core_potential), axis=0)
        effective_hcore = molecule_setup.pyscf_mean_field.get_hcore() + effective_core_potential
    else:
        effective_hcore = molecule_setup.pyscf_mean_field.get_hcore()

    h1e_mo = active_coefficients.T @ effective_hcore @ active_coefficients
    eri_mo = ao2mo.restore(
        1,
        ao2mo.full(molecule_setup.pyscf_molecule, active_coefficients, verbose=0),
        len(active_spatial_orbitals),
    )
    return (
        np.asarray(h1e_mo, dtype=float),
        np.asarray(eri_mo, dtype=float),
        active_electron_counts,
        active_spatial_orbitals,
    )


def build_fci_active_space_integrals(
    molecule_setup: MoleculeSetup,
    orbital_space: OrbitalSpace,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int], tuple[int, ...]]:
    """Return EOM-space MO integrals in the spatial-orbital basis.

    The returned integrals always use the `orbital_space.eom_active_spatial_orbitals`
    ordering. Frozen-core Coulomb and exchange contributions are folded into the
    one-electron operator only when the frozen orbitals are excluded from the
    active space. If the frozen orbitals are restored for the EOM calculation,
    they are already represented explicitly and must not be added again through
    a mean-field core potential.
    """

    return build_fci_space_integrals(
        molecule_setup,
        active_spatial_orbitals=orbital_space.eom_active_spatial_orbitals,
        active_electron_counts=orbital_space.eom_active_electron_counts,
        frozen_core_spatial_orbitals=orbital_space.frozen_core_spatial_orbitals,
    )


def compute_fci_space_energy_offset_hartree(
    molecule_setup: MoleculeSetup,
    *,
    active_spatial_orbitals: tuple[int, ...],
    frozen_core_spatial_orbitals: tuple[int, ...],
) -> float:
    """Return the constant needed to convert the active FCI energy to a total energy.

    ``pyscf.fci`` returns the electronic energy of the active Hamiltonian.  The
    molecular total energy additionally contains the nuclear repulsion and, when
    frozen orbitals are excluded from the active space, their electronic energy.
    The latter is the same closed-shell frozen-core contribution whose potential
    is folded into the active one-electron integrals above.
    """

    active_spatial_orbital_set = set(int(index) for index in active_spatial_orbitals)
    frozen_spatial_orbitals = tuple(int(index) for index in frozen_core_spatial_orbitals)
    frozen_in_active_space = set(frozen_spatial_orbitals).issubset(
        active_spatial_orbital_set
    )

    energy_offset_hartree = float(molecule_setup.nuclear_repulsion_energy_hartree)
    if not frozen_spatial_orbitals or frozen_in_active_space:
        return energy_offset_hartree

    frozen_coefficients = molecule_setup.mo_coefficients[:, list(frozen_spatial_orbitals)]
    frozen_density = 2.0 * frozen_coefficients @ frozen_coefficients.T.conj()
    mean_field = molecule_setup.pyscf_mean_field
    hcore = np.asarray(mean_field.get_hcore())
    frozen_potential = np.asarray(
        mean_field.get_veff(molecule_setup.pyscf_molecule, frozen_density)
    )
    if frozen_potential.ndim == 3:
        frozen_potential = np.mean(frozen_potential, axis=0)

    frozen_electronic_energy = np.einsum("ij,ji->", frozen_density, hcore)
    frozen_electronic_energy += 0.5 * np.einsum(
        "ij,ji->", frozen_density, frozen_potential
    )
    return energy_offset_hartree + float(np.real_if_close(frozen_electronic_energy))


def compute_fci_energy_offset_hartree(
    molecule_setup: MoleculeSetup,
    orbital_space: OrbitalSpace,
) -> float:
    """Return the total-energy offset for the configured EOM active space."""

    return compute_fci_space_energy_offset_hartree(
        molecule_setup,
        active_spatial_orbitals=orbital_space.eom_active_spatial_orbitals,
        frozen_core_spatial_orbitals=orbital_space.frozen_core_spatial_orbitals,
    )


__all__ = [
    "build_fci_active_space_integrals",
    "build_fci_space_integrals",
    "compute_fci_energy_offset_hartree",
    "compute_fci_space_energy_offset_hartree",
]
