"""Orbital-space stage shared by all spectroscopy workflows."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OrbitalSpace:
    """Orbital partitions used by the reference and EOM stages."""

    frozen_core_spatial_orbitals: tuple[int, ...]
    reference_active_spatial_orbitals: tuple[int, ...]
    eom_active_spatial_orbitals: tuple[int, ...]
    reference_active_electron_counts: tuple[int, int]
    eom_active_electron_counts: tuple[int, int]
    core_hole_spatial_orbital: int
    full_to_eom_active: tuple[int, ...]
    spatial_irrep_labels_reference_active: tuple[str, ...]

    @property
    def eom_valence_spatial_orbitals(self) -> tuple[int, ...]:
        """Return full-space EOM orbital indices excluding the core-hole orbital."""

        return tuple(
            spatial_orbital
            for spatial_orbital in self.eom_active_spatial_orbitals
            if spatial_orbital != self.core_hole_spatial_orbital
        )

    @property
    def core_hole_eom_active_index(self) -> int:
        """Return the core-hole orbital index within the EOM-active basis."""

        return self.full_to_eom_active[self.core_hole_spatial_orbital]


def _mapping_from_full(
    full_spatial_orbital_count: int, active_spatial_orbitals: tuple[int, ...]
) -> tuple[int, ...]:
    mapping = [-1] * int(full_spatial_orbital_count)
    for active_index, full_spatial_orbital in enumerate(active_spatial_orbitals):
        mapping[int(full_spatial_orbital)] = int(active_index)
    return tuple(mapping)


def build_orbital_space(
    *,
    full_spatial_orbital_count: int,
    electron_counts_full: tuple[int, int],
    mo_occupation_numbers,
    spatial_irrep_labels_full: tuple[str, ...],
    frozen_core_spatial_orbitals: tuple[int, ...],
    core_hole_spatial_orbital: int,
    restore_frozen_core_for_eom: bool,
) -> OrbitalSpace:
    """Partition full, reference-active, and EOM-active spatial orbital spaces."""

    if len(spatial_irrep_labels_full) != int(full_spatial_orbital_count):
        raise ValueError(
            "spatial_irrep_labels_full length must match the full spatial orbital count"
        )
    if core_hole_spatial_orbital < 0 or core_hole_spatial_orbital >= int(
        full_spatial_orbital_count
    ):
        raise ValueError("core_hole_spatial_orbital must refer to one full-space spatial orbital")

    frozen_unique = tuple(sorted(set(int(index) for index in frozen_core_spatial_orbitals)))
    if len(frozen_unique) != len(frozen_core_spatial_orbitals):
        raise ValueError("frozen_core_spatial_orbitals must not contain duplicates")
    for frozen_spatial_orbital in frozen_unique:
        if frozen_spatial_orbital < 0 or frozen_spatial_orbital >= int(full_spatial_orbital_count):
            raise ValueError("frozen_core_spatial_orbitals contains an out-of-range index")
        occupation = float(mo_occupation_numbers[frozen_spatial_orbital])
        if abs(occupation - 2.0) > 1.0e-8:
            raise ValueError(
                "frozen_core_spatial_orbitals must be doubly occupied in the SCF reference"
            )

    reference_active_spatial_orbitals = tuple(
        spatial_orbital
        for spatial_orbital in range(int(full_spatial_orbital_count))
        if spatial_orbital not in frozen_unique
    )
    if not reference_active_spatial_orbitals:
        raise ValueError("reference_active_spatial_orbitals must not be empty")

    if restore_frozen_core_for_eom:
        eom_active_spatial_orbitals = tuple(range(int(full_spatial_orbital_count)))
        eom_active_electron_counts = tuple(int(value) for value in electron_counts_full)
    else:
        eom_active_spatial_orbitals = reference_active_spatial_orbitals
        frozen_count = len(frozen_unique)
        eom_active_electron_counts = (
            int(electron_counts_full[0]) - frozen_count,
            int(electron_counts_full[1]) - frozen_count,
        )

    reference_active_electron_counts = (
        int(electron_counts_full[0]) - len(frozen_unique),
        int(electron_counts_full[1]) - len(frozen_unique),
    )
    if reference_active_electron_counts[0] < 0 or reference_active_electron_counts[1] < 0:
        raise ValueError("frozen_core_spatial_orbitals remove more electrons than the molecule has")
    if (
        not restore_frozen_core_for_eom
        and core_hole_spatial_orbital not in reference_active_spatial_orbitals
    ):
        raise ValueError(
            "core_hole_spatial_orbital must be present in the active space when "
            "restore_frozen_core_for_eom=false"
        )

    return OrbitalSpace(
        frozen_core_spatial_orbitals=frozen_unique,
        reference_active_spatial_orbitals=reference_active_spatial_orbitals,
        eom_active_spatial_orbitals=eom_active_spatial_orbitals,
        reference_active_electron_counts=reference_active_electron_counts,
        eom_active_electron_counts=eom_active_electron_counts,
        core_hole_spatial_orbital=int(core_hole_spatial_orbital),
        full_to_eom_active=_mapping_from_full(
            int(full_spatial_orbital_count), eom_active_spatial_orbitals
        ),
        spatial_irrep_labels_reference_active=tuple(
            spatial_irrep_labels_full[index] for index in reference_active_spatial_orbitals
        ),
    )


__all__ = ["OrbitalSpace", "build_orbital_space"]
