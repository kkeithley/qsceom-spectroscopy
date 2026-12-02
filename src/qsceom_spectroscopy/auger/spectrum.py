"""Auger spectrum construction from two-body transition RDMs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qsceom_spectroscopy.flow import (
    BroadenedSpectrum,
    MoleculeSetup,
    OrbitalSpace,
    PreparedReferenceState,
    SpectrumStickSet,
    TransitionRdm2,
    gaussian_broaden,
)
from qsceom_spectroscopy.flow.oca import (
    build_element_mbs_projection,
    compute_oca_intensity_from_spatial_transition_rdm,
    load_oca_spec_for_element,
)
from qsceom_spectroscopy.types import HARTREE_TO_EV


@dataclass(frozen=True)
class AugerSpectrumResult:
    """Discrete Auger channels and their Gaussian-broadened spectrum."""

    stick_spectrum: SpectrumStickSet
    broadened_spectrum: BroadenedSpectrum


def _multiplicity_factor(spin_label: str) -> float:
    if spin_label == "Triplet":
        return 3.0
    if spin_label == "Quintet":
        return 5.0
    return 1.0


def build_auger_spectrum(
    *,
    molecule_setup: MoleculeSetup,
    orbital_space: OrbitalSpace,
    reference_state: PreparedReferenceState,
    transition_rdm2: TransitionRdm2,
    core_element: str,
    core_atom_index: int | None = None,
    oca_table_path: str | None,
    gaussian_hwhm_hartree: float,
    binding_energy_axis: bool,
    apply_multiplicity_scale: bool,
    broadening_window_ev: tuple[float, float] | None = None,
) -> AugerSpectrumResult:
    """Build Auger stick and broadened spectra from a transition 2-RDM.

    Transition amplitudes are projected from the canonical spatial-MO basis to
    the element-centered minimal basis and contracted with the selected OCA
    table.  All input and returned energy arrays are in Hartree.  Multiplicity
    scaling, when requested, is applied to stick intensities before broadening.
    """

    oca_spec = load_oca_spec_for_element(core_element, oca_table_path)
    element_mbs_projection = build_element_mbs_projection(
        pyscf_molecule=molecule_setup.pyscf_molecule,
        pyscf_mean_field=molecule_setup.pyscf_mean_field,
        core_element=core_element,
        core_atom_index=core_atom_index,
        spatial_mo_indices=transition_rdm2.valence_spatial_orbitals,
        oca_scheme=oca_spec.scheme,
    )
    core_mbs_projection = None
    if oca_spec.scheme.table_layout in {"channel", "p_core"}:
        core_projection_matrix = build_element_mbs_projection(
            pyscf_molecule=molecule_setup.pyscf_molecule,
            pyscf_mean_field=molecule_setup.pyscf_mean_field,
            core_element=core_element,
            core_atom_index=core_atom_index,
            spatial_mo_indices=(transition_rdm2.core_hole_spatial_orbital,),
            oca_scheme=oca_spec.scheme,
        )
        core_mbs_projection = np.asarray(core_projection_matrix[:, 0], dtype=complex)

    stick_energies: list[float] = []
    stick_intensities: list[float] = []
    stick_labels: list[str] = []
    energy_axis_label = (
        "binding_energy_hartree" if binding_energy_axis else "kinetic_energy_hartree"
    )

    for block in transition_rdm2.blocks:
        for initial_state_index, initial_energy_hartree in enumerate(
            block.initial_state_energies_hartree
        ):
            for final_state_index, final_energy_hartree in enumerate(
                block.final_state_energies_hartree
            ):
                spatial_transition_rdm = np.asarray(
                    block.values[initial_state_index, final_state_index],
                    dtype=complex,
                )
                intensity = compute_oca_intensity_from_spatial_transition_rdm(
                    valence_transition_rdm=spatial_transition_rdm,
                    element_mbs_projection=element_mbs_projection,
                    oca_table=oca_spec.table,
                    core_element=core_element,
                    oca_scheme=oca_spec.scheme,
                    core_mbs_projection=core_mbs_projection,
                )
                multiplicity_scale = _multiplicity_factor(
                    block.final_state_spin_labels[final_state_index]
                )
                if apply_multiplicity_scale:
                    intensity *= multiplicity_scale
                kinetic_energy_hartree = float(initial_energy_hartree) - float(final_energy_hartree)
                binding_energy_hartree = float(final_energy_hartree) - float(
                    reference_state.reference_energy_hartree
                )
                if binding_energy_axis:
                    stick_energies.append(binding_energy_hartree)
                else:
                    stick_energies.append(kinetic_energy_hartree)
                stick_intensities.append(float(intensity))
                stick_labels.append(
                    f"{block.final_irrep_label}:{final_state_index}:{block.final_state_spin_labels[final_state_index]}"
                )

    stick_spectrum = SpectrumStickSet(
        energy_hartree=np.asarray(stick_energies, dtype=float),
        intensity=np.asarray(stick_intensities, dtype=float),
        labels=tuple(stick_labels),
        energy_axis_label=energy_axis_label,
    )
    window_hartree = None
    if broadening_window_ev is not None:
        window_hartree = (
            broadening_window_ev[0] / HARTREE_TO_EV,
            broadening_window_ev[1] / HARTREE_TO_EV,
        )
    broadened = gaussian_broaden(
        energy_hartree=stick_spectrum.energy_hartree,
        intensity=stick_spectrum.intensity,
        hwhm_hartree=gaussian_hwhm_hartree,
        window_hartree=window_hartree,
        point_count=4000,
        margin_hartree=0.05,
    )
    return AugerSpectrumResult(
        stick_spectrum=stick_spectrum,
        broadened_spectrum=BroadenedSpectrum(
            energy_hartree=broadened.energy_hartree,
            intensity=broadened.intensity,
            energy_axis_label=energy_axis_label,
        ),
    )


__all__ = ["AugerSpectrumResult", "build_auger_spectrum"]
