"""Auger workflow assembly."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING

from qsceom_spectroscopy.auger.bundle import AugerTransitionBundle
from qsceom_spectroscopy.auger.export import AugerExportArtifacts, export_auger_results
from qsceom_spectroscopy.auger.spectrum import AugerSpectrumResult, build_auger_spectrum
from qsceom_spectroscopy.flow import (
    EomStateSet,
    MoleculeSetup,
    OrbitalSpace,
    PreparedReferenceState,
    TransitionRdm2,
)
from qsceom_spectroscopy.run_config import AugerTaskConfig, RunConfig

if TYPE_CHECKING:
    from qsceom_spectroscopy.auger.diagnostics import DipStateDiagnostics, SectorBlockDiagnostics


@dataclass(frozen=True)
class AugerWorkflowResult:
    """Complete in-memory Auger result, diagnostics, and exported artifact paths."""

    molecule_setup: MoleculeSetup
    orbital_space: OrbitalSpace
    reference_state: PreparedReferenceState
    eom_states: EomStateSet
    transition_rdm2: TransitionRdm2
    spectrum: AugerSpectrumResult
    export_artifacts: AugerExportArtifacts
    reference_diagnostics: Mapping[str, object] = field(default_factory=dict)
    dip_diagnostics: tuple[DipStateDiagnostics, ...] = ()
    sector_diagnostics: tuple[SectorBlockDiagnostics, ...] = ()
    timings_seconds: Mapping[str, float] = field(default_factory=dict)


def assemble_auger_result(
    *,
    config: RunConfig,
    molecule_setup: MoleculeSetup,
    orbital_space: OrbitalSpace,
    reference_state: PreparedReferenceState,
    eom_states: EomStateSet,
    transition_rdm2: TransitionRdm2,
    reference_diagnostics: Mapping[str, object] | None = None,
    dip_diagnostics: tuple[DipStateDiagnostics, ...] = (),
    sector_diagnostics: tuple[SectorBlockDiagnostics, ...] = (),
    timings_seconds: Mapping[str, float] | None = None,
) -> AugerWorkflowResult:
    """Build the Auger spectrum, optional replay bundle, and exported artifacts."""

    task = config.task
    if not isinstance(task, AugerTaskConfig):
        raise TypeError("auger assembly requires AugerTaskConfig")

    core_atom_index = config.orbital_space.core_atom_index
    core_element = config.orbital_space.core_element
    if core_element is None:
        if core_atom_index is None:
            raise ValueError("auger requires core_element or core_atom_index")
        core_element = molecule_setup.geometry[core_atom_index][0]

    spectrum = build_auger_spectrum(
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
        reference_state=reference_state,
        transition_rdm2=transition_rdm2,
        core_element=core_element,
        core_atom_index=core_atom_index,
        oca_table_path=task.spectrum.oca_table_path,
        gaussian_hwhm_hartree=task.spectrum.gaussian_hwhm_hartree,
        binding_energy_axis=task.spectrum.binding_energy_axis,
        apply_multiplicity_scale=task.spectrum.apply_multiplicity_scale,
        broadening_window_ev=None,
    )
    bundle = AugerTransitionBundle(
        reference_energy_hartree=reference_state.reference_energy_hartree,
        transition_rdm2=transition_rdm2,
    )
    export_artifacts = export_auger_results(
        output_directory=config.export.output_directory,
        spectrum_result=spectrum,
        bundle=bundle if config.export.bundle_output_path is not None else None,
        bundle_output_path=config.export.bundle_output_path,
        plot=config.export.plot,
        plot_window_ev=config.export.plot_window_ev,
        reference_energy_hartree=reference_state.reference_energy_hartree,
        transition_rdm2=transition_rdm2,
        selected_initial_state_root=task.eom.selected_initial_state.root,
        spatial_irrep_labels=molecule_setup.spatial_irrep_labels_full,
        spectroscopic_orbital_labels=(config.orbital_space.spectroscopic_orbital_labels),
        reference_diagnostics=reference_diagnostics,
        dip_diagnostics=dip_diagnostics,
        sector_diagnostics=sector_diagnostics,
        timings_seconds=timings_seconds,
    )
    return AugerWorkflowResult(
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
        reference_state=reference_state,
        eom_states=eom_states,
        transition_rdm2=transition_rdm2,
        spectrum=spectrum,
        export_artifacts=export_artifacts,
        reference_diagnostics=MappingProxyType(dict(reference_diagnostics or {})),
        dip_diagnostics=tuple(dip_diagnostics),
        sector_diagnostics=tuple(sector_diagnostics),
        timings_seconds=MappingProxyType(dict(timings_seconds or {})),
    )


__all__ = ["AugerWorkflowResult", "assemble_auger_result"]
