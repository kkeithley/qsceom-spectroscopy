"""RAES workflow assembly."""

from __future__ import annotations

from dataclasses import dataclass

from qsceom_spectroscopy.flow import (
    EomStateSet,
    MoleculeSetup,
    OrbitalSpace,
    PreparedReferenceState,
    TransitionRdm2,
)
from qsceom_spectroscopy.raes.bundle import RaesTransitionBundle
from qsceom_spectroscopy.raes.export import RaesExportArtifacts, export_raes_results
from qsceom_spectroscopy.raes.spectrum import RaesSpectrumResult, build_raes_spectrum
from qsceom_spectroscopy.run_config import RaesTaskConfig, RunConfig


@dataclass(frozen=True)
class RaesWorkflowResult:
    """Complete in-memory RAES workflow result and exported artifact paths."""

    molecule_setup: MoleculeSetup
    orbital_space: OrbitalSpace
    reference_state: PreparedReferenceState
    eom_states: EomStateSet
    transition_rdm2: TransitionRdm2
    spectrum: RaesSpectrumResult
    export_artifacts: RaesExportArtifacts


def assemble_raes_result(
    *,
    config: RunConfig,
    molecule_setup: MoleculeSetup,
    orbital_space: OrbitalSpace,
    reference_state: PreparedReferenceState,
    eom_states: EomStateSet,
    transition_rdm2: TransitionRdm2,
) -> RaesWorkflowResult:
    """Build the RAES spectrum, optional replay bundle, and exported artifacts."""

    task = config.task
    if not isinstance(task, RaesTaskConfig):
        raise TypeError("raes assembly requires RaesTaskConfig")

    core_atom_index = config.orbital_space.core_atom_index
    core_element = config.orbital_space.core_element
    if core_element is None:
        if core_atom_index is None:
            raise ValueError("raes requires core_element or core_atom_index")
        core_element = molecule_setup.geometry[core_atom_index][0]

    spectrum = build_raes_spectrum(
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
        reference_state=reference_state,
        transition_rdm2=transition_rdm2,
        core_element=core_element,
        core_atom_index=core_atom_index,
        oca_table_path=task.spectrum.oca_table_path,
        gaussian_hwhm_hartree=task.spectrum.gaussian_hwhm_hartree,
        binding_energy_axis=task.spectrum.binding_energy_axis,
    )
    bundle = RaesTransitionBundle(
        reference_energy_hartree=reference_state.reference_energy_hartree,
        transition_rdm2=transition_rdm2,
    )
    export_artifacts = export_raes_results(
        output_directory=config.export.output_directory,
        spectrum_result=spectrum,
        bundle=bundle if config.export.bundle_output_path is not None else None,
        bundle_output_path=config.export.bundle_output_path,
        plot=config.export.plot,
        plot_window_ev=config.export.plot_window_ev,
    )
    return RaesWorkflowResult(
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
        reference_state=reference_state,
        eom_states=eom_states,
        transition_rdm2=transition_rdm2,
        spectrum=spectrum,
        export_artifacts=export_artifacts,
    )


__all__ = ["RaesWorkflowResult", "assemble_raes_result"]
