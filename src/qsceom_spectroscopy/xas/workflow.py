"""XAS workflow assembly."""

from __future__ import annotations

from dataclasses import dataclass

from qsceom_spectroscopy.flow import (
    EomStateSet,
    MoleculeSetup,
    OrbitalSpace,
    PreparedReferenceState,
    TransitionRdm1,
)
from qsceom_spectroscopy.run_config import RunConfig, XasTaskConfig
from qsceom_spectroscopy.xas.bundle import XasTransitionBundle
from qsceom_spectroscopy.xas.export import XasExportArtifacts, export_xas_results
from qsceom_spectroscopy.xas.spectrum import XasSpectrumResult, build_xas_spectrum


@dataclass(frozen=True)
class XasWorkflowResult:
    """Complete in-memory XAS workflow result and exported artifact paths."""

    molecule_setup: MoleculeSetup
    orbital_space: OrbitalSpace
    reference_state: PreparedReferenceState
    eom_states: EomStateSet
    transition_rdm1: TransitionRdm1
    spectrum: XasSpectrumResult
    export_artifacts: XasExportArtifacts


def assemble_xas_result(
    *,
    config: RunConfig,
    molecule_setup: MoleculeSetup,
    orbital_space: OrbitalSpace,
    reference_state: PreparedReferenceState,
    eom_states: EomStateSet,
    transition_rdm1: TransitionRdm1,
) -> XasWorkflowResult:
    """Build the XAS spectrum, optional replay bundle, and exported artifacts."""

    task = config.task
    if not isinstance(task, XasTaskConfig):
        raise TypeError("xas assembly requires XasTaskConfig")

    spectrum = build_xas_spectrum(
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
        reference_state=reference_state,
        transition_rdm1=transition_rdm1,
        gaussian_hwhm_hartree=task.spectrum.gaussian_hwhm_hartree,
        window_hartree=task.spectrum.window_hartree,
        point_count=task.spectrum.point_count,
    )
    bundle = XasTransitionBundle(
        reference_energy_hartree=reference_state.reference_energy_hartree,
        transition_rdm1=transition_rdm1,
    )
    export_artifacts = export_xas_results(
        output_directory=config.export.output_directory,
        spectrum_result=spectrum,
        bundle=bundle if config.export.bundle_output_path is not None else None,
        bundle_output_path=config.export.bundle_output_path,
        plot=config.export.plot,
        plot_window_ev=config.export.plot_window_ev,
    )
    return XasWorkflowResult(
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
        reference_state=reference_state,
        eom_states=eom_states,
        transition_rdm1=transition_rdm1,
        spectrum=spectrum,
        export_artifacts=export_artifacts,
    )


__all__ = ["XasWorkflowResult", "assemble_xas_result"]
