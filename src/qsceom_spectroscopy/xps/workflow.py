"""XPS workflow assembly."""

from __future__ import annotations

from dataclasses import dataclass

from qsceom_spectroscopy.flow import (
    EomStateSet,
    MoleculeSetup,
    OrbitalSpace,
    PreparedReferenceState,
)
from qsceom_spectroscopy.run_config import RunConfig, XpsTaskConfig
from qsceom_spectroscopy.xps.export import XpsExportArtifacts, export_xps_results
from qsceom_spectroscopy.xps.spectrum import XpsSpectrumResult, build_xps_spectrum


@dataclass(frozen=True)
class XpsWorkflowResult:
    """Complete in-memory XPS workflow result and exported artifact paths."""

    molecule_setup: MoleculeSetup
    orbital_space: OrbitalSpace
    reference_state: PreparedReferenceState
    eom_states: EomStateSet
    spectrum: XpsSpectrumResult
    export_artifacts: XpsExportArtifacts


def assemble_xps_result(
    *,
    config: RunConfig,
    molecule_setup: MoleculeSetup,
    orbital_space: OrbitalSpace,
    reference_state: PreparedReferenceState,
    eom_states: EomStateSet,
) -> XpsWorkflowResult:
    """Build the XPS spectrum and export all configured artifacts."""

    task = config.task
    if not isinstance(task, XpsTaskConfig):
        raise TypeError("xps assembly requires XpsTaskConfig")

    spectrum = build_xps_spectrum(
        reference_state=reference_state,
        eom_states=eom_states,
        gaussian_hwhm_hartree=task.spectrum.gaussian_hwhm_hartree,
    )
    export_artifacts = export_xps_results(
        output_directory=config.export.output_directory,
        spectrum_result=spectrum,
        plot=config.export.plot,
        plot_window_ev=config.export.plot_window_ev,
    )
    return XpsWorkflowResult(
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
        reference_state=reference_state,
        eom_states=eom_states,
        spectrum=spectrum,
        export_artifacts=export_artifacts,
    )


__all__ = ["XpsWorkflowResult", "assemble_xps_result"]
