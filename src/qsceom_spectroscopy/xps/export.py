"""XPS export and plotting."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

from qsceom_spectroscopy.flow import spectrum_peak, validate_spectrum_data
from qsceom_spectroscopy.types import HARTREE_TO_EV
from qsceom_spectroscopy.xps.spectrum import XpsSpectrumResult


@dataclass(frozen=True)
class XpsExportArtifacts:
    """Filesystem paths written by :func:`export_xps_results`."""

    output_directory: str
    summary_json_path: str
    transitions_csv_path: str
    spectrum_csv_path: str
    plot_path: str | None


def export_xps_results(
    *,
    output_directory: str,
    spectrum_result: XpsSpectrumResult,
    plot: bool,
    plot_window_ev: tuple[float, float] | None,
) -> XpsExportArtifacts:
    """Write XPS sticks, broadened spectrum, metadata, and optional plot."""

    output_path = Path(output_directory)
    output_path.mkdir(parents=True, exist_ok=True)
    validate_spectrum_data(
        spectrum_result.stick_spectrum,
        spectrum_result.broadened_spectrum,
    )

    transitions_csv_path = output_path / "xps_transitions.csv"
    with transitions_csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["label", "binding_energy_ev", "intensity"])
        for label, energy_hartree, intensity in zip(
            spectrum_result.stick_spectrum.labels,
            spectrum_result.stick_spectrum.energy_hartree,
            spectrum_result.stick_spectrum.intensity,
        ):
            writer.writerow([label, float(energy_hartree) * HARTREE_TO_EV, float(intensity)])

    spectrum_csv_path = output_path / "xps_spectrum.csv"
    with spectrum_csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["binding_energy_ev", "intensity"])
        for energy_hartree, intensity in zip(
            spectrum_result.broadened_spectrum.energy_hartree,
            spectrum_result.broadened_spectrum.intensity,
        ):
            writer.writerow([float(energy_hartree) * HARTREE_TO_EV, float(intensity)])

    summary_json_path = output_path / "xps_summary.json"
    peak_energy_hartree, max_intensity = spectrum_peak(
        spectrum_result.broadened_spectrum
    )
    with summary_json_path.open("w") as handle:
        json.dump(
            {
                "transition_count": len(spectrum_result.stick_spectrum.labels),
                "energy_axis_label": spectrum_result.stick_spectrum.energy_axis_label,
                "peak_energy_ev": (
                    None
                    if peak_energy_hartree is None
                    else peak_energy_hartree * HARTREE_TO_EV
                ),
                "max_intensity": max_intensity,
            },
            handle,
            indent=2,
            allow_nan=False,
        )

    plot_path = None
    if plot:
        import matplotlib.pyplot as plt

        figure, axis = plt.subplots(figsize=(10, 6))
        energy_ev = spectrum_result.broadened_spectrum.energy_hartree * HARTREE_TO_EV
        axis.plot(
            energy_ev, spectrum_result.broadened_spectrum.intensity, color="C0", linewidth=1.5
        )
        axis.vlines(
            spectrum_result.stick_spectrum.energy_hartree * HARTREE_TO_EV,
            0.0,
            spectrum_result.stick_spectrum.intensity,
            color="C1",
            linewidth=0.8,
            alpha=0.7,
        )
        axis.set_xlabel("Binding energy (eV)")
        axis.set_ylabel("Intensity")
        axis.set_title("XPS spectrum")
        if plot_window_ev is not None:
            axis.set_xlim(plot_window_ev)
        figure.tight_layout()
        plot_path = str(output_path / "xps_spectrum.png")
        figure.savefig(plot_path, dpi=200)
        plt.close(figure)
    else:
        stale_plot = output_path / "xps_spectrum.png"
        if stale_plot.is_file():
            stale_plot.unlink()

    return XpsExportArtifacts(
        output_directory=str(output_path),
        summary_json_path=str(summary_json_path),
        transitions_csv_path=str(transitions_csv_path),
        spectrum_csv_path=str(spectrum_csv_path),
        plot_path=plot_path,
    )


__all__ = ["XpsExportArtifacts", "export_xps_results"]
