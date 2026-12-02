"""XAS export and plotting."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

from qsceom_spectroscopy.flow import spectrum_peak, validate_spectrum_data
from qsceom_spectroscopy.types import HARTREE_TO_EV
from qsceom_spectroscopy.xas.bundle import XasTransitionBundle, save_xas_bundle
from qsceom_spectroscopy.xas.spectrum import XasSpectrumResult


@dataclass(frozen=True)
class XasExportArtifacts:
    """Filesystem paths written by :func:`export_xas_results`."""

    output_directory: str
    summary_json_path: str
    transitions_csv_path: str
    spectrum_csv_path: str
    plot_path: str | None
    bundle_path: str | None


def export_xas_results(
    *,
    output_directory: str,
    spectrum_result: XasSpectrumResult,
    bundle: XasTransitionBundle | None,
    bundle_output_path: str | None,
    plot: bool,
    plot_window_ev: tuple[float, float] | None,
) -> XasExportArtifacts:
    """Write XAS sticks, broadened spectrum, metadata, plot, and optional bundle."""

    output_path = Path(output_directory)
    output_path.mkdir(parents=True, exist_ok=True)
    validate_spectrum_data(
        spectrum_result.stick_spectrum,
        spectrum_result.broadened_spectrum,
    )

    transitions_csv_path = output_path / "xas_transitions.csv"
    with transitions_csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["label", "excitation_energy_ev", "oscillator_strength"])
        for label, energy_hartree, intensity in zip(
            spectrum_result.stick_spectrum.labels,
            spectrum_result.stick_spectrum.energy_hartree,
            spectrum_result.stick_spectrum.intensity,
        ):
            writer.writerow([label, float(energy_hartree) * HARTREE_TO_EV, float(intensity)])

    spectrum_csv_path = output_path / "xas_spectrum.csv"
    with spectrum_csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["excitation_energy_ev", "intensity"])
        for energy_hartree, intensity in zip(
            spectrum_result.broadened_spectrum.energy_hartree,
            spectrum_result.broadened_spectrum.intensity,
        ):
            writer.writerow([float(energy_hartree) * HARTREE_TO_EV, float(intensity)])

    summary_json_path = output_path / "xas_summary.json"
    peak_energy_hartree, max_intensity = spectrum_peak(
        spectrum_result.broadened_spectrum
    )
    with summary_json_path.open("w") as handle:
        json.dump(
            {
                "transition_count": len(spectrum_result.stick_spectrum.labels),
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

    bundle_path = None
    if bundle is not None:
        bundle_path = (
            str(Path(bundle_output_path))
            if bundle_output_path is not None
            else str(output_path / "xas_bundle.npz")
        )
        Path(bundle_path).parent.mkdir(parents=True, exist_ok=True)
        save_xas_bundle(bundle, bundle_path)
    else:
        stale_bundle = output_path / "xas_bundle.npz"
        if stale_bundle.is_file():
            stale_bundle.unlink()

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
        axis.set_xlabel("Excitation energy (eV)")
        axis.set_ylabel("Oscillator strength")
        axis.set_title("X-ray absorption spectrum")
        if plot_window_ev is not None:
            axis.set_xlim(plot_window_ev)
        figure.tight_layout()
        plot_path = str(output_path / "xas_spectrum.png")
        figure.savefig(plot_path, dpi=200)
        plt.close(figure)
    else:
        stale_plot = output_path / "xas_spectrum.png"
        if stale_plot.is_file():
            stale_plot.unlink()

    return XasExportArtifacts(
        output_directory=str(output_path),
        summary_json_path=str(summary_json_path),
        transitions_csv_path=str(transitions_csv_path),
        spectrum_csv_path=str(spectrum_csv_path),
        plot_path=plot_path,
        bundle_path=bundle_path,
    )


__all__ = ["XasExportArtifacts", "export_xas_results"]
