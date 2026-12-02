"""Shared spectrum data containers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SpectrumStickSet:
    """Stick spectrum in Hartree."""

    energy_hartree: np.ndarray
    intensity: np.ndarray
    labels: tuple[str, ...]
    energy_axis_label: str


@dataclass(frozen=True)
class BroadenedSpectrum:
    """Broadened spectrum on a Hartree energy grid."""

    energy_hartree: np.ndarray
    intensity: np.ndarray
    energy_axis_label: str


def validate_spectrum_data(
    stick_spectrum: SpectrumStickSet,
    broadened_spectrum: BroadenedSpectrum,
) -> None:
    """Validate dimensions, finiteness, signs, and axis consistency."""

    stick_energy = np.asarray(stick_spectrum.energy_hartree, dtype=float)
    stick_intensity = np.asarray(stick_spectrum.intensity, dtype=float)
    broadened_energy = np.asarray(broadened_spectrum.energy_hartree, dtype=float)
    broadened_intensity = np.asarray(broadened_spectrum.intensity, dtype=float)
    for name, values in (
        ("stick energy", stick_energy),
        ("stick intensity", stick_intensity),
        ("broadened energy", broadened_energy),
        ("broadened intensity", broadened_intensity),
    ):
        if values.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional")
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{name} must contain only finite values")
    if len(stick_spectrum.labels) != stick_energy.size or stick_intensity.size != stick_energy.size:
        raise ValueError("stick labels, energies, and intensities must have equal lengths")
    if broadened_energy.size != broadened_intensity.size:
        raise ValueError("broadened energies and intensities must have equal lengths")
    if np.any(stick_intensity < 0.0) or np.any(broadened_intensity < 0.0):
        raise ValueError("spectrum intensities must be non-negative")
    if stick_spectrum.energy_axis_label != broadened_spectrum.energy_axis_label:
        raise ValueError("stick and broadened spectra must use the same energy axis")


def spectrum_peak(broadened_spectrum: BroadenedSpectrum) -> tuple[float | None, float]:
    """Return the positive-intensity peak in Hartree, or ``(None, 0)``."""

    intensity = np.asarray(broadened_spectrum.intensity, dtype=float)
    if intensity.size == 0:
        return None, 0.0
    maximum = float(np.max(intensity))
    if maximum <= 0.0:
        return None, maximum
    index = int(np.argmax(intensity))
    return float(broadened_spectrum.energy_hartree[index]), maximum


def gaussian_broaden(
    *,
    energy_hartree: np.ndarray,
    intensity: np.ndarray,
    hwhm_hartree: float,
    window_hartree: tuple[float, float] | None,
    point_count: int,
    margin_hartree: float,
) -> BroadenedSpectrum:
    """Broaden discrete lines with unit-height Gaussian profiles.

    Energies, HWHM, optional window, and margin use Hartree.  Intensities are
    summed without area normalization on a uniformly spaced output grid.
    """

    if energy_hartree.ndim != 1 or intensity.ndim != 1:
        raise ValueError("energy_hartree and intensity must be one-dimensional")
    if energy_hartree.shape[0] != intensity.shape[0]:
        raise ValueError("energy_hartree and intensity must have the same length")
    if point_count < 10:
        raise ValueError("point_count must be at least 10")
    if hwhm_hartree <= 0.0:
        raise ValueError("hwhm_hartree must be positive")

    if window_hartree is None:
        if energy_hartree.size == 0:
            window = (0.0, 1.0)
        else:
            window = (
                float(np.min(energy_hartree)) - float(margin_hartree),
                float(np.max(energy_hartree)) + float(margin_hartree),
            )
    else:
        window = (float(window_hartree[0]), float(window_hartree[1]))
    if window[0] >= window[1]:
        raise ValueError("window_hartree must satisfy min < max")

    sigma_hartree = float(hwhm_hartree) / np.sqrt(2.0 * np.log(2.0))
    grid = np.linspace(window[0], window[1], int(point_count))
    broadened = np.zeros_like(grid)
    for stick_energy_hartree, stick_intensity in zip(energy_hartree, intensity):
        broadened += float(stick_intensity) * np.exp(
            -((grid - float(stick_energy_hartree)) ** 2) / (2.0 * sigma_hartree**2)
        )
    return BroadenedSpectrum(
        energy_hartree=grid,
        intensity=broadened,
        energy_axis_label="energy_hartree",
    )


__all__ = [
    "BroadenedSpectrum",
    "SpectrumStickSet",
    "gaussian_broaden",
    "spectrum_peak",
    "validate_spectrum_data",
]
