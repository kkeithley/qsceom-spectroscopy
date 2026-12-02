"""Auger export and plotting."""

from __future__ import annotations

import csv
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from qsceom_spectroscopy.auger.bundle import AugerTransitionBundle, save_auger_bundle
from qsceom_spectroscopy.auger.spectrum import AugerSpectrumResult
from qsceom_spectroscopy.flow import spectrum_peak, validate_spectrum_data
from qsceom_spectroscopy.types import HARTREE_TO_EV

if TYPE_CHECKING:
    from qsceom_spectroscopy.auger.diagnostics import DipStateDiagnostics, SectorBlockDiagnostics
    from qsceom_spectroscopy.flow import TransitionRdm2


@dataclass(frozen=True)
class AugerExportArtifacts:
    """Filesystem paths written by :func:`export_auger_results`."""

    output_directory: str
    summary_json_path: str
    transitions_csv_path: str
    channels_csv_path: str | None
    spectrum_csv_path: str
    plot_path: str | None
    bundle_path: str | None
    diagnostics_json_path: str | None
    sector_diagnostics_csv_path: str | None = None


def _json_safe(value):
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def _export_quantum_diagnostics(
    *,
    output_path: Path,
    reference_diagnostics: Mapping[str, object],
    dip_diagnostics: Sequence[DipStateDiagnostics],
    sector_diagnostics: Sequence[SectorBlockDiagnostics],
    timings_seconds: Mapping[str, float],
) -> str:
    diagnostics_path = output_path / "auger_diagnostics.json"

    payload = {
        "reference": _json_safe(reference_diagnostics),
        "timings_seconds": _json_safe(timings_seconds),
        "dip_spin_contamination": {
            diagnostic.irrep_label: _json_safe(diagnostic.spin_contamination)
            for diagnostic in dip_diagnostics
        },
    }
    if sector_diagnostics:
        payload["sector_weights"] = {
            "diagnostic_only": True,
            "projection_applied": False,
            "register_space": "full_interleaved_spin_orbital",
            "blocks": [
                _sector_block_summary(diagnostic)
                for diagnostic in sector_diagnostics
            ],
        }

    with diagnostics_path.open("w") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
    return str(diagnostics_path)


def _sector_block_summary(diagnostic: SectorBlockDiagnostics) -> dict[str, object]:
    weights = np.asarray(diagnostic.state_diagnostics.joint_probability, dtype=float)
    if weights.size == 0:
        raise ValueError("sector diagnostic blocks must contain at least one state")
    return {
        "channel": diagnostic.channel_label,
        "irrep": diagnostic.irrep_label,
        "target_particle_number": int(diagnostic.target_particle_number),
        "target_two_ms": int(diagnostic.target_two_ms),
        "target_ms": 0.5 * float(diagnostic.target_two_ms),
        "state_count": int(weights.size),
        "joint_probability": {
            "minimum": float(np.min(weights)),
            "mean": float(np.mean(weights)),
            "maximum": float(np.max(weights)),
        },
        "maximum_joint_leakage": float(np.max(np.clip(1.0 - weights, 0.0, 1.0))),
    }


def _export_sector_diagnostics_csv(
    *,
    path: str | Path,
    sector_diagnostics: Sequence[SectorBlockDiagnostics],
) -> str:
    fieldnames = [
        "channel",
        "irrep",
        "root",
        "state_energy_hartree",
        "target_particle_number",
        "target_ms",
        "norm",
        "particle_number_expectation",
        "particle_number_variance",
        "ms_expectation",
        "ms_variance",
        "particle_number_probability",
        "ms_probability",
        "joint_probability",
        "joint_leakage",
    ]
    output_path = Path(path)
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for block in sector_diagnostics:
            state = block.state_diagnostics
            energies = np.asarray(block.state_energies_hartree, dtype=float)
            arrays = {
                "norm": np.asarray(state.norm, dtype=float),
                "particle_number_expectation": np.asarray(
                    state.particle_number_expectation, dtype=float
                ),
                "particle_number_variance": np.asarray(
                    state.particle_number_variance, dtype=float
                ),
                "ms_expectation": np.asarray(state.ms_expectation, dtype=float),
                "ms_variance": np.asarray(state.ms_variance, dtype=float),
                "particle_number_probability": np.asarray(
                    state.particle_number_probability, dtype=float
                ),
                "ms_probability": np.asarray(state.ms_probability, dtype=float),
                "joint_probability": np.asarray(state.joint_probability, dtype=float),
            }
            expected_count = energies.size
            if any(values.size != expected_count for values in arrays.values()):
                raise ValueError(
                    f"sector diagnostic array lengths disagree for "
                    f"{block.channel_label}:{block.irrep_label}"
                )
            for root in range(expected_count):
                joint_probability = float(arrays["joint_probability"][root])
                writer.writerow(
                    {
                        "channel": block.channel_label,
                        "irrep": block.irrep_label,
                        "root": root,
                        "state_energy_hartree": float(energies[root]),
                        "target_particle_number": int(block.target_particle_number),
                        "target_ms": 0.5 * float(block.target_two_ms),
                        **{
                            name: float(values[root])
                            for name, values in arrays.items()
                        },
                        "joint_leakage": float(np.clip(1.0 - joint_probability, 0.0, 1.0)),
                    }
                )
    return str(output_path)


def _infer_spectroscopic_orbital_labels(
    spatial_irrep_labels: Sequence[str],
) -> tuple[str, ...]:
    counts: Counter[str] = Counter()
    labels: list[str] = []
    for raw_irrep in spatial_irrep_labels:
        irrep = str(raw_irrep).strip().lower()
        counts[irrep] += 1
        labels.append(f"{counts[irrep]}{irrep}")
    return tuple(labels)


def _occupation_based_two_hole_configuration(
    *,
    diagnostic: DipStateDiagnostics,
    state_index: int,
    orbital_labels: Sequence[str],
    spin_label: str,
) -> str:
    """Assign a simple, spin-compatible two-hole label from occupations.

    A one-body occupation analysis cannot determine configuration weights for
    mixed states.  We therefore first require the total occupied-space hole
    count to be within 0.5 of two, retaining 2h-dominated states while excluding
    states with roughly three occupied-space holes.  Among those states, the
    configured hole threshold must identify either one orbital for a singlet
    double hole or two distinct orbitals for a singlet/triplet pair.  This is an
    occupation-based heuristic, so all other states remain unassigned rather
    than receiving a potentially unphysical configuration.
    """

    if abs(_occupied_hole_count(diagnostic, state_index) - 2.0) > 0.5:
        return ""
    hole_orbitals = tuple(int(orbital) for orbital in diagnostic.hole_orbitals[state_index])
    if len(hole_orbitals) == 1 and spin_label == "Singlet":
        expanded_holes = (hole_orbitals[0], hole_orbitals[0])
    elif len(hole_orbitals) == 2 and spin_label in {"Singlet", "Triplet"}:
        expanded_holes = hole_orbitals
    else:
        return ""
    return _format_two_hole_configuration(expanded_holes, orbital_labels, spin_label)


def _format_two_hole_configuration(
    hole_orbitals: tuple[int, ...],
    orbital_labels: Sequence[str],
    spin_label: str,
) -> str:
    """Format two explicitly resolved spatial holes and their spin multiplicity."""

    if len(hole_orbitals) != 2:
        return ""
    hole_counts = Counter(int(orbital) for orbital in hole_orbitals)
    if len(hole_counts) == 1 and spin_label != "Singlet":
        return ""
    if len(hole_counts) == 2 and spin_label not in {"Singlet", "Triplet"}:
        return ""
    orbital_terms = [
        f"{orbital_labels[orbital]}^-{count}" for orbital, count in sorted(hole_counts.items())
    ]
    spin_abbreviation = {
        "Singlet": "S",
        "Doublet": "D",
        "Triplet": "T",
        "Quartet": "Q",
        "Quintet": "Qn",
    }.get(spin_label, spin_label)
    suffix = f" ({spin_abbreviation})" if spin_abbreviation else ""
    return " ".join(orbital_terms) + suffix


def _diagnostic_array_value(
    values: np.ndarray | None,
    state_index: int,
    *,
    name: str,
    expected_count: int,
) -> float | None:
    if values is None:
        return None
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size != expected_count:
        raise ValueError(
            f"{name} must contain one value per diagnostic state; "
            f"got shape {array.shape}, expected ({expected_count},)"
        )
    return float(array[state_index])


def _occupied_hole_count(
    diagnostic: DipStateDiagnostics,
    state_index: int,
) -> float:
    """Return the number of holes relative to doubly occupied orbitals."""

    return float(
        np.sum(
            np.clip(
                2.0 - np.asarray(diagnostic.occupations[state_index], dtype=float),
                0.0,
                2.0,
            )
        )
    )


def _hole_description(
    *,
    diagnostic: DipStateDiagnostics,
    state_index: int,
    orbital_labels: Sequence[str],
) -> str:
    local_index = {
        orbital: index for index, orbital in enumerate(diagnostic.occupied_spatial_orbitals)
    }
    descriptions: list[str] = []
    for orbital in diagnostic.hole_orbitals[state_index]:
        occupation = float(diagnostic.occupations[state_index, local_index[orbital]])
        descriptions.append(f"MO{orbital}({orbital_labels[orbital]},{2.0 - occupation:.2f}h)")
    return ", ".join(descriptions)


def export_auger_channels_csv(
    *,
    path: str | Path,
    spectrum_result: AugerSpectrumResult,
    transition_rdm2: TransitionRdm2,
    reference_energy_hartree: float | None,
    selected_initial_state_root: int = 0,
    dip_diagnostics: Sequence[DipStateDiagnostics] = (),
    spatial_irrep_labels: Sequence[str] = (),
    spectroscopic_orbital_labels: Sequence[str] | None = None,
) -> str:
    """Export a Table-II-style channel table for every Auger transition."""

    occupied_orbitals = sorted(
        {
            int(orbital)
            for diagnostic in dip_diagnostics
            for orbital in diagnostic.occupied_spatial_orbitals
        }
    )
    orbital_labels = (
        tuple(str(label).strip() for label in spectroscopic_orbital_labels)
        if spectroscopic_orbital_labels is not None
        else _infer_spectroscopic_orbital_labels(spatial_irrep_labels)
    )
    if occupied_orbitals and len(orbital_labels) <= max(occupied_orbitals):
        raise ValueError("spectroscopic orbital labels do not cover all occupied orbitals")

    diagnostics_by_state: dict[tuple[str, int], tuple[DipStateDiagnostics, int]] = {}
    for diagnostic in dip_diagnostics:
        for state_index in range(len(diagnostic.state_energies_hartree)):
            key = (diagnostic.irrep_label, state_index)
            if key in diagnostics_by_state:
                raise ValueError(f"duplicate DIP diagnostic for {key!r}")
            diagnostics_by_state[key] = (diagnostic, state_index)

    sticks = spectrum_result.stick_spectrum
    intensities = np.asarray(sticks.intensity, dtype=float)
    if not np.all(np.isfinite(intensities)):
        raise ValueError("Auger transition intensities must be finite")
    if np.any(intensities < 0.0):
        raise ValueError("Auger transition intensities must be non-negative")
    max_intensity = float(np.max(intensities)) if intensities.size else 0.0

    rows: list[dict[str, object]] = []
    stick_index = 0
    for block in transition_rdm2.blocks:
        initial_count = len(block.initial_state_energies_hartree)
        for initial_state_index, initial_energy_hartree in enumerate(
            block.initial_state_energies_hartree
        ):
            reported_initial_state = (
                selected_initial_state_root if initial_count == 1 else initial_state_index
            )
            for final_state_index, final_energy_hartree in enumerate(
                block.final_state_energies_hartree
            ):
                if stick_index >= len(sticks.labels):
                    raise ValueError("transition RDM contains more states than the stick spectrum")
                expected_label = (
                    f"{block.final_irrep_label}:{final_state_index}:"
                    f"{block.final_state_spin_labels[final_state_index]}"
                )
                if sticks.labels[stick_index] != expected_label:
                    raise ValueError(
                        "transition RDM order does not match the stick spectrum: "
                        f"expected {expected_label!r}, found {sticks.labels[stick_index]!r}"
                    )

                intensity = float(intensities[stick_index])
                relative_intensity = intensity / max_intensity if max_intensity > 0.0 else 0.0
                relative_percent = 100.0 * relative_intensity
                diagnostic_entry = diagnostics_by_state.get(
                    (block.final_irrep_label, final_state_index)
                )
                if dip_diagnostics and diagnostic_entry is None:
                    raise ValueError(
                        f"missing DIP diagnostic for {block.final_irrep_label}:{final_state_index}"
                    )

                row: dict[str, object] = {
                    "kinetic_energy_ev": (
                        float(initial_energy_hartree) - float(final_energy_hartree)
                    )
                    * HARTREE_TO_EV,
                    "configuration": "",
                    "configuration_assignment": "",
                    "dominant_two_hole_orbitals": "",
                    "dominant_two_hole_weight": None,
                    "total_two_hole_weight": None,
                    "dominant_two_hole_conditional_weight": None,
                    "total_three_hole_one_particle_weight": None,
                    "total_four_hole_two_particle_weight": None,
                    "total_higher_excitation_weight": None,
                    "relative_intensity_rounded": int(np.floor(relative_percent + 0.5)),
                    "relative_intensity_percent": relative_percent,
                    "relative_intensity": relative_intensity,
                    "intensity": intensity,
                    "spin_label": block.final_state_spin_labels[final_state_index],
                    "final_irrep": block.final_irrep_label,
                    "final_state": final_state_index,
                    "initial_irrep": block.initial_irrep_label,
                    "initial_state": reported_initial_state,
                    "core_ionization_energy_ev": (
                        None
                        if reference_energy_hartree is None
                        else (float(initial_energy_hartree) - reference_energy_hartree)
                        * HARTREE_TO_EV
                    ),
                    "double_ionization_energy_ev": (
                        None
                        if reference_energy_hartree is None
                        else (float(final_energy_hartree) - reference_energy_hartree)
                        * HARTREE_TO_EV
                    ),
                    "multiplicity": block.final_state_spin_multiplicities[final_state_index],
                    "s2_expectation": None,
                    "occupied_hole_count": None,
                    "hole_orbitals": "",
                    "hole_description": "",
                    "initial_energy_hartree": float(initial_energy_hartree),
                    "final_energy_hartree": float(final_energy_hartree),
                }
                if diagnostic_entry is not None:
                    diagnostic, diagnostic_state_index = diagnostic_entry
                    diagnostic_energy = float(
                        diagnostic.state_energies_hartree[diagnostic_state_index]
                    )
                    if not np.isclose(
                        diagnostic_energy,
                        float(final_energy_hartree),
                        atol=1.0e-9,
                        rtol=0.0,
                    ):
                        raise ValueError(
                            "DIP diagnostic energy does not match transition RDM "
                            f"for {block.final_irrep_label}:{final_state_index}"
                        )
                    spin_label = diagnostic.spin_labels[diagnostic_state_index]
                    if spin_label != row["spin_label"]:
                        raise ValueError(
                            "DIP diagnostic spin does not match transition RDM "
                            f"for {block.final_irrep_label}:{final_state_index}"
                        )
                    state_count = len(diagnostic.state_energies_hartree)
                    if diagnostic.dominant_two_hole_orbitals:
                        if len(diagnostic.dominant_two_hole_orbitals) != state_count:
                            raise ValueError(
                                "dominant_two_hole_orbitals must contain one entry "
                                "per diagnostic state"
                            )
                        row["configuration"] = _format_two_hole_configuration(
                            diagnostic.dominant_two_hole_orbitals[diagnostic_state_index],
                            orbital_labels,
                            spin_label,
                        )
                        row["dominant_two_hole_orbitals"] = ",".join(
                            str(orbital)
                            for orbital in diagnostic.dominant_two_hole_orbitals[
                                diagnostic_state_index
                            ]
                        )
                        if row["configuration"]:
                            row["configuration_assignment"] = "ci_dominant_2h"
                    else:
                        row["configuration"] = _occupation_based_two_hole_configuration(
                            diagnostic=diagnostic,
                            state_index=diagnostic_state_index,
                            orbital_labels=orbital_labels,
                            spin_label=spin_label,
                        )
                        if row["configuration"]:
                            row["configuration_assignment"] = "occupation_threshold_2h"
                    for fieldname, values in (
                        ("dominant_two_hole_weight", diagnostic.dominant_two_hole_weights),
                        ("total_two_hole_weight", diagnostic.total_two_hole_weights),
                        (
                            "dominant_two_hole_conditional_weight",
                            diagnostic.dominant_two_hole_conditional_weights,
                        ),
                        (
                            "total_three_hole_one_particle_weight",
                            diagnostic.total_three_hole_one_particle_weights,
                        ),
                        (
                            "total_four_hole_two_particle_weight",
                            diagnostic.total_four_hole_two_particle_weights,
                        ),
                        (
                            "total_higher_excitation_weight",
                            diagnostic.total_higher_excitation_weights,
                        ),
                    ):
                        row[fieldname] = _diagnostic_array_value(
                            values,
                            diagnostic_state_index,
                            name=fieldname,
                            expected_count=state_count,
                        )
                    row["s2_expectation"] = float(
                        diagnostic.s2_expectation_values[diagnostic_state_index]
                    )
                    row["occupied_hole_count"] = _occupied_hole_count(
                        diagnostic,
                        diagnostic_state_index,
                    )
                    row["hole_orbitals"] = ",".join(
                        str(orbital) for orbital in diagnostic.hole_orbitals[diagnostic_state_index]
                    )
                    row["hole_description"] = _hole_description(
                        diagnostic=diagnostic,
                        state_index=diagnostic_state_index,
                        orbital_labels=orbital_labels,
                    )
                    local_index = {
                        orbital: index
                        for index, orbital in enumerate(diagnostic.occupied_spatial_orbitals)
                    }
                    for orbital in occupied_orbitals:
                        row[f"n_mo{orbital}"] = (
                            float(
                                diagnostic.occupations[
                                    diagnostic_state_index,
                                    local_index[orbital],
                                ]
                            )
                            if orbital in local_index
                            else None
                        )
                rows.append(row)
                stick_index += 1

    if stick_index != len(sticks.labels):
        raise ValueError("stick spectrum contains more states than the transition RDM")

    rows.sort(
        key=lambda row: (
            -float(row["kinetic_energy_ev"]),
            str(row["final_irrep"]),
            int(row["final_state"]),
        )
    )
    fieldnames = [
        "kinetic_energy_ev",
        "configuration",
        "configuration_assignment",
        "dominant_two_hole_orbitals",
        "dominant_two_hole_weight",
        "total_two_hole_weight",
        "dominant_two_hole_conditional_weight",
        "total_three_hole_one_particle_weight",
        "total_four_hole_two_particle_weight",
        "total_higher_excitation_weight",
        "relative_intensity_rounded",
        "relative_intensity_percent",
        "relative_intensity",
        "intensity",
        "spin_label",
        "final_irrep",
        "final_state",
        "initial_irrep",
        "initial_state",
        "core_ionization_energy_ev",
        "double_ionization_energy_ev",
        "multiplicity",
        "s2_expectation",
        "occupied_hole_count",
        "hole_orbitals",
        "hole_description",
        "initial_energy_hartree",
        "final_energy_hartree",
        *[f"n_mo{orbital}" for orbital in occupied_orbitals],
    ]
    output_path = Path(path)
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    return str(output_path)


def export_auger_results(
    *,
    output_directory: str,
    spectrum_result: AugerSpectrumResult,
    bundle: AugerTransitionBundle | None,
    bundle_output_path: str | None,
    plot: bool,
    plot_window_ev: tuple[float, float] | None,
    reference_energy_hartree: float | None = None,
    transition_rdm2: TransitionRdm2 | None = None,
    selected_initial_state_root: int = 0,
    spatial_irrep_labels: Sequence[str] = (),
    spectroscopic_orbital_labels: Sequence[str] | None = None,
    reference_diagnostics: Mapping[str, object] | None = None,
    dip_diagnostics: Sequence[DipStateDiagnostics] = (),
    sector_diagnostics: Sequence[SectorBlockDiagnostics] = (),
    timings_seconds: Mapping[str, float] | None = None,
) -> AugerExportArtifacts:
    """Write Auger sticks, broadened spectrum, metadata, and optional bundle.

    CSV energy columns are converted from internal Hartree values to eV.  The
    channel table is emitted only when both transition-RDM data and DIP
    diagnostics are supplied.  Existing files outside ``output_directory`` are
    not modified, except for an explicitly requested ``bundle_output_path``.
    """

    output_path = Path(output_directory)
    output_path.mkdir(parents=True, exist_ok=True)
    validate_spectrum_data(
        spectrum_result.stick_spectrum,
        spectrum_result.broadened_spectrum,
    )

    transitions_csv_path = output_path / "auger_transitions.csv"
    with transitions_csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["label", "energy_ev", "intensity"])
        for label, energy_hartree, intensity in zip(
            spectrum_result.stick_spectrum.labels,
            spectrum_result.stick_spectrum.energy_hartree,
            spectrum_result.stick_spectrum.intensity,
        ):
            writer.writerow([label, float(energy_hartree) * HARTREE_TO_EV, float(intensity)])

    channels_path = output_path / "auger_channels.csv"
    channels_csv_path = None
    if transition_rdm2 is not None and dip_diagnostics:
        channels_csv_path = export_auger_channels_csv(
            path=channels_path,
            spectrum_result=spectrum_result,
            transition_rdm2=transition_rdm2,
            reference_energy_hartree=reference_energy_hartree,
            selected_initial_state_root=selected_initial_state_root,
            dip_diagnostics=dip_diagnostics,
            spatial_irrep_labels=spatial_irrep_labels,
            spectroscopic_orbital_labels=spectroscopic_orbital_labels,
        )
    elif channels_path.is_file():
        channels_path.unlink()

    spectrum_csv_path = output_path / "auger_spectrum.csv"
    with spectrum_csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["energy_ev", "intensity"])
        for energy_hartree, intensity in zip(
            spectrum_result.broadened_spectrum.energy_hartree,
            spectrum_result.broadened_spectrum.intensity,
        ):
            writer.writerow([float(energy_hartree) * HARTREE_TO_EV, float(intensity)])

    summary_json_path = output_path / "auger_summary.json"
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

    bundle_path = None
    if bundle is not None:
        bundle_path = (
            str(Path(bundle_output_path))
            if bundle_output_path is not None
            else str(output_path / "auger_bundle.npz")
        )
        Path(bundle_path).parent.mkdir(parents=True, exist_ok=True)
        save_auger_bundle(bundle, bundle_path)
    else:
        stale_bundle = output_path / "auger_bundle.npz"
        if stale_bundle.is_file():
            stale_bundle.unlink()

    sector_diagnostics_path = output_path / "auger_sector_diagnostics.csv"
    sector_diagnostics_csv_path = None
    if sector_diagnostics:
        sector_diagnostics_csv_path = _export_sector_diagnostics_csv(
            path=sector_diagnostics_path,
            sector_diagnostics=sector_diagnostics,
        )
    elif sector_diagnostics_path.is_file():
        sector_diagnostics_path.unlink()

    plot_path = None
    if plot:
        import matplotlib.pyplot as plt

        figure, axis = plt.subplots(figsize=(10, 6))
        axis.plot(
            spectrum_result.broadened_spectrum.energy_hartree * HARTREE_TO_EV,
            spectrum_result.broadened_spectrum.intensity,
            color="C0",
            linewidth=1.5,
        )
        axis.vlines(
            spectrum_result.stick_spectrum.energy_hartree * HARTREE_TO_EV,
            0.0,
            spectrum_result.stick_spectrum.intensity,
            color="C1",
            linewidth=0.8,
            alpha=0.7,
        )
        axis.set_xlabel("Energy (eV)")
        axis.set_ylabel("Intensity")
        axis.set_title("Auger spectrum")
        if plot_window_ev is not None:
            axis.set_xlim(plot_window_ev)
        figure.tight_layout()
        plot_path = str(output_path / "auger_spectrum.png")
        figure.savefig(plot_path, dpi=200)
        plt.close(figure)
    else:
        stale_plot = output_path / "auger_spectrum.png"
        if stale_plot.is_file():
            stale_plot.unlink()

    diagnostics_json_path = None
    if reference_diagnostics or dip_diagnostics or sector_diagnostics or timings_seconds:
        diagnostics_json_path = _export_quantum_diagnostics(
            output_path=output_path,
            reference_diagnostics=reference_diagnostics or {},
            dip_diagnostics=dip_diagnostics,
            sector_diagnostics=sector_diagnostics,
            timings_seconds=timings_seconds or {},
        )
    else:
        stale_diagnostics = output_path / "auger_diagnostics.json"
        if stale_diagnostics.is_file():
            stale_diagnostics.unlink()

    return AugerExportArtifacts(
        output_directory=str(output_path),
        summary_json_path=str(summary_json_path),
        transitions_csv_path=str(transitions_csv_path),
        channels_csv_path=channels_csv_path,
        spectrum_csv_path=str(spectrum_csv_path),
        plot_path=plot_path,
        bundle_path=bundle_path,
        diagnostics_json_path=diagnostics_json_path,
        sector_diagnostics_csv_path=sector_diagnostics_csv_path,
    )


__all__ = [
    "AugerExportArtifacts",
    "export_auger_channels_csv",
    "export_auger_results",
]
