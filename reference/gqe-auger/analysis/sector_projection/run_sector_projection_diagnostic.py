#!/usr/bin/env python3
"""Audit and diagnostically project the accepted H2O GQE q-sc-EOM states.

This script deliberately keeps the raw q-sc-EOM eigenvectors fixed. It masks
each eigenstate into the intended ``(N, M_S)`` sector, renormalizes it, and
recomputes diagonal energies and Auger transition amplitudes. The projected
states are not re-diagonalized and need not remain mutually orthogonal, so the
result is a sensitivity diagnostic rather than a formally projected q-sc-EOM
calculation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from qsceom_spectroscopy.auger.qsceom import (
    _build_auger_operators,
    _compute_transition_rdm2,
    _gamma_vector_to_spatial_matrix,
    _selected_initial_irrep,
    _solve_dip_blocks,
    _solve_ip_blocks,
    _transition_operator_irrep,
)
from qsceom_spectroscopy.auger.spectrum import build_auger_spectrum
from qsceom_spectroscopy.flow import (
    TransitionRdm2,
    TransitionRdm2Block,
    build_molecule_setup,
    build_orbital_space,
    gaussian_broaden,
    validate_transition_rdm2,
)
from qsceom_spectroscopy.qsceom.analysis.sector_projection import (
    SectorStateDiagnostics,
    diagnose_state_sectors,
    project_state_columns,
    sector_mask,
)
from qsceom_spectroscopy.qsceom.statevector_matrix import _sparse_operator_matrix
from qsceom_spectroscopy.run_config import AugerTaskConfig, load_run_config
from qsceom_spectroscopy.runner import _prepare_quantum_reference
from qsceom_spectroscopy.types import HARTREE_TO_EV


@dataclass(frozen=True)
class ProjectedBlock:
    raw_block: Any
    raw_states: np.ndarray
    projected_states: np.ndarray
    diagnostics: SectorStateDiagnostics
    projected_energies_hartree: np.ndarray
    overlap_matrix: np.ndarray


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _statevector_matrix(unitary, excitations) -> np.ndarray:
    return np.column_stack([unitary.excitation_statevector(excitation) for excitation in excitations])


def _diagonal_expectations(operator, states: np.ndarray, qubit_count: int) -> np.ndarray:
    matrix = _sparse_operator_matrix(operator, qubit_count)
    values = np.sum(states.conjugate() * (matrix @ states), axis=0)
    if np.max(np.abs(values.imag), initial=0.0) > 1.0e-9:
        raise RuntimeError("projected-state expectation values are unexpectedly complex")
    return np.asarray(values.real, dtype=float)


def _project_block(
    block,
    *,
    unitary,
    hamiltonian,
    qubit_count: int,
    target_particle_number: int,
    target_two_ms: int,
) -> ProjectedBlock:
    basis_states = _statevector_matrix(unitary, block.excitations)
    raw_states = np.asarray(basis_states @ block.eigenvectors, dtype=complex)
    diagnostics = diagnose_state_sectors(
        raw_states,
        qubit_count=qubit_count,
        target_particle_number=target_particle_number,
        target_two_ms=target_two_ms,
    )
    mask = sector_mask(
        qubit_count,
        target_particle_number=target_particle_number,
        target_two_ms=target_two_ms,
    )
    projected_states, weights = project_state_columns(raw_states, mask)
    np.testing.assert_allclose(weights, diagnostics.joint_probability, atol=2.0e-12, rtol=0.0)
    projected_energies = _diagonal_expectations(hamiltonian, projected_states, qubit_count)
    overlap = projected_states.conjugate().T @ projected_states
    return ProjectedBlock(
        raw_block=block,
        raw_states=raw_states,
        projected_states=projected_states,
        diagnostics=diagnostics,
        projected_energies_hartree=projected_energies,
        overlap_matrix=np.asarray(overlap, dtype=complex),
    )


def _projected_transition_rdm2(
    *,
    molecule_setup,
    orbital_space,
    reference,
    options,
    ip_blocks: tuple[ProjectedBlock, ...],
    dip_blocks: tuple[ProjectedBlock, ...],
) -> TransitionRdm2:
    selected_irrep = _selected_initial_irrep(molecule_setup, options)
    selected_root = int(options.selected_initial_state.root)
    ip_block = next(block for block in ip_blocks if block.raw_block.irrep_label == selected_irrep)
    selected_ip_state = ip_block.projected_states[:, selected_root : selected_root + 1]

    frozen_spin_orbitals = {
        2 * spatial_orbital + spin
        for spatial_orbital in orbital_space.frozen_core_spatial_orbitals
        for spin in (0, 1)
    }
    valence_spin_orbitals = [
        spin_orbital
        for spin_orbital in range(2 * molecule_setup.full_spatial_orbital_count)
        if spin_orbital not in frozen_spin_orbitals
    ]
    operator_irrep_by_final = {
        block.raw_block.irrep_label: _transition_operator_irrep(
            molecule_setup=molecule_setup,
            initial_irrep=selected_irrep,
            final_irrep=block.raw_block.irrep_label,
        )
        for block in dip_blocks
    }
    target_irreps = sorted(set(operator_irrep_by_final.values()))
    operators_by_irrep, index_maps_by_irrep = _build_auger_operators(
        core_spin_orbital=2 * orbital_space.core_hole_spatial_orbital,
        valence_spin_orbitals=valence_spin_orbitals,
        molecule_setup=molecule_setup,
        target_irreps=target_irreps,
    )

    qubit_count = int(reference.unitary.qubit_count)
    valence_spatial_orbitals = orbital_space.eom_valence_spatial_orbitals
    blocks: list[TransitionRdm2Block] = []
    for dip_block in dip_blocks:
        raw_block = dip_block.raw_block
        operator_irrep = operator_irrep_by_final[raw_block.irrep_label]
        operators = operators_by_irrep.get(operator_irrep, [])
        if not operators:
            continue

        gamma_components: list[np.ndarray] = []
        final_adjoint = dip_block.projected_states.conjugate().T
        for operator_re, operator_im in operators:
            matrix_re = _sparse_operator_matrix(operator_re, qubit_count)
            matrix_im = _sparse_operator_matrix(operator_im, qubit_count)
            values_re = final_adjoint @ (matrix_re @ selected_ip_state)
            values_im = final_adjoint @ (matrix_im @ selected_ip_state)
            gamma_components.append(0.5 * (values_re + 1j * values_im))
        gamma = np.asarray(gamma_components, dtype=complex)

        final_state_count = len(raw_block.energies_hartree)
        values = np.zeros(
            (
                1,
                final_state_count,
                len(valence_spatial_orbitals),
                len(valence_spatial_orbitals),
            ),
            dtype=complex,
        )
        index_map = index_maps_by_irrep[operator_irrep]
        for final_state_index in range(final_state_count):
            values[0, final_state_index] = _gamma_vector_to_spatial_matrix(
                gamma_vector=np.asarray(gamma[:, final_state_index, 0], dtype=complex),
                index_map=index_map,
                valence_spatial_orbitals=valence_spatial_orbitals,
            )

        blocks.append(
            TransitionRdm2Block(
                initial_irrep_label=selected_irrep,
                final_irrep_label=raw_block.irrep_label,
                initial_state_energies_hartree=np.asarray(
                    [ip_block.projected_energies_hartree[selected_root]], dtype=float
                ),
                final_state_energies_hartree=np.asarray(
                    dip_block.projected_energies_hartree, dtype=float
                ),
                values=values,
                final_state_spin_labels=raw_block.spin_labels,
                final_state_spin_multiplicities=raw_block.spin_multiplicities,
            )
        )

    transition_rdm2 = TransitionRdm2(
        source_label="core_ionized",
        target_label="double_ionized",
        core_hole_spatial_orbital=orbital_space.core_hole_spatial_orbital,
        valence_spatial_orbitals=valence_spatial_orbitals,
        blocks=tuple(blocks),
    )
    validate_transition_rdm2(transition_rdm2)
    return transition_rdm2


def _overlap_summary(overlap: np.ndarray) -> dict[str, float | int]:
    hermitian = 0.5 * (overlap + overlap.conjugate().T)
    off_diagonal = hermitian - np.diag(np.diag(hermitian))
    eigenvalues = np.linalg.eigvalsh(hermitian)
    positive = eigenvalues[eigenvalues > 1.0e-12]
    condition = float(np.max(positive) / np.min(positive)) if positive.size else math.inf
    return {
        "max_abs_off_diagonal": float(np.max(np.abs(off_diagonal), initial=0.0)),
        "minimum_eigenvalue": float(eigenvalues[0]),
        "maximum_eigenvalue": float(eigenvalues[-1]),
        "rank_at_1e_minus_10": int(np.count_nonzero(eigenvalues > 1.0e-10)),
        "condition_number_positive_subspace": condition,
    }


def _block_summary(block: ProjectedBlock) -> dict[str, Any]:
    diagnostics = block.diagnostics
    energy_shift_ev = HARTREE_TO_EV * (
        block.projected_energies_hartree - block.raw_block.energies_hartree
    )
    return {
        "irrep": block.raw_block.irrep_label,
        "state_count": int(len(block.raw_block.energies_hartree)),
        "joint_probability": {
            "minimum": float(np.min(diagnostics.joint_probability)),
            "mean": float(np.mean(diagnostics.joint_probability)),
            "maximum": float(np.max(diagnostics.joint_probability)),
        },
        "diagnostic_projected_energy_shift_ev": {
            "mean_signed": float(np.mean(energy_shift_ev)),
            "mean_absolute": float(np.mean(np.abs(energy_shift_ev))),
            "maximum_absolute": float(np.max(np.abs(energy_shift_ev))),
        },
        "projected_root_overlap": _overlap_summary(block.overlap_matrix),
    }


def _write_state_csv(path: Path, channel: str, blocks: tuple[ProjectedBlock, ...]) -> None:
    fieldnames = [
        "channel",
        "irrep",
        "root",
        "spin_label",
        "raw_energy_hartree",
        "diagnostic_projected_energy_hartree",
        "energy_shift_ev",
        "norm",
        "particle_number_expectation",
        "particle_number_variance",
        "ms_expectation",
        "ms_variance",
        "particle_number_probability",
        "ms_probability",
        "joint_probability",
    ]
    mode = "w" if not path.exists() else "a"
    with path.open(mode, newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if mode == "w":
            writer.writeheader()
        for block in blocks:
            diagnostics = block.diagnostics
            for root, raw_energy in enumerate(block.raw_block.energies_hartree):
                projected_energy = block.projected_energies_hartree[root]
                writer.writerow(
                    {
                        "channel": channel,
                        "irrep": block.raw_block.irrep_label,
                        "root": root,
                        "spin_label": block.raw_block.spin_labels[root],
                        "raw_energy_hartree": float(raw_energy),
                        "diagnostic_projected_energy_hartree": float(projected_energy),
                        "energy_shift_ev": float(HARTREE_TO_EV * (projected_energy - raw_energy)),
                        "norm": float(diagnostics.norm[root]),
                        "particle_number_expectation": float(
                            diagnostics.particle_number_expectation[root]
                        ),
                        "particle_number_variance": float(
                            diagnostics.particle_number_variance[root]
                        ),
                        "ms_expectation": float(diagnostics.ms_expectation[root]),
                        "ms_variance": float(diagnostics.ms_variance[root]),
                        "particle_number_probability": float(
                            diagnostics.particle_number_probability[root]
                        ),
                        "ms_probability": float(diagnostics.ms_probability[root]),
                        "joint_probability": float(diagnostics.joint_probability[root]),
                    }
                )


def _normalized(values: np.ndarray) -> np.ndarray:
    maximum = float(np.max(np.abs(values), initial=0.0))
    if maximum <= 0.0:
        return np.zeros_like(values, dtype=float)
    return np.asarray(values / maximum, dtype=float)


def _shape_metrics(grid_ev: np.ndarray, raw: np.ndarray, projected: np.ndarray) -> dict[str, float]:
    raw_normalized = _normalized(raw)
    projected_normalized = _normalized(projected)
    denominator = float(np.linalg.norm(raw_normalized) * np.linalg.norm(projected_normalized))
    cosine = (
        float(np.dot(raw_normalized, projected_normalized) / denominator)
        if denominator > 0.0
        else 0.0
    )
    raw_area = float(np.trapezoid(np.abs(raw_normalized), grid_ev))
    difference_area = float(np.trapezoid(np.abs(raw_normalized - projected_normalized), grid_ev))
    return {
        "cosine_similarity": cosine,
        "normalized_rmse": float(np.sqrt(np.mean((raw_normalized - projected_normalized) ** 2))),
        "relative_integrated_absolute_difference": (
            difference_area / raw_area if raw_area > 0.0 else math.inf
        ),
    }


def _write_comparison_outputs(
    *,
    output_directory: Path,
    raw_spectrum,
    projected_spectrum,
    ip_blocks: tuple[ProjectedBlock, ...],
    dip_blocks: tuple[ProjectedBlock, ...],
    selected_irrep: str,
    selected_root: int,
    hwhm_hartree: float,
) -> dict[str, Any]:
    raw_sticks = raw_spectrum.stick_spectrum
    projected_sticks = projected_spectrum.stick_spectrum
    if raw_sticks.labels != projected_sticks.labels:
        raise RuntimeError("raw and projected stick labels do not match")

    minimum = min(float(np.min(raw_sticks.energy_hartree)), float(np.min(projected_sticks.energy_hartree)))
    maximum = max(float(np.max(raw_sticks.energy_hartree)), float(np.max(projected_sticks.energy_hartree)))
    window = (minimum - 0.05, maximum + 0.05)
    raw_common = gaussian_broaden(
        energy_hartree=raw_sticks.energy_hartree,
        intensity=raw_sticks.intensity,
        hwhm_hartree=hwhm_hartree,
        window_hartree=window,
        point_count=4000,
        margin_hartree=0.0,
    )
    projected_common = gaussian_broaden(
        energy_hartree=projected_sticks.energy_hartree,
        intensity=projected_sticks.intensity,
        hwhm_hartree=hwhm_hartree,
        window_hartree=window,
        point_count=4000,
        margin_hartree=0.0,
    )
    grid_ev = raw_common.energy_hartree * HARTREE_TO_EV
    raw_curve = np.asarray(raw_common.intensity, dtype=float)
    projected_curve = np.asarray(projected_common.intensity, dtype=float)
    raw_normalized = _normalized(raw_curve)
    projected_normalized = _normalized(projected_curve)

    spectrum_csv = output_directory / "spectrum_comparison.csv"
    with spectrum_csv.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "energy_ev",
                "raw_intensity",
                "diagnostic_projected_intensity",
                "raw_normalized",
                "diagnostic_projected_normalized",
            ]
        )
        writer.writerows(
            zip(grid_ev, raw_curve, projected_curve, raw_normalized, projected_normalized)
        )

    ip_block = next(block for block in ip_blocks if block.raw_block.irrep_label == selected_irrep)
    initial_weight = float(ip_block.diagnostics.joint_probability[selected_root])
    dip_by_irrep = {block.raw_block.irrep_label: block for block in dip_blocks}
    stick_csv = output_directory / "stick_comparison.csv"
    weighted_contamination_numerator = 0.0
    weighted_contamination_denominator = float(np.sum(raw_sticks.intensity))
    with stick_csv.open("w", newline="") as handle:
        fieldnames = [
            "label",
            "initial_joint_probability",
            "final_joint_probability",
            "joint_probability_product",
            "raw_energy_ev",
            "diagnostic_projected_energy_ev",
            "energy_shift_ev",
            "raw_intensity",
            "diagnostic_projected_intensity",
            "intensity_ratio_projected_to_raw",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, label in enumerate(raw_sticks.labels):
            final_irrep, root_text, _spin_label = label.split(":", maxsplit=2)
            final_root = int(root_text)
            final_weight = float(
                dip_by_irrep[final_irrep].diagnostics.joint_probability[final_root]
            )
            product = initial_weight * final_weight
            raw_intensity = float(raw_sticks.intensity[index])
            projected_intensity = float(projected_sticks.intensity[index])
            weighted_contamination_numerator += raw_intensity * (1.0 - product)
            writer.writerow(
                {
                    "label": label,
                    "initial_joint_probability": initial_weight,
                    "final_joint_probability": final_weight,
                    "joint_probability_product": product,
                    "raw_energy_ev": float(raw_sticks.energy_hartree[index] * HARTREE_TO_EV),
                    "diagnostic_projected_energy_ev": float(
                        projected_sticks.energy_hartree[index] * HARTREE_TO_EV
                    ),
                    "energy_shift_ev": float(
                        (projected_sticks.energy_hartree[index] - raw_sticks.energy_hartree[index])
                        * HARTREE_TO_EV
                    ),
                    "raw_intensity": raw_intensity,
                    "diagnostic_projected_intensity": projected_intensity,
                    "intensity_ratio_projected_to_raw": (
                        projected_intensity / raw_intensity if raw_intensity > 0.0 else math.nan
                    ),
                }
            )

    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7.2, 4.2))
    axis.plot(grid_ev, raw_normalized, label="Raw q-sc-EOM", linewidth=1.8)
    axis.plot(
        grid_ev,
        projected_normalized,
        label="Diagnostic N/$M_S$ projection",
        linewidth=1.8,
    )
    axis.set_xlim(450.0, 510.0)
    axis.set_xlabel("Kinetic energy (eV)")
    axis.set_ylabel("Normalized intensity")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_directory / "spectrum_overlay.png", dpi=220)
    figure.savefig(output_directory / "spectrum_overlay.pdf")
    plt.close(figure)

    paper_window = (grid_ev >= 450.0) & (grid_ev <= 510.0)
    raw_peak_index = int(np.argmax(raw_curve))
    projected_peak_index = int(np.argmax(projected_curve))
    raw_peak_paper_index = int(np.flatnonzero(paper_window)[np.argmax(raw_curve[paper_window])])
    projected_peak_paper_index = int(
        np.flatnonzero(paper_window)[np.argmax(projected_curve[paper_window])]
    )
    stick_energy_shift_ev = (
        projected_sticks.energy_hartree - raw_sticks.energy_hartree
    ) * HARTREE_TO_EV
    strongest = np.argsort(raw_sticks.intensity)[::-1][: min(15, len(raw_sticks.intensity))]
    positive_raw = raw_sticks.intensity > max(
        1.0e-16, 1.0e-8 * float(np.max(raw_sticks.intensity))
    )
    intensity_ratio = np.divide(
        projected_sticks.intensity,
        raw_sticks.intensity,
        out=np.full_like(projected_sticks.intensity, np.nan, dtype=float),
        where=positive_raw,
    )
    return {
        "diagnostic_projection_only": True,
        "projected_roots_were_not_rediagonalized": True,
        "selected_initial_state": {
            "irrep": selected_irrep,
            "root": selected_root,
            "joint_probability": initial_weight,
        },
        "intensity_weighted_sector_contamination": (
            weighted_contamination_numerator / weighted_contamination_denominator
            if weighted_contamination_denominator > 0.0
            else math.nan
        ),
        "stick_energy_shift_ev": {
            "mean_signed": float(np.mean(stick_energy_shift_ev)),
            "mean_absolute": float(np.mean(np.abs(stick_energy_shift_ev))),
            "maximum_absolute": float(np.max(np.abs(stick_energy_shift_ev))),
            "strongest_15_mean_absolute": float(
                np.mean(np.abs(stick_energy_shift_ev[strongest]))
            ),
        },
        "stick_intensity_ratio_projected_to_raw": {
            "median_positive_raw": float(np.nanmedian(intensity_ratio)),
            "strongest_15_median": float(np.median(intensity_ratio[strongest])),
            "total_intensity_ratio": float(
                np.sum(projected_sticks.intensity) / np.sum(raw_sticks.intensity)
            ),
        },
        "broadened_spectrum_full_window": {
            **_shape_metrics(grid_ev, raw_curve, projected_curve),
            "raw_peak_ev": float(grid_ev[raw_peak_index]),
            "diagnostic_projected_peak_ev": float(grid_ev[projected_peak_index]),
            "peak_shift_ev": float(grid_ev[projected_peak_index] - grid_ev[raw_peak_index]),
        },
        "broadened_spectrum_450_510_ev": {
            **_shape_metrics(
                grid_ev[paper_window], raw_curve[paper_window], projected_curve[paper_window]
            ),
            "raw_peak_ev": float(grid_ev[raw_peak_paper_index]),
            "diagnostic_projected_peak_ev": float(grid_ev[projected_peak_paper_index]),
            "peak_shift_ev": float(
                grid_ev[projected_peak_paper_index] - grid_ev[raw_peak_paper_index]
            ),
        },
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    arguments = _parse_args()
    config_path = arguments.config.resolve()
    output_directory = arguments.output.resolve()
    if output_directory.exists():
        raise FileExistsError(f"refusing to overwrite output directory: {output_directory}")
    output_directory.mkdir(parents=True)

    config = load_run_config(str(config_path))
    if config.workflow != "auger" or config.solver != "gqe":
        raise ValueError("sector-projection diagnostic requires an Auger GQE config")
    if not isinstance(config.task, AugerTaskConfig):
        raise TypeError("Auger GQE config did not produce AugerTaskConfig")
    from qsceom_spectroscopy.solvers.gqe_checkpoint import load_gqe_checkpoint

    checkpoint_path = Path(str(config.reference_state.gqe_checkpoint_path)).resolve()
    checkpoint = load_gqe_checkpoint(str(checkpoint_path))
    checkpoint_sha256 = _sha256(checkpoint_path)
    shutil.copy2(config_path, output_directory / "submitted_config.yaml")
    shutil.copy2(Path(__file__).resolve(), output_directory / Path(__file__).name)

    molecule_setup = build_molecule_setup(
        geometry=config.molecule.geometry,
        basis=config.molecule.basis,
        charge=config.molecule.charge,
        multiplicity=config.molecule.multiplicity,
        use_symmetry=config.orbital_space.use_symmetry,
        point_group=config.orbital_space.point_group,
        build_openfermion_molecule=True,
        training_inputs=checkpoint["training_inputs"],
    )
    orbital_space = build_orbital_space(
        full_spatial_orbital_count=molecule_setup.full_spatial_orbital_count,
        electron_counts_full=molecule_setup.electron_counts_full,
        mo_occupation_numbers=molecule_setup.mo_occupation_numbers,
        spatial_irrep_labels_full=molecule_setup.spatial_irrep_labels_full,
        frozen_core_spatial_orbitals=config.orbital_space.frozen_core_spatial_orbitals,
        core_hole_spatial_orbital=config.orbital_space.core_hole_spatial_orbital,
        restore_frozen_core_for_eom=config.orbital_space.restore_frozen_core_for_eom,
    )
    hamiltonians, reference = _prepare_quantum_reference(
        config=config,
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
        checkpoint=checkpoint,
    )
    if str(reference.unitary.matrix_backend) != "statevector":
        raise ValueError("diagnostic projection requires matrix_backend=statevector")

    options = config.task.eom
    raw_ip_blocks = _solve_ip_blocks(
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
        hamiltonians=hamiltonians,
        reference=reference,
        options=options,
    )
    raw_dip_blocks = _solve_dip_blocks(
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
        hamiltonians=hamiltonians,
        reference=reference,
        options=options,
    )

    qubit_count = int(hamiltonians.full_qubit_count)
    full_electron_count = int(hamiltonians.full_electron_count)
    ip_blocks = tuple(
        _project_block(
            block,
            unitary=reference.unitary,
            hamiltonian=hamiltonians.full_spin,
            qubit_count=qubit_count,
            target_particle_number=full_electron_count - 1,
            target_two_ms=1,
        )
        for block in raw_ip_blocks
    )
    dip_blocks = tuple(
        _project_block(
            block,
            unitary=reference.unitary,
            hamiltonian=hamiltonians.full_spin,
            qubit_count=qubit_count,
            target_particle_number=full_electron_count - 2,
            target_two_ms=0,
        )
        for block in raw_dip_blocks
    )

    raw_transition_rdm2 = _compute_transition_rdm2(
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
        reference=reference,
        options=options,
        ip_blocks=raw_ip_blocks,
        dip_blocks=raw_dip_blocks,
    )
    projected_transition_rdm2 = _projected_transition_rdm2(
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
        reference=reference,
        options=options,
        ip_blocks=ip_blocks,
        dip_blocks=dip_blocks,
    )

    spectrum_arguments = {
        "molecule_setup": molecule_setup,
        "orbital_space": orbital_space,
        "reference_state": reference.state,
        "core_element": config.orbital_space.core_element or molecule_setup.geometry[0][0],
        "oca_table_path": config.task.spectrum.oca_table_path,
        "gaussian_hwhm_hartree": config.task.spectrum.gaussian_hwhm_hartree,
        "binding_energy_axis": config.task.spectrum.binding_energy_axis,
        "apply_multiplicity_scale": config.task.spectrum.apply_multiplicity_scale,
        "broadening_window_ev": config.export.plot_window_ev,
    }
    raw_spectrum = build_auger_spectrum(
        transition_rdm2=raw_transition_rdm2,
        **spectrum_arguments,
    )
    projected_spectrum = build_auger_spectrum(
        transition_rdm2=projected_transition_rdm2,
        **spectrum_arguments,
    )

    state_csv = output_directory / "state_sector_diagnostics.csv"
    _write_state_csv(state_csv, "IP", ip_blocks)
    _write_state_csv(state_csv, "DIP", dip_blocks)
    selected_irrep = _selected_initial_irrep(molecule_setup, options)
    selected_root = int(options.selected_initial_state.root)
    comparison = _write_comparison_outputs(
        output_directory=output_directory,
        raw_spectrum=raw_spectrum,
        projected_spectrum=projected_spectrum,
        ip_blocks=ip_blocks,
        dip_blocks=dip_blocks,
        selected_irrep=selected_irrep,
        selected_root=selected_root,
        hwhm_hartree=config.task.spectrum.gaussian_hwhm_hartree,
    )
    project_root = Path(__file__).resolve().parents[4]
    def _display_path(target: Path) -> str:
        try:
            return str(target.relative_to(project_root))
        except ValueError:
            return target.name

    summary = {
        "schema_version": 1,
        "diagnostic_projection_only": True,
        "projected_roots_were_not_rediagonalized": True,
        "config_path": _display_path(config_path),
        "checkpoint_path": _display_path(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha256,
        "reference_energy_hartree": float(reference.state.reference_energy_hartree),
        "target_sectors": {
            "IP": {"particle_number": full_electron_count - 1, "two_ms": 1},
            "DIP": {"particle_number": full_electron_count - 2, "two_ms": 0},
        },
        "ip_blocks": [_block_summary(block) for block in ip_blocks],
        "dip_blocks": [_block_summary(block) for block in dip_blocks],
        "spectrum_comparison": comparison,
    }
    with (output_directory / "summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)

    print(json.dumps(summary["spectrum_comparison"], indent=2, allow_nan=False))
    print(f"Wrote sector-projection diagnostic to {output_directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
