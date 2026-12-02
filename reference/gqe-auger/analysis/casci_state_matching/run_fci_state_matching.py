#!/usr/bin/env python3
"""Match exact-sector GQE q-sc-EOM states to same-basis FCI states by overlap."""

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
from scipy.optimize import linear_sum_assignment

from qsceom_spectroscopy.auger.fci import FCIAugerPayload, _FCIAugerCalculation
from qsceom_spectroscopy.auger.qsceom import (
    _compute_transition_rdm2,
    _solve_dip_blocks,
    _solve_ip_blocks,
)
from qsceom_spectroscopy.auger.spectrum import build_auger_spectrum
from qsceom_spectroscopy.flow import build_molecule_setup, build_orbital_space
from qsceom_spectroscopy.qsceom.analysis.fci_statevector import (
    determinant_irrep_weights,
    pyscf_ci_to_interleaved_jw_statevector,
)
from qsceom_spectroscopy.qsceom.analysis.sector_projection import (
    project_state_columns,
    sector_mask,
)
from qsceom_spectroscopy.qsceom.statevector_matrix import _sparse_operator_matrix
from qsceom_spectroscopy.run_config import AugerTaskConfig, load_run_config
from qsceom_spectroscopy.runner import _prepare_quantum_reference
from qsceom_spectroscopy.types import HARTREE_TO_EV


@dataclass(frozen=True)
class QuantumStateRecord:
    source: str
    spin: str
    irrep: str
    root: int
    energy_hartree: float
    statevector: np.ndarray
    occupations: np.ndarray
    sector_probability: float
    irrep_probability: float
    transition_label: str
    kinetic_energy_ev: float
    intensity: float


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _orbital_occupations(states: np.ndarray, spatial_orbital_count: int) -> np.ndarray:
    matrix = np.asarray(states, dtype=complex)
    if matrix.ndim == 1:
        matrix = matrix[:, np.newaxis]
    probabilities = np.abs(matrix) ** 2
    indices = np.arange(matrix.shape[0], dtype=np.uint64)
    occupations = np.zeros((matrix.shape[1], int(spatial_orbital_count)), dtype=float)
    for orbital in range(int(spatial_orbital_count)):
        alpha = ((indices >> np.uint64(2 * orbital)) & np.uint64(1)).astype(float)
        beta = ((indices >> np.uint64(2 * orbital + 1)) & np.uint64(1)).astype(float)
        occupations[:, orbital] = (alpha + beta) @ probabilities
    return occupations


def _statevector_matrix(unitary, excitations) -> np.ndarray:
    return np.column_stack([unitary.excitation_statevector(excitation) for excitation in excitations])


def _spectrum_lookup(spectrum) -> dict[str, tuple[float, float]]:
    sticks = spectrum.stick_spectrum
    return {
        label: (float(energy * HARTREE_TO_EV), float(intensity))
        for label, energy, intensity in zip(sticks.labels, sticks.energy_hartree, sticks.intensity)
    }


def _build_molecule_and_orbitals(gqe_config, fci_config, training_inputs):
    molecule_setup = build_molecule_setup(
        geometry=gqe_config.molecule.geometry,
        basis=gqe_config.molecule.basis,
        charge=gqe_config.molecule.charge,
        multiplicity=gqe_config.molecule.multiplicity,
        use_symmetry=gqe_config.orbital_space.use_symmetry,
        point_group=gqe_config.orbital_space.point_group,
        build_openfermion_molecule=True,
        training_inputs=training_inputs,
    )
    gqe_orbital_space = build_orbital_space(
        full_spatial_orbital_count=molecule_setup.full_spatial_orbital_count,
        electron_counts_full=molecule_setup.electron_counts_full,
        mo_occupation_numbers=molecule_setup.mo_occupation_numbers,
        spatial_irrep_labels_full=molecule_setup.spatial_irrep_labels_full,
        frozen_core_spatial_orbitals=gqe_config.orbital_space.frozen_core_spatial_orbitals,
        core_hole_spatial_orbital=gqe_config.orbital_space.core_hole_spatial_orbital,
        restore_frozen_core_for_eom=gqe_config.orbital_space.restore_frozen_core_for_eom,
    )
    fci_orbital_space = build_orbital_space(
        full_spatial_orbital_count=molecule_setup.full_spatial_orbital_count,
        electron_counts_full=molecule_setup.electron_counts_full,
        mo_occupation_numbers=molecule_setup.mo_occupation_numbers,
        spatial_irrep_labels_full=molecule_setup.spatial_irrep_labels_full,
        frozen_core_spatial_orbitals=fci_config.orbital_space.frozen_core_spatial_orbitals,
        core_hole_spatial_orbital=fci_config.orbital_space.core_hole_spatial_orbital,
        restore_frozen_core_for_eom=fci_config.orbital_space.restore_frozen_core_for_eom,
    )
    return molecule_setup, gqe_orbital_space, fci_orbital_space


def _compute_gqe_records(
    *,
    molecule_setup,
    orbital_space,
    hamiltonians,
    reference,
    config,
):
    if not isinstance(config.task, AugerTaskConfig):
        raise TypeError("GQE config must contain an Auger task")
    options = config.task.eom
    ip_blocks = _solve_ip_blocks(
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
        hamiltonians=hamiltonians,
        reference=reference,
        options=options,
    )
    dip_blocks = _solve_dip_blocks(
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
        hamiltonians=hamiltonians,
        reference=reference,
        options=options,
    )
    transition_rdm2 = _compute_transition_rdm2(
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
        reference=reference,
        options=options,
        ip_blocks=ip_blocks,
        dip_blocks=dip_blocks,
    )
    spectrum = build_auger_spectrum(
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
        reference_state=reference.state,
        transition_rdm2=transition_rdm2,
        core_element=config.orbital_space.core_element or molecule_setup.geometry[0][0],
        oca_table_path=config.task.spectrum.oca_table_path,
        gaussian_hwhm_hartree=config.task.spectrum.gaussian_hwhm_hartree,
        binding_energy_axis=config.task.spectrum.binding_energy_axis,
        apply_multiplicity_scale=config.task.spectrum.apply_multiplicity_scale,
        broadening_window_ev=config.export.plot_window_ev,
    )
    lookup = _spectrum_lookup(spectrum)
    qubit_count = int(hamiltonians.full_qubit_count)
    dip_mask = sector_mask(qubit_count, target_particle_number=8, target_two_ms=0)
    records: list[QuantumStateRecord] = []
    for block in dip_blocks:
        raw_states = _statevector_matrix(reference.unitary, block.excitations) @ block.eigenvectors
        projected_states, weights = project_state_columns(raw_states, dip_mask)
        occupations = _orbital_occupations(
            projected_states, molecule_setup.full_spatial_orbital_count
        )
        for root in range(projected_states.shape[1]):
            spin = str(block.spin_labels[root])
            label = f"{block.irrep_label}:{root}:{spin}"
            kinetic_energy_ev, intensity = lookup[label]
            record = QuantumStateRecord(
                source="gqe",
                spin=spin,
                irrep=str(block.irrep_label),
                root=root,
                energy_hartree=float(block.energies_hartree[root]),
                statevector=np.asarray(projected_states[:, root], dtype=complex),
                occupations=np.asarray(occupations[root], dtype=float),
                sector_probability=float(weights[root]),
                irrep_probability=1.0,
                transition_label=label,
                kinetic_energy_ev=kinetic_energy_ev,
                intensity=intensity,
            )
            records.append(record)

    selected_irrep = str(options.selected_initial_state.irrep)
    selected_root = int(options.selected_initial_state.root)
    ip_block = next(block for block in ip_blocks if block.irrep_label == selected_irrep)
    ip_raw = _statevector_matrix(reference.unitary, ip_block.excitations) @ ip_block.eigenvectors
    ip_projected, ip_weights = project_state_columns(
        ip_raw,
        sector_mask(qubit_count, target_particle_number=9, target_two_ms=1),
    )
    return records, ip_projected[:, selected_root], float(ip_weights[selected_root]), spectrum


def _compute_fci_records(
    *,
    molecule_setup,
    orbital_space,
    config,
):
    from pyscf import symm

    if not isinstance(config.task, AugerTaskConfig):
        raise TypeError("FCI config must contain an Auger task")
    calculation = _FCIAugerCalculation()
    reference_state = calculation.prepare_reference_state(
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
        config=config,
    )
    eom_states = calculation.compute_eom_states(
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
        reference_state=reference_state,
        config=config,
    )
    transition_rdm2 = calculation.compute_transition_data(
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
        reference_state=reference_state,
        eom_states=eom_states,
        config=config,
    )
    spectrum = build_auger_spectrum(
        molecule_setup=molecule_setup,
        orbital_space=orbital_space,
        reference_state=reference_state,
        transition_rdm2=transition_rdm2,
        core_element=config.orbital_space.core_element or molecule_setup.geometry[0][0],
        oca_table_path=config.task.spectrum.oca_table_path,
        gaussian_hwhm_hartree=config.task.spectrum.gaussian_hwhm_hartree,
        binding_energy_axis=config.task.spectrum.binding_energy_axis,
        apply_multiplicity_scale=config.task.spectrum.apply_multiplicity_scale,
        broadening_window_ev=config.export.plot_window_ev,
    )
    lookup = _spectrum_lookup(spectrum)
    payload = reference_state.solver_state_payload
    if not isinstance(payload, FCIAugerPayload):
        raise TypeError("FCI calculation did not return FCIAugerPayload")
    norb = len(payload.active_spatial_orbitals)
    nelec_dip = (payload.active_electron_counts[0] - 1, payload.active_electron_counts[1] - 1)
    irrep_ids = tuple(int(value) for value in molecule_setup.spatial_irrep_ids_full)
    point_group = str(molecule_setup.pyscf_molecule.groupname)
    records: list[QuantumStateRecord] = []
    for spin, energies, cis in (
        ("Singlet", payload.singlet_energies_hartree, payload.singlet_cis),
        ("Triplet", payload.triplet_energies_hartree, payload.triplet_cis),
    ):
        for root, (energy, ci_vector) in enumerate(zip(energies, cis)):
            statevector = pyscf_ci_to_interleaved_jw_statevector(
                np.asarray(ci_vector), norb, nelec_dip
            )
            norm = float(np.vdot(statevector, statevector).real)
            statevector /= math.sqrt(norm)
            irrep_weights = determinant_irrep_weights(
                np.asarray(ci_vector), norb, nelec_dip, irrep_ids
            )
            irrep_id, irrep_probability = max(irrep_weights.items(), key=lambda item: item[1])
            irrep = str(symm.irrep_id2name(point_group, int(irrep_id)))
            label = f"{spin.lower()}:{root}:{spin}"
            kinetic_energy_ev, intensity = lookup[label]
            records.append(
                QuantumStateRecord(
                    source="fci",
                    spin=spin,
                    irrep=irrep,
                    root=root,
                    energy_hartree=float(energy),
                    statevector=statevector,
                    occupations=_orbital_occupations(statevector, norb)[0],
                    sector_probability=1.0,
                    irrep_probability=float(irrep_probability),
                    transition_label=label,
                    kinetic_energy_ev=kinetic_energy_ev,
                    intensity=intensity,
                )
            )

    initial_index = int(config.task.eom.selected_initial_state.root)
    initial_ci = payload.core_ionized_cis[initial_index]
    nelec_ip = (payload.active_electron_counts[0], payload.active_electron_counts[1] - 1)
    initial_state = pyscf_ci_to_interleaved_jw_statevector(initial_ci, norb, nelec_ip)
    initial_state /= math.sqrt(float(np.vdot(initial_state, initial_state).real))
    return records, initial_state, spectrum, payload, reference_state


def _match_records(gqe_records: list[QuantumStateRecord], fci_records: list[QuantumStateRecord]):
    matches: list[dict[str, Any]] = []
    assignments: dict[tuple[str, int], dict[str, Any]] = {}
    groups = sorted({(record.spin, record.irrep) for record in gqe_records})
    for spin, irrep in groups:
        g_group = [record for record in gqe_records if (record.spin, record.irrep) == (spin, irrep)]
        f_group = [record for record in fci_records if (record.spin, record.irrep) == (spin, irrep)]
        if not g_group or not f_group:
            continue
        g_states = np.column_stack([record.statevector for record in g_group])
        f_states = np.column_stack([record.statevector for record in f_group])
        overlap = np.abs(g_states.conjugate().T @ f_states) ** 2
        rows, columns = linear_sum_assignment(-overlap)
        for row, column in zip(rows, columns):
            g_record = g_group[int(row)]
            f_record = f_group[int(column)]
            assigned_overlap = float(overlap[row, column])
            alternatives = np.delete(overlap[row], column)
            second_best = float(np.max(alternatives, initial=0.0))
            row_best = float(np.max(overlap[row], initial=0.0))
            occupation_distance = float(
                np.linalg.norm(g_record.occupations - f_record.occupations)
            )
            result = {
                "spin": spin,
                "irrep": irrep,
                "gqe_root": g_record.root,
                "fci_root": f_record.root,
                "overlap_squared": assigned_overlap,
                "gqe_row_best_overlap_squared": row_best,
                "second_best_overlap_squared": second_best,
                "overlap_margin": assigned_overlap - second_best,
                "occupation_l2_distance": occupation_distance,
                "gqe_sector_probability": g_record.sector_probability,
                "fci_irrep_probability": f_record.irrep_probability,
                "gqe_kinetic_energy_ev": g_record.kinetic_energy_ev,
                "fci_kinetic_energy_ev": f_record.kinetic_energy_ev,
                "gqe_minus_fci_energy_ev": (
                    g_record.kinetic_energy_ev - f_record.kinetic_energy_ev
                ),
                "gqe_intensity": g_record.intensity,
                "fci_intensity": f_record.intensity,
            }
            matches.append(result)
            assignments[(g_record.irrep, g_record.root)] = {
                **result,
                "gqe_record": g_record,
                "fci_record": f_record,
            }
    return matches, assignments


def _record_rows(records: list[QuantumStateRecord]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in records:
        row: dict[str, Any] = {
            "source": record.source,
            "spin": record.spin,
            "irrep": record.irrep,
            "root": record.root,
            "energy_hartree": record.energy_hartree,
            "kinetic_energy_ev": record.kinetic_energy_ev,
            "intensity": record.intensity,
            "sector_probability": record.sector_probability,
            "irrep_probability": record.irrep_probability,
        }
        for orbital, occupation in enumerate(record.occupations):
            row[f"occupation_orbital_{orbital}"] = float(occupation)
        rows.append(row)
    return rows


def _table2_rows(
    channel_map_rows: list[dict[str, str]],
    table2_source_rows: list[dict[str, str]],
    assignments: dict[tuple[str, int], dict[str, Any]],
    fci_records: list[QuantumStateRecord],
) -> list[dict[str, Any]]:
    source_by_channel = {row["channel_id"]: row for row in table2_source_rows}
    fci_by_state = {
        (record.spin, record.irrep, record.root): record for record in fci_records
    }
    rows: list[dict[str, Any]] = []
    for channel in channel_map_rows:
        source = source_by_channel[channel["channel_id"]]
        result: dict[str, Any] = {
            "channel_id": channel["channel_id"],
            "configuration": channel["configuration"],
            "gqe_energy_ev": source.get("gqe_energy_ev", ""),
            "vqe_energy_ev": source.get("vqe_energy_ev", ""),
            "gqe_relative_intensity": source.get("gqe_relative_intensity", ""),
            "vqe_relative_intensity": source.get("vqe_relative_intensity", ""),
            "gqe_irrep": channel.get("gqe_irrep", ""),
            "gqe_state": channel.get("gqe_state", ""),
        }
        if channel.get("gqe_irrep") and channel.get("gqe_state"):
            key = (channel["gqe_irrep"], int(channel["gqe_state"]))
            assignment = assignments.get(key)
            if assignment is not None:
                result.update(
                    {
                        "fci_spin": assignment["spin"],
                        "fci_irrep": assignment["irrep"],
                        "fci_root": assignment["fci_root"],
                        "fci_energy_ev": assignment["fci_kinetic_energy_ev"],
                        "fci_intensity": assignment["fci_intensity"],
                        "overlap_squared": assignment["overlap_squared"],
                        "overlap_margin": assignment["overlap_margin"],
                        "occupation_l2_distance": assignment["occupation_l2_distance"],
                        "fci_irrep_probability": assignment["fci_irrep_probability"],
                    }
                )
        elif channel.get("casci_spin") and channel.get("casci_irrep") and channel.get(
            "casci_state"
        ):
            direct_key = (
                channel["casci_spin"],
                channel["casci_irrep"],
                int(channel["casci_state"]),
            )
            fci_record = fci_by_state.get(direct_key)
            if fci_record is None:
                raise ValueError(f"direct CASCI assignment {direct_key!r} is unavailable")
            result.update(
                {
                    "fci_spin": fci_record.spin,
                    "fci_irrep": fci_record.irrep,
                    "fci_root": fci_record.root,
                    "fci_energy_ev": fci_record.kinetic_energy_ev,
                    "fci_intensity": fci_record.intensity,
                    "fci_irrep_probability": fci_record.irrep_probability,
                }
            )
        rows.append(result)

    matched_intensities = [
        float(row["fci_intensity"]) for row in rows if row.get("fci_intensity") not in (None, "")
    ]
    maximum = max(matched_intensities, default=0.0)
    for row in rows:
        if row.get("fci_intensity") not in (None, "") and maximum > 0.0:
            row["fci_relative_intensity_matched"] = int(
                round(100.0 * float(row["fci_intensity"]) / maximum)
            )
        else:
            row["fci_relative_intensity_matched"] = ""
    return rows


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gqe-config", required=True, type=Path)
    parser.add_argument("--fci-config", required=True, type=Path)
    parser.add_argument("--channel-map", required=True, type=Path)
    parser.add_argument("--table2-source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    arguments = _parse_args()
    output_directory = arguments.output.resolve()
    if output_directory.exists():
        raise FileExistsError(f"refusing to overwrite output directory: {output_directory}")
    output_directory.mkdir(parents=True)

    gqe_config = load_run_config(str(arguments.gqe_config.resolve()))
    fci_config = load_run_config(str(arguments.fci_config.resolve()))
    from qsceom_spectroscopy.solvers.gqe_checkpoint import load_gqe_checkpoint

    checkpoint_path = Path(str(gqe_config.reference_state.gqe_checkpoint_path)).resolve()
    checkpoint = load_gqe_checkpoint(str(checkpoint_path))
    checkpoint_sha256 = _sha256(checkpoint_path)
    shutil.copy2(arguments.gqe_config.resolve(), output_directory / "gqe_config.yaml")
    shutil.copy2(arguments.fci_config.resolve(), output_directory / "fci_config.yaml")
    shutil.copy2(arguments.channel_map.resolve(), output_directory / "channel_map.csv")
    shutil.copy2(Path(__file__).resolve(), output_directory / Path(__file__).name)

    molecule_setup, gqe_orbital_space, fci_orbital_space = _build_molecule_and_orbitals(
        gqe_config, fci_config, checkpoint["training_inputs"]
    )
    hamiltonians, gqe_reference = _prepare_quantum_reference(
        config=gqe_config,
        molecule_setup=molecule_setup,
        orbital_space=gqe_orbital_space,
        checkpoint=checkpoint,
    )
    gqe_records, gqe_initial, gqe_initial_weight, gqe_spectrum = _compute_gqe_records(
        molecule_setup=molecule_setup,
        orbital_space=gqe_orbital_space,
        hamiltonians=hamiltonians,
        reference=gqe_reference,
        config=gqe_config,
    )
    fci_records, fci_initial, fci_spectrum, fci_payload, fci_reference = _compute_fci_records(
        molecule_setup=molecule_setup,
        orbital_space=fci_orbital_space,
        config=fci_config,
    )

    np.savez_compressed(output_directory / "matched_statevectors.npz",
        gqe=np.column_stack([r.statevector for r in gqe_records]),
        fci=np.column_stack([r.statevector for r in fci_records]),
        gqe_spin=np.array([r.spin for r in gqe_records]),
        gqe_irrep=np.array([r.irrep for r in gqe_records]),
        gqe_root=np.array([r.root for r in gqe_records]),
        fci_spin=np.array([r.spin for r in fci_records]),
        fci_irrep=np.array([r.irrep for r in fci_records]),
        fci_root=np.array([r.root for r in fci_records]))
    initial_overlap = float(abs(np.vdot(gqe_initial, fci_initial)) ** 2)
    matches, assignments = _match_records(gqe_records, fci_records)

    hamiltonian_matrix = _sparse_operator_matrix(
        hamiltonians.full_spin, int(hamiltonians.full_qubit_count)
    )
    fci_state_matrix = np.column_stack([record.statevector for record in fci_records])
    qubit_energies = np.sum(
        fci_state_matrix.conjugate() * (hamiltonian_matrix @ fci_state_matrix), axis=0
    ).real
    expected_total_energies = np.asarray(
        [record.energy_hartree for record in fci_records], dtype=float
    ) + float(molecule_setup.nuclear_repulsion_energy_hartree)
    fci_energy_replay_max_error = float(
        np.max(np.abs(qubit_energies - expected_total_energies), initial=0.0)
    )

    same_group_fci_overlaps: list[float] = []
    for spin, irrep in sorted({(record.spin, record.irrep) for record in fci_records}):
        group = [record.statevector for record in fci_records if (record.spin, record.irrep) == (spin, irrep)]
        if len(group) < 2:
            continue
        matrix = np.column_stack(group)
        overlap = matrix.conjugate().T @ matrix
        off_diagonal = overlap - np.diag(np.diag(overlap))
        same_group_fci_overlaps.append(float(np.max(np.abs(off_diagonal), initial=0.0)))

    channel_map_rows = _read_csv(arguments.channel_map.resolve())
    table2_source_rows = _read_csv(arguments.table2_source.resolve())
    table2_rows = _table2_rows(
        channel_map_rows,
        table2_source_rows,
        assignments,
        fci_records,
    )
    table2_fields = [
        "channel_id",
        "configuration",
        "gqe_energy_ev",
        "vqe_energy_ev",
        "fci_energy_ev",
        "gqe_relative_intensity",
        "vqe_relative_intensity",
        "fci_relative_intensity_matched",
        "fci_intensity",
        "gqe_irrep",
        "gqe_state",
        "fci_spin",
        "fci_irrep",
        "fci_root",
        "overlap_squared",
        "overlap_margin",
        "occupation_l2_distance",
        "fci_irrep_probability",
    ]
    _write_csv(output_directory / "table2_fci_matches.csv", table2_rows, table2_fields)
    match_fields = list(matches[0]) if matches else []
    _write_csv(output_directory / "all_state_matches.csv", matches, match_fields)
    record_fields = [
        "source",
        "spin",
        "irrep",
        "root",
        "energy_hartree",
        "kinetic_energy_ev",
        "intensity",
        "sector_probability",
        "irrep_probability",
        *[
            f"occupation_orbital_{orbital}"
            for orbital in range(molecule_setup.full_spatial_orbital_count)
        ],
    ]
    _write_csv(output_directory / "gqe_state_properties.csv", _record_rows(gqe_records), record_fields)
    _write_csv(output_directory / "fci_state_properties.csv", _record_rows(fci_records), record_fields)

    matched_table_rows = [row for row in table2_rows if row.get("overlap_squared") not in (None, "")]
    summary = {
        "schema_version": 1,
        "checkpoint_sha256": checkpoint_sha256,
        "matching_method": "maximum-total-overlap Hungarian assignment within spin and irrep",
        "q_sc_eom_states_projected_to_exact_n8_ms0": True,
        "gqe_selected_ip_joint_sector_probability": gqe_initial_weight,
        "selected_initial_state_overlap_squared": initial_overlap,
        "gqe_state_count": len(gqe_records),
        "fci_state_count": len(fci_records),
        "matched_state_count": len(matches),
        "table2_matched_channel_count": len(matched_table_rows),
        "table2_overlap_squared": {
            "minimum": float(
                min((float(row["overlap_squared"]) for row in matched_table_rows), default=math.nan)
            ),
            "mean": float(
                np.mean([float(row["overlap_squared"]) for row in matched_table_rows])
            )
            if matched_table_rows
            else math.nan,
            "maximum": float(
                max((float(row["overlap_squared"]) for row in matched_table_rows), default=math.nan)
            ),
        },
        "fci_statevector_energy_replay_max_abs_error_hartree": fci_energy_replay_max_error,
        "fci_projected_state_max_abs_offdiagonal_overlap": max(
            same_group_fci_overlaps, default=0.0
        ),
        "fci_reference_ground_total_energy_hartree": float(
            fci_payload.ground_state_total_energy_hartree
        ),
        "gqe_spectrum_transition_count": len(gqe_spectrum.stick_spectrum.labels),
        "fci_spectrum_transition_count": len(fci_spectrum.stick_spectrum.labels),
    }
    with (output_directory / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, allow_nan=True)
    np.savez_compressed(
        output_directory / "overlap_assignments.npz",
        overlap_squared=np.asarray([match["overlap_squared"] for match in matches]),
        gqe_root=np.asarray([match["gqe_root"] for match in matches], dtype=int),
        fci_root=np.asarray([match["fci_root"] for match in matches], dtype=int),
    )
    print(json.dumps(summary, indent=2, allow_nan=True))
    print(f"Wrote FCI state matching to {output_directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
