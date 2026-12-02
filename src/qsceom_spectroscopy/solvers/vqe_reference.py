"""UCCSD-VQE reference provider for solver-independent q-sc-EOM."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from qsceom_spectroscopy.errors import InputValidationError
from qsceom_spectroscopy.flow.reference_state import PreparedReferenceState
from qsceom_spectroscopy.solvers.quantum_reference import (
    PreparedQuantumReference,
    configure_cudaq_target,
    resolve_matrix_backend,
)

if TYPE_CHECKING:
    from qsceom_spectroscopy.flow.molecule_setup import MoleculeSetup
    from qsceom_spectroscopy.flow.orbital_space import OrbitalSpace
    from qsceom_spectroscopy.run_config import RunConfig
    from qsceom_spectroscopy.solvers.quantum_hamiltonians import QuantumHamiltonians


def _build_active_uccsd_excitations(
    *,
    molecule_setup: MoleculeSetup,
    orbital_space: OrbitalSpace,
    qubit_count: int,
    electron_count: int,
    target_irrep: str,
) -> tuple[list[int], list[int], int, int]:
    from cudaq.kernels.uccsd import uccsd_get_excitation_list

    (
        singles_alpha,
        singles_beta,
        doubles_mixed,
        doubles_alpha,
        doubles_beta,
    ) = uccsd_get_excitation_list(electron_count, qubit_count)
    singles = singles_alpha + singles_beta
    doubles = doubles_mixed + doubles_alpha + doubles_beta

    if molecule_setup.use_symmetry:
        from qsceom_spectroscopy.chemistry.symmetry_utils import (
            filter_irrep_excitations,
            split_excitations_by_irrep,
        )

        excitation_operators = [((p,), (q,)) for p, q in singles]
        excitation_operators.extend(((p, q), (r, s)) for p, q, r, s in doubles)
        buckets = split_excitations_by_irrep(
            excitation_operators,
            orbital_space.spatial_irrep_labels_reference_active,
            group=molecule_setup.point_group or "C1",
            ordering="interleaved",
        )
        singles, doubles = filter_irrep_excitations(buckets, target_irrep)

    n_singles = len(singles)
    n_doubles = len(doubles)
    # CUDA-Q kernels require a typed list argument even when the corresponding
    # loop count is zero.  The sentinel indices are never executed.
    singles_flat = [index for excitation in singles for index in excitation] if singles else [0, 0]
    doubles_flat = (
        [index for excitation in doubles for index in excitation] if doubles else [0, 0, 0, 0]
    )
    return singles_flat, doubles_flat, n_singles, n_doubles


def _map_active_spin_indices_to_full(
    indices: list[int],
    active_spatial_orbitals: tuple[int, ...],
) -> list[int]:
    mapped: list[int] = []
    for active_spin_orbital in indices:
        active_spatial_orbital = int(active_spin_orbital) // 2
        spin = int(active_spin_orbital) % 2
        full_spatial_orbital = active_spatial_orbitals[active_spatial_orbital]
        mapped.append(2 * full_spatial_orbital + spin)
    return mapped


def _save_parameters(
    *,
    config: RunConfig,
    energy_hartree: float,
    theta: np.ndarray,
    singles_flat: list[int],
    doubles_flat: list[int],
    singles_flat_full: list[int],
    doubles_flat_full: list[int],
    n_singles: int,
    n_doubles: int,
    hamiltonians: QuantumHamiltonians,
    orbital_space: OrbitalSpace,
) -> str:
    output_directory = Path(config.export.output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    output_path = output_directory / "uccsd_params.json"
    payload = {
        "schema_version": 3,
        "theta_opt": theta.tolist(),
        "E_vqe": float(energy_hartree),
        "n_singles": int(n_singles),
        "n_doubles": int(n_doubles),
        "singles_flat": singles_flat,
        "doubles_flat": doubles_flat,
        "singles_flat_full": singles_flat_full,
        "doubles_flat_full": doubles_flat_full,
        "qubit_count_frozen": hamiltonians.reference_qubit_count,
        "qubit_count_full": hamiltonians.full_qubit_count,
        "electron_count_frozen": hamiltonians.reference_electron_count,
        "frozen_spatial_orbitals": list(orbital_space.frozen_core_spatial_orbitals),
    }
    with output_path.open("w") as handle:
        json.dump(payload, handle, indent=2)
    return str(output_path)


class VQEReferenceProvider:
    """Optimize UCCSD in the reference space and embed it in the full space."""

    solver_name = "vqe"

    def prepare(
        self,
        *,
        molecule_setup: MoleculeSetup,
        orbital_space: OrbitalSpace,
        hamiltonians: QuantumHamiltonians,
        config: RunConfig,
    ) -> PreparedQuantumReference:
        """Prepare and validate a full-space UCCSD reference for q-sc-EOM.

        Saved active-space parameters are either verified and reused or used as
        an optimization start.  The resulting circuit indices are mapped into
        the full interleaved spin-orbital space before return.
        """

        from qsceom_spectroscopy.qsceom.reference_unitary import UCCSDReferenceUnitary
        from qsceom_spectroscopy.solvers.vqe_parameters import (
            validate_saved_uccsd_parameters,
            verify_reused_vqe_energy,
        )
        from qsceom_spectroscopy.vqe.ansatz import make_cost_function

        reference_config = config.reference_state
        if reference_config.seed is None:
            raise InputValidationError("VQE requires reference_state.seed")
        if hamiltonians.reference_qubit_count != 2 * len(
            orbital_space.reference_active_spatial_orbitals
        ):
            raise ValueError("reference Hamiltonian and orbital space disagree")
        if hamiltonians.reference_electron_count != sum(
            orbital_space.reference_active_electron_counts
        ):
            raise ValueError("reference Hamiltonian and electron counts disagree")

        print("\n[Reference] Preparing UCCSD-VQE state...")
        configure_cudaq_target(reference_config)
        backend = resolve_matrix_backend(
            reference_config,
            qubit_count=hamiltonians.full_qubit_count,
        )
        singles_flat, doubles_flat, n_singles, n_doubles = _build_active_uccsd_excitations(
            molecule_setup=molecule_setup,
            orbital_space=orbital_space,
            qubit_count=hamiltonians.reference_qubit_count,
            electron_count=hamiltonians.reference_electron_count,
            target_irrep=reference_config.target_ground_state_irrep,
        )
        parameter_count = n_singles + n_doubles
        print(f"  UCCSD parameters: {parameter_count} (singles={n_singles}, doubles={n_doubles})")
        print(f"  q-sc-EOM matrix backend: {backend}")
        cost = make_cost_function(
            hamiltonians.reference_spin,
            hamiltonians.reference_qubit_count,
            hamiltonians.reference_electron_count,
            singles_flat,
            doubles_flat,
            n_singles,
            n_doubles,
        )

        initial_theta: np.ndarray | None = None
        saved_energy: float | None = None
        if reference_config.initial_parameters_path is not None:
            parameter_path = Path(reference_config.initial_parameters_path)
            if not parameter_path.is_file():
                raise InputValidationError(f"VQE parameter file not found: {parameter_path}")
            with parameter_path.open() as handle:
                parameter_data = json.load(handle)
            initial_theta, saved_energy = validate_saved_uccsd_parameters(
                parameter_data,
                parameter_count=parameter_count,
                n_singles=n_singles,
                n_doubles=n_doubles,
                singles_flat=singles_flat,
                doubles_flat=doubles_flat,
                qubit_count_frozen=hamiltonians.reference_qubit_count,
                electron_count_frozen=hamiltonians.reference_electron_count,
                frozen_spatial_orbitals=orbital_space.frozen_core_spatial_orbitals,
                require_reuse_metadata=reference_config.reuse_optimized_parameters,
            )

        trial_diagnostics: list[dict[str, object]] = []
        best_energy = float("inf")
        best_theta: np.ndarray | None = None
        if initial_theta is not None and reference_config.reuse_optimized_parameters:
            best_theta = np.asarray(initial_theta, dtype=float)
            best_energy = float(cost(best_theta))
            verify_reused_vqe_energy(
                saved_energy=saved_energy,
                evaluated_energy=best_energy,
                tolerance_hartree=reference_config.verify_energy_tolerance_hartree,
            )
            print(f"  Reused saved parameters: E = {best_energy:.10f} Ha")
            trial_diagnostics.append(
                {
                    "trial": 0,
                    "energy_hartree": best_energy,
                    "success": True,
                    "function_evaluations": 1,
                    "reused": True,
                }
            )
        elif parameter_count == 0:
            best_theta = np.zeros(0, dtype=float)
            best_energy = float(cost(best_theta))
            print(f"  Empty ansatz: E = {best_energy:.10f} Ha")
            trial_diagnostics.append(
                {
                    "trial": 0,
                    "energy_hartree": best_energy,
                    "success": True,
                    "function_evaluations": 1,
                    "reused": False,
                }
            )
        else:
            from scipy.optimize import minimize

            for trial in range(reference_config.trial_count):
                if trial == 0 and initial_theta is not None:
                    starting_theta = np.asarray(initial_theta, dtype=float).copy()
                elif trial == 0:
                    starting_theta = np.zeros(parameter_count, dtype=float)
                else:
                    rng = np.random.default_rng(int(reference_config.seed) + trial)
                    starting_theta = rng.uniform(-0.1, 0.1, parameter_count)

                optimization = minimize(
                    cost,
                    starting_theta,
                    method=reference_config.optimization_method,
                    options={"maxiter": reference_config.max_iterations},
                )
                energy = float(optimization.fun)
                trial_diagnostics.append(
                    {
                        "trial": trial,
                        "energy_hartree": energy,
                        "success": bool(optimization.success),
                        "function_evaluations": int(optimization.nfev),
                        "iterations": int(getattr(optimization, "nit", 0)),
                        "reused": False,
                    }
                )
                print(
                    f"  Trial {trial + 1}: E = {energy:.10f} Ha "
                    f"(success={bool(optimization.success)}, "
                    f"nfev={int(optimization.nfev)})"
                )
                if np.isfinite(energy) and energy < best_energy:
                    best_energy = energy
                    best_theta = np.asarray(optimization.x, dtype=float).copy()

        if best_theta is None or not np.isfinite(best_energy):
            raise RuntimeError("VQE did not produce a finite reference state")

        active_orbitals = orbital_space.reference_active_spatial_orbitals
        singles_flat_full = _map_active_spin_indices_to_full(
            singles_flat,
            active_orbitals,
        )
        doubles_flat_full = _map_active_spin_indices_to_full(
            doubles_flat,
            active_orbitals,
        )
        unitary = UCCSDReferenceUnitary(
            theta_opt=best_theta.tolist(),
            singles_flat=singles_flat_full,
            doubles_flat=doubles_flat_full,
            n_singles=n_singles,
            n_doubles=n_doubles,
            electron_count=hamiltonians.full_electron_count,
            qubit_count=hamiltonians.full_qubit_count,
            matrix_backend=backend,
        )
        full_space_energy = float(unitary.observe_reference(hamiltonians.full_spin))
        energy_difference = abs(full_space_energy - best_energy)
        if energy_difference > reference_config.verify_energy_tolerance_hartree:
            raise InputValidationError(
                "VQE reference-space and full-space energies disagree: "
                f"active={best_energy:.12f} Ha, full={full_space_energy:.12f} Ha, "
                f"difference={energy_difference:.3e} Ha"
            )
        print(
            f"  Reference energy: {full_space_energy:.10f} Ha "
            f"(active/full difference={energy_difference:.3e} Ha)"
        )

        parameters_path = None
        if reference_config.save_parameters:
            parameters_path = _save_parameters(
                config=config,
                energy_hartree=best_energy,
                theta=best_theta,
                singles_flat=singles_flat,
                doubles_flat=doubles_flat,
                singles_flat_full=singles_flat_full,
                doubles_flat_full=doubles_flat_full,
                n_singles=n_singles,
                n_doubles=n_doubles,
                hamiltonians=hamiltonians,
                orbital_space=orbital_space,
            )

        state = PreparedReferenceState(
            solver_name=self.solver_name,
            reference_energy_hartree=full_space_energy,
            reference_active_spatial_orbital_count=len(active_orbitals),
            reference_active_electron_counts=(
                int(orbital_space.reference_active_electron_counts[0]),
                int(orbital_space.reference_active_electron_counts[1]),
            ),
            reference_rdm1_spatial=None,
            solver_state_payload=None,
        )
        return PreparedQuantumReference(
            state=state,
            unitary=unitary,
            reference_irrep_label=reference_config.target_ground_state_irrep,
            diagnostics={
                "matrix_backend": backend,
                "parameter_count": parameter_count,
                "n_singles": n_singles,
                "n_doubles": n_doubles,
                "optimized_energy_hartree": best_energy,
                "full_space_energy_hartree": full_space_energy,
                "energy_difference_hartree": energy_difference,
                "trials": tuple(trial_diagnostics),
                "parameters_path": (
                    Path(parameters_path).name if parameters_path is not None else None
                ),
            },
        )


__all__ = ["VQEReferenceProvider"]
