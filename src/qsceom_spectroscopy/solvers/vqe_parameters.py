"""Validation helpers for saved UCCSD parameters."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from qsceom_spectroscopy.errors import InputValidationError

_REUSE_REQUIRED_METADATA = (
    "n_singles",
    "n_doubles",
    "singles_flat",
    "doubles_flat",
    "qubit_count_frozen",
    "E_vqe",
)


def validate_saved_uccsd_parameters(
    parameter_data: Mapping[str, Any],
    *,
    parameter_count: int,
    n_singles: int,
    n_doubles: int,
    singles_flat: Sequence[int],
    doubles_flat: Sequence[int],
    qubit_count_frozen: int,
    electron_count_frozen: int,
    frozen_spatial_orbitals: Sequence[int],
    require_reuse_metadata: bool,
) -> tuple[np.ndarray, float | None]:
    """Validate saved parameters against the current frozen-space ansatz."""

    if not isinstance(parameter_data, Mapping):
        raise InputValidationError("Saved VQE parameter data must be a JSON object")
    if "theta_opt" not in parameter_data:
        raise InputValidationError("Saved VQE parameter data is missing theta_opt")

    try:
        theta = np.asarray(parameter_data["theta_opt"], dtype=float)
    except (TypeError, ValueError) as exc:
        raise InputValidationError("Saved theta_opt must contain real numbers") from exc

    if theta.shape != (int(parameter_count),):
        raise InputValidationError(
            "Saved theta length does not match the current UCCSD ansatz: "
            f"saved={theta.size}, current={parameter_count}"
        )
    if not np.all(np.isfinite(theta)):
        raise InputValidationError("Saved theta_opt contains a non-finite value")

    if require_reuse_metadata:
        missing = [key for key in _REUSE_REQUIRED_METADATA if key not in parameter_data]
        if missing:
            raise InputValidationError(
                "Reusing optimized VQE parameters requires saved metadata: " + ", ".join(missing)
            )

    scalar_metadata = {
        "n_singles": int(n_singles),
        "n_doubles": int(n_doubles),
        "qubit_count_frozen": int(qubit_count_frozen),
        "electron_count_frozen": int(electron_count_frozen),
    }
    for key, current_value in scalar_metadata.items():
        if key not in parameter_data:
            continue
        try:
            saved_value = int(parameter_data[key])
        except (TypeError, ValueError) as exc:
            raise InputValidationError(
                f"Saved VQE parameter metadata {key} must be an integer"
            ) from exc
        if saved_value != current_value:
            raise InputValidationError(
                f"Saved VQE parameter metadata mismatch for {key}: "
                f"saved={saved_value}, current={current_value}"
            )

    sequence_metadata = {
        "singles_flat": tuple(int(value) for value in singles_flat),
        "doubles_flat": tuple(int(value) for value in doubles_flat),
        "frozen_spatial_orbitals": tuple(int(value) for value in frozen_spatial_orbitals),
    }
    for key, current_value in sequence_metadata.items():
        if key not in parameter_data:
            continue
        try:
            saved_value = tuple(int(value) for value in parameter_data[key])
        except (TypeError, ValueError) as exc:
            raise InputValidationError(
                f"Saved VQE parameter metadata {key} must be an integer list"
            ) from exc
        if saved_value != current_value:
            raise InputValidationError(f"Saved VQE parameter metadata mismatch for {key}")

    saved_energy = None
    if "E_vqe" in parameter_data:
        try:
            saved_energy = float(parameter_data["E_vqe"])
        except (TypeError, ValueError) as exc:
            raise InputValidationError("Saved E_vqe must be a real number") from exc
        if not np.isfinite(saved_energy):
            raise InputValidationError("Saved E_vqe must be finite")

    return theta, saved_energy


def verify_reused_vqe_energy(
    *,
    saved_energy: float | None,
    evaluated_energy: float,
    tolerance_hartree: float,
) -> None:
    """Reject a reused parameter vector if its current energy has changed."""

    if saved_energy is None:
        raise InputValidationError("Reusing optimized VQE parameters requires saved E_vqe")
    if not np.isfinite(evaluated_energy):
        raise InputValidationError("Reused VQE parameters produced a non-finite energy")
    if tolerance_hartree <= 0:
        raise InputValidationError("VQE energy verification tolerance must be positive")

    difference = abs(float(evaluated_energy) - float(saved_energy))
    if difference > tolerance_hartree:
        raise InputValidationError(
            "Saved VQE parameters are incompatible with the current Hamiltonian: "
            f"saved E={saved_energy:.12f} Ha, evaluated E={evaluated_energy:.12f} Ha, "
            f"|difference|={difference:.3e} Ha > {tolerance_hartree:.3e} Ha"
        )


__all__ = ["validate_saved_uccsd_parameters", "verify_reused_vqe_energy"]
