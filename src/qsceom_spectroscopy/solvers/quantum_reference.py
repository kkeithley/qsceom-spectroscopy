"""Typed reference-state boundary shared by quantum solvers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol

import numpy as np

from qsceom_spectroscopy.errors import InputValidationError
from qsceom_spectroscopy.flow.reference_state import PreparedReferenceState

if TYPE_CHECKING:
    from qsceom_spectroscopy.flow.molecule_setup import MoleculeSetup
    from qsceom_spectroscopy.flow.orbital_space import OrbitalSpace
    from qsceom_spectroscopy.qsceom.reference_unitary import ReferenceUnitary
    from qsceom_spectroscopy.run_config import ReferenceStateConfig, RunConfig
    from qsceom_spectroscopy.solvers.quantum_hamiltonians import QuantumHamiltonians


@dataclass(frozen=True)
class PreparedQuantumReference:
    """A solver-independent quantum reference for downstream q-sc-EOM.

    ``state`` contains only the workflow-facing reference metadata.  The
    executable circuit abstraction is carried explicitly by ``unitary`` and
    ``reference_irrep_label`` records the symmetry sector prepared by that
    unitary; legacy pipeline instances never cross this boundary.
    """

    state: PreparedReferenceState
    unitary: ReferenceUnitary
    reference_irrep_label: str | None = None
    diagnostics: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.state.solver_state_payload is not None:
            raise ValueError("PreparedQuantumReference.state must not contain a solver payload")
        if not np.isfinite(float(self.state.reference_energy_hartree)):
            raise ValueError("reference_energy_hartree must be finite")
        if self.reference_irrep_label is not None:
            normalized_irrep = str(self.reference_irrep_label).strip()
            if not normalized_irrep:
                raise ValueError("reference_irrep_label must not be empty")
            object.__setattr__(self, "reference_irrep_label", normalized_irrep)
        object.__setattr__(
            self,
            "diagnostics",
            MappingProxyType(dict(self.diagnostics)),
        )

    @property
    def reference_energy_hartree(self) -> float:
        """Return the prepared reference energy in Hartree."""

        return float(self.state.reference_energy_hartree)


class QuantumReferenceProvider(Protocol):
    """Prepare the only solver-specific input needed by q-sc-EOM."""

    solver_name: str

    def prepare(
        self,
        *,
        molecule_setup: MoleculeSetup,
        orbital_space: OrbitalSpace,
        hamiltonians: QuantumHamiltonians,
        config: RunConfig,
    ) -> PreparedQuantumReference:
        """Prepare a solver-specific unitary in the shared full-space schema."""

        ...


def configure_cudaq_target(reference_config: ReferenceStateConfig) -> None:
    """Configure CUDA-Q without importing it during package discovery."""

    import cudaq

    if reference_config.cudaq_option:
        cudaq.set_target(
            reference_config.cudaq_target,
            option=reference_config.cudaq_option,
        )
    else:
        cudaq.set_target(reference_config.cudaq_target)


def resolve_matrix_backend(
    reference_config: ReferenceStateConfig,
    *,
    qubit_count: int,
) -> str:
    """Resolve ``auto`` to a backend supported by the configured target."""

    requested = str(reference_config.matrix_backend).strip().lower()
    if requested not in {"auto", "observe", "statevector"}:
        raise InputValidationError("matrix_backend must be one of: auto, observe, statevector")
    if requested == "observe":
        return "observe"

    target = str(reference_config.cudaq_target)
    statevector_supported = target in {"nvidia", "qpp-cpu"}
    within_limit = int(qubit_count) <= int(reference_config.statevector_max_qubits)
    if requested == "statevector" and not statevector_supported:
        raise InputValidationError(
            f"matrix_backend=statevector is unsupported for CUDA-Q target {target!r}"
        )
    if requested == "statevector" and not within_limit:
        raise InputValidationError(
            "matrix_backend=statevector requires qubit_count <= "
            f"{reference_config.statevector_max_qubits}, got {qubit_count}"
        )
    return "statevector" if statevector_supported and within_limit else "observe"


__all__ = [
    "PreparedQuantumReference",
    "QuantumReferenceProvider",
    "configure_cudaq_target",
    "resolve_matrix_backend",
]
