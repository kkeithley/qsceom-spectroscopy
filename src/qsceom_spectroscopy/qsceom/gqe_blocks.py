"""Reusable GQE ansatz and reference blocks for qSC-EOM workflows."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from qsceom_spectroscopy.utils.pauli import extend_pauli_string_with_core


@dataclass(frozen=True)
class GQEPauliRotation:
    """A canonical exp(+i angle P) layer; angle is in radians."""

    pauli: str
    angle: float


@dataclass(frozen=True)
class GQEAnsatz:
    """Optimized ansatz U that can be reused with different references."""

    rotations: tuple[GQEPauliRotation, ...]
    n_qubits: int
    best_energy: float | None = None

    @classmethod
    def from_gate_dicts(
        cls,
        gates: Sequence[dict[str, Any]],
        *,
        n_qubits: int,
        best_energy: float | None = None,
    ) -> GQEAnsatz:
        """Build an ansatz block from the JSON gate representation."""

        return cls(
            rotations=tuple(
                GQEPauliRotation(pauli=str(gate["pauli"]), angle=float(gate["coeff"]))
                for gate in gates
            ),
            n_qubits=n_qubits,
            best_energy=best_energy,
        )

    @property
    def pauli_strings(self) -> list[str]:
        """Return Pauli strings for kernel execution."""

        return [rotation.pauli for rotation in self.rotations]

    @property
    def angles(self) -> list[float]:
        """Return rotation angles for kernel execution."""

        return [rotation.angle for rotation in self.rotations]

    def extend_with_core_identities(self, n_core_qubits: int) -> GQEAnsatz:
        """Embed U into the full space by prefixing identity core qubits."""

        if n_core_qubits <= 0:
            return self

        return GQEAnsatz(
            rotations=tuple(
                GQEPauliRotation(
                    pauli=extend_pauli_string_with_core(
                        rotation.pauli,
                        n_core_qubits=n_core_qubits,
                    ),
                    angle=rotation.angle,
                )
                for rotation in self.rotations
            ),
            n_qubits=self.n_qubits + n_core_qubits,
            best_energy=self.best_energy,
        )


__all__ = [
    "GQEAnsatz",
    "GQEPauliRotation",
]
