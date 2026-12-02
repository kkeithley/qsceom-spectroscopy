"""Select a quantum-reference provider."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from qsceom_spectroscopy.solvers.quantum_reference import QuantumReferenceProvider


def get_quantum_reference_provider(solver: str) -> QuantumReferenceProvider:
    """Return the solver-specific reference preparer for a quantum workflow."""

    normalized_solver = str(solver).strip().lower()
    if normalized_solver == "vqe":
        from qsceom_spectroscopy.solvers.vqe_reference import VQEReferenceProvider

        return VQEReferenceProvider()
    if normalized_solver == "gqe":
        from qsceom_spectroscopy.solvers.gqe_reference import GQEReferenceProvider

        return GQEReferenceProvider()
    raise KeyError(f"unsupported quantum reference solver: {normalized_solver}")


__all__ = ["get_quantum_reference_provider"]
