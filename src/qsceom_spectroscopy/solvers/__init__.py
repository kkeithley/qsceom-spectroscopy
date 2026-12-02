"""Solver support and quantum-reference selection."""

from qsceom_spectroscopy.solvers.registry import (
    get_quantum_reference_provider,
)

__all__ = ["get_quantum_reference_provider"]
