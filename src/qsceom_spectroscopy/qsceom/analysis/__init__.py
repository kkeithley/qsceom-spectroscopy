"""Spin and exact-sector analysis primitives used by q-sc-EOM."""

from qsceom_spectroscopy.qsceom.analysis.fci_statevector import (
    determinant_irrep_weights,
    pyscf_ci_to_interleaved_jw_statevector,
)
from qsceom_spectroscopy.qsceom.analysis.sector_projection import (
    SectorQuantumNumbers,
    SectorStateDiagnostics,
    diagnose_state_sectors,
    interleaved_sector_quantum_numbers,
    project_state_columns,
    sector_mask,
)
from qsceom_spectroscopy.qsceom.analysis.spin_analysis import build_s2_operator

__all__ = [
    "SectorQuantumNumbers",
    "SectorStateDiagnostics",
    "build_s2_operator",
    "determinant_irrep_weights",
    "diagnose_state_sectors",
    "interleaved_sector_quantum_numbers",
    "project_state_columns",
    "pyscf_ci_to_interleaved_jw_statevector",
    "sector_mask",
]
