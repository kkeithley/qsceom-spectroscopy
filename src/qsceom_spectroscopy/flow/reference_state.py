"""Reference-state stage shared by all spectroscopy workflows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PreparedReferenceState:
    """Solver-normalized reference-state output."""

    solver_name: str
    reference_energy_hartree: float
    reference_active_spatial_orbital_count: int
    reference_active_electron_counts: tuple[int, int]
    reference_rdm1_spatial: np.ndarray | None
    solver_state_payload: Any


__all__ = ["PreparedReferenceState"]
