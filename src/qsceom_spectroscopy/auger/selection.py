"""Shared initial-state selection for Auger workflows."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from qsceom_spectroscopy.run_config import AugerTaskConfig, RunConfig


def resolve_selected_initial_state(
    config: RunConfig,
    energies_by_irrep: Mapping[str, np.ndarray],
) -> tuple[str, int, np.ndarray]:
    """Resolve the configured Auger initial irrep/root against available energies."""

    task = config.task
    if not isinstance(task, AugerTaskConfig):
        raise TypeError("auger initial-state selection requires AugerTaskConfig")

    selector = task.eom.selected_initial_state
    irrep = selector.irrep
    if irrep not in energies_by_irrep:
        available = ", ".join(sorted(energies_by_irrep))
        raise ValueError(
            f"task.eom.selected_initial_state.irrep={irrep!r} is unavailable; "
            f"available irreps: {available}"
        )

    energies = np.asarray(energies_by_irrep[irrep], dtype=float)
    root = int(selector.root)
    if root < 0 or root >= len(energies):
        raise ValueError(
            "task.eom.selected_initial_state.root is outside the available core-ionized state range"
        )
    return irrep, root, energies


__all__ = ["resolve_selected_initial_state"]
