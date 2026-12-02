"""Shared type aliases and constants used across qsceom-spectroscopy."""

from __future__ import annotations

# Excitation operator in ((holes), (particles)) spin-orbital format
Excitation = tuple[tuple[int, ...], tuple[int, ...]]

# Unit conversion
HARTREE_TO_EV = 27.211386245988

__all__ = ["Excitation", "HARTREE_TO_EV"]
