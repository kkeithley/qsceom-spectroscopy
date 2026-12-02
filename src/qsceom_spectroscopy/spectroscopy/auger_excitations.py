"""Spin and excitation generators for Auger calculations."""

from __future__ import annotations

from ..types import Excitation


def compute_delta_mz(excitation: Excitation, ordering: str = "interleaved") -> float:
    """Compute the M_z change from an excitation operator."""
    holes, parts = excitation
    delta_mz = 0.0
    for h in holes:
        delta_mz += 0.5 if h % 2 == 1 else -0.5
    for p in parts:
        delta_mz += -0.5 if p % 2 == 1 else 0.5
    return delta_mz


def filter_by_mz(
    excitations: list[Excitation],
    target_delta_mz: float,
    ordering: str = "interleaved",
) -> list[Excitation]:
    """Filter excitations by M_z change."""
    return [
        exc for exc in excitations if abs(compute_delta_mz(exc, ordering) - target_delta_mz) < 1e-6
    ]


def get_excitation_ms(excitation: Excitation) -> float:
    """Compute the M_s change from an excitation."""
    holes, particles = excitation
    delta_ms = 0.0
    for h in holes:
        delta_ms -= 0.5 if h % 2 == 0 else -0.5  # α removal: -1/2, β removal: +1/2
    for p in particles:
        delta_ms += 0.5 if p % 2 == 0 else -0.5  # α addition: +1/2, β addition: -1/2
    return delta_ms


def generate_core_ip_excitations(
    core_spin_orbitals: list[int],
    occupied_valence: list[int],
    virtual_spin_orbitals: list[int],
    *,
    include_1h: bool = True,
    include_2h1p: bool = True,
    mz_filter: float | None = None,
) -> tuple[list[Excitation], list[Excitation]]:
    """Generate core ionization (IP) excitations."""
    ip_1h: list[Excitation] = []
    ip_2h1p: list[Excitation] = []

    if include_1h:
        for c in core_spin_orbitals:
            ip_1h.append(((c,), ()))

    if include_2h1p:
        for c in core_spin_orbitals:
            for j in occupied_valence:
                for v in virtual_spin_orbitals:
                    ip_2h1p.append(((c, j), (v,)))

    if mz_filter is not None:
        ip_1h = filter_by_mz(ip_1h, mz_filter)
        ip_2h1p = filter_by_mz(ip_2h1p, mz_filter)

    return ip_1h, ip_2h1p


def generate_valence_dip_excitations(
    occupied_valence: list[int],
    virtual: list[int],
    *,
    include_2h: bool = True,
    include_3h1p: bool = True,
    ms_filter: float | None = None,
) -> tuple[list[Excitation], list[Excitation]]:
    """Generate valence double ionization (DIP) excitations."""
    dip_2h: list[Excitation] = []
    dip_3h1p: list[Excitation] = []

    if include_2h:
        for idx_p, p in enumerate(occupied_valence):
            for q in occupied_valence[idx_p + 1 :]:
                exc = ((p, q), ())
                if ms_filter is None or abs(get_excitation_ms(exc) - ms_filter) < 1e-6:
                    dip_2h.append(exc)

    if include_3h1p:
        for idx_p, p in enumerate(occupied_valence):
            for idx_q, q in enumerate(occupied_valence[idx_p + 1 :], start=idx_p + 1):
                for s in occupied_valence[idx_q + 1 :]:
                    for r in virtual:
                        exc = ((p, q, s), (r,))
                        if ms_filter is None or abs(get_excitation_ms(exc) - ms_filter) < 1e-6:
                            dip_3h1p.append(exc)

    return dip_2h, dip_3h1p


__all__ = [
    "compute_delta_mz",
    "filter_by_mz",
    "get_excitation_ms",
    "generate_core_ip_excitations",
    "generate_valence_dip_excitations",
]
