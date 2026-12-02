"""Excitation generators used by the q-sc-EOM spectroscopy workflows.

Excitation format: ((annihilation_indices), (creation_indices))
- Annihilation: electrons removed from these orbitals
- Creation: electrons added to these orbitals
"""

from __future__ import annotations

from qsceom_spectroscopy.types import Excitation


def generate_ip_excitations(
    occupied: list[int],
    virtual: list[int],
    *,
    include_1h: bool = True,
    include_2h1p: bool = True,
) -> tuple[list[Excitation], list[Excitation]]:
    """Generate ionization potential (IP) operators for N -> N-1 transitions.

    IP excitations remove one electron:
    - 1h (single ionization): a_i -> ((i,), ())
    - 2h1p (shake-up): a^dag_a a_j a_i -> ((i, j), (a,))

    Parameters
    ----------
    occupied : List[int]
        List of occupied spin-orbital indices.
    virtual : List[int]
        List of virtual spin-orbital indices.
    include_1h : bool, optional
        Whether to include 1-hole excitations (default: True).
    include_2h1p : bool, optional
        Whether to include 2-hole-1-particle excitations (default: True).

    Returns
    -------
    ip_1h : List[Excitation]
        List of 1h excitations ((i,), ()).
    ip_2h1p : List[Excitation]
        List of 2h1p excitations ((i, j), (a,)).

    Examples
    --------
    >>> occupied = [0, 1]
    >>> virtual = [2, 3]
    >>> ip_1h, ip_2h1p = generate_ip_excitations(occupied, virtual)
    >>> ip_1h
    [((0,), ()), ((1,), ())]
    """
    ip_1h: list[Excitation] = []
    ip_2h1p: list[Excitation] = []

    if include_1h:
        # 1h: remove electron from occupied orbital i
        for i in occupied:
            ip_1h.append(((i,), ()))

    if include_2h1p:
        # 2h1p: remove electrons from i, j; add to virtual a
        for idx_i, i in enumerate(occupied):
            for j in occupied[idx_i + 1 :]:
                for a in virtual:
                    ip_2h1p.append(((i, j), (a,)))

    return ip_1h, ip_2h1p


def _get_spin(orbital: int) -> int:
    """Get spin of orbital: 0 for alpha (even), 1 for beta (odd)."""
    return orbital % 2


def _delta_sz(annihilation: tuple[int, ...], creation: tuple[int, ...]) -> float:
    """Calculate change in S_z for an excitation.

    S_z contribution: alpha = +1/2, beta = -1/2
    Delta S_z = sum(creation spins) - sum(annihilation spins)
    """
    sz_ann = sum(0.5 if _get_spin(i) == 0 else -0.5 for i in annihilation)
    sz_cre = sum(0.5 if _get_spin(a) == 0 else -0.5 for a in creation)
    return sz_cre - sz_ann


def generate_core_ee_excitations(
    core: list[int],
    occupied: list[int],
    virtual: list[int],
    *,
    include_singles: bool = True,
    include_doubles: bool = True,
) -> tuple[list[Excitation], list[Excitation]]:
    """Generate core electron excitation (EE) operators for N -> N transitions.

    Core EE excitations involve excitations from core orbitals, preserving
    the number of electrons. Only S_z = 0 excitations are generated (spin-conserving).

    - Singles (1p1h): a^dag_a a_c  -> ((c,), (a,)) where c is core orbital
    - Doubles (2p2h): combinations of core + valence excitations

    Parameters
    ----------
    core : List[int]
        List of core spin-orbital indices (interleaved: 0=alpha, 1=beta, ...).
    occupied : List[int]
        List of occupied valence spin-orbital indices.
    virtual : List[int]
        List of virtual spin-orbital indices.
    include_singles : bool, optional
        Whether to include single excitations (default: True).
    include_doubles : bool, optional
        Whether to include double excitations (default: True).

    Returns
    -------
    singles : List[Excitation]
        List of single excitations from core orbitals ((c,), (a,)).
    doubles : List[Excitation]
        List of double excitations involving core orbitals.

    Examples
    --------
    >>> core = [0, 1]
    >>> occupied = [2, 3]
    >>> virtual = [4, 5]
    >>> singles, doubles = generate_core_ee_excitations(core, occupied, virtual)
    >>> singles  # core -> virtual excitations (spin-conserving only)
    [((0,), (4,)), ((1,), (5,))]
    """
    singles: list[Excitation] = []
    doubles: list[Excitation] = []

    if include_singles:
        # Single excitations: core -> virtual (S_z = 0 only)
        for c in core:
            for a in virtual:
                if _get_spin(c) == _get_spin(a):
                    singles.append(((c,), (a,)))

    if include_doubles:
        # Double excitations involving core orbitals (S_z = 0 only)
        # Only core-valence -> virtual-virtual (c, i -> a, b)
        for c in core:
            for i in occupied:
                for idx_a, a in enumerate(virtual):
                    for b in virtual[idx_a + 1 :]:
                        exc = ((c, i), (a, b))
                        if abs(_delta_sz(exc[0], exc[1])) < 1e-6:
                            doubles.append(exc)

    return singles, doubles
