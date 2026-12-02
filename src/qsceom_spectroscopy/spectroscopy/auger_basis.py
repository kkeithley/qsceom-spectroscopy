"""Minimal-basis projection helpers for Auger workflows."""

from __future__ import annotations

import numpy as np


def build_mbs_projection_matrix(
    mf,
    *,
    restrict_to: list[str] | None = None,
    target_orbitals: tuple[str, ...] = ("1s", "2s", "2px", "2py", "2pz"),
    active_mo_idx: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build MO → MBS (Minimal Basis Set) projection matrix."""
    mol = mf.mol
    S = mol.intor("int1e_ovlp")

    target_set = {lbl.lower() for lbl in target_orbitals}
    allowed_elems = None if restrict_to is None else {e.title() for e in restrict_to}

    mbs_idx = []
    for ia, (_, symb, nl, xyz) in enumerate(mol.sph_labels(fmt=None)):
        if allowed_elems and symb not in allowed_elems:
            continue
        ao_label = nl.lower() + xyz.strip()
        if ao_label in target_set:
            mbs_idx.append(ia)

    if not mbs_idx:
        raise RuntimeError("No AOs matched the selection.")

    mbs_idx = np.asarray(mbs_idx, dtype=int)

    T = S[np.ix_(mbs_idx, mbs_idx)]
    U = S[np.ix_(mbs_idx, range(S.shape[0]))]

    C = mf.mo_coeff
    D = np.linalg.solve(T, U @ C)

    if active_mo_idx is not None:
        C = C[:, active_mo_idx]
        D = D[:, active_mo_idx]

    return S, T, U, C, D, mbs_idx


def slice_mbs_by_element(
    mol,
    mbs_idx: np.ndarray,
    *,
    element: str = "O",
    atom_index: int | None = None,
) -> np.ndarray:
    """Extract MBS rows for one atom, rejecting ambiguous repeated elements."""

    labels = mol.sph_labels(fmt=None)
    normalized_element = str(element).title()
    matching_atoms = {
        int(labels[int(ao)][0])
        for ao in mbs_idx
        if labels[int(ao)][1] == normalized_element
    }
    if atom_index is None:
        if len(matching_atoms) != 1:
            raise ValueError(
                f"element {normalized_element!r} maps to {len(matching_atoms)} atoms; "
                "core_atom_index is required"
            )
        selected_atom = next(iter(matching_atoms))
    else:
        selected_atom = int(atom_index)
        if selected_atom not in matching_atoms:
            raise ValueError(
                f"core_atom_index={selected_atom} is not an {normalized_element} atom "
                "with matching MBS orbitals"
            )
    mask = [
        int(labels[int(ao)][0]) == selected_atom
        and labels[int(ao)][1] == normalized_element
        for ao in mbs_idx
    ]
    return np.flatnonzero(mask)


__all__ = ["build_mbs_projection_matrix", "slice_mbs_by_element"]
