"""
Full-CI utility functions.

Functions for computing core electron excitation (CVS-EE) and core ionization
excitation (CVS-IP) using PySCF FCI.
"""

from __future__ import annotations

import numpy as np
from pyscf import fci
from pyscf.fci import addons, cistring, direct_spin1

__all__ = [
    "corehole_fci",
    "corefilled_fci",
    "core_excitation_fci",
    "ip_fci",
    "compute_transition_rdm1",
    "compute_auger_rdm_fci",
    "filter_fci_roots_by_s2",
    "_make_corefilled_mask",
    "_make_corehole_mask",
    "_make_core_exc_mask",
]


def filter_fci_roots_by_s2(
    cisolver,
    energies,
    ci_vectors,
    *,
    spatial_orbital_count: int,
    electron_counts: tuple[int, int],
    target_s2: float,
    tolerance: float,
    state_label: str,
):
    """Return only FCI roots in the requested spin sector."""

    kept_energies: list[float] = []
    kept_vectors: list[object] = []
    for energy, ci_vector in zip(np.atleast_1d(np.asarray(energies, dtype=float)), ci_vectors):
        s2_value, _ = cisolver.spin_square(
            ci_vector,
            int(spatial_orbital_count),
            electron_counts,
        )
        if abs(float(s2_value) - float(target_s2)) < float(tolerance):
            kept_energies.append(float(energy))
            kept_vectors.append(ci_vector)
    if not kept_energies:
        raise ValueError(
            f"no {state_label} roots remain after S^2 filtering at target {target_s2}"
        )
    return np.asarray(kept_energies, dtype=float), tuple(kept_vectors)


# ────────────────────────────────────────────────────────────────
# Internal helpers
# ────────────────────────────────────────────────────────────────
def _gen_strings(norb: int, nocc: int) -> np.ndarray:
    """Generate FCI determinant strings."""
    return (
        cistring.make_strings(range(norb), nocc)
        if hasattr(cistring, "make_strings")
        else cistring.gen_strings4(norb, nocc)
    )


def _make_corehole_mask(norb: int, nelec: tuple[int, int], core_orb: int) -> np.ndarray:
    """
    CVS-IP: Mask selecting determinants with core orbital occupation (α+β) < 2 (has hole).
    """
    na, nb = nelec
    strsa, strsb = _gen_strings(norb, na), _gen_strings(norb, nb)
    occ_a = (strsa >> core_orb) & 1
    occ_b = (strsb >> core_orb) & 1
    return ((occ_a[:, None] + occ_b[None, :]) < 2).ravel().astype(float)


def _make_corefilled_mask(norb: int, nelec: tuple[int, int], core_orb: int) -> np.ndarray:
    """
    Mask selecting determinants with core orbital doubly occupied (α+β == 2).
    """
    na, nb = nelec
    strsa, strsb = _gen_strings(norb, na), _gen_strings(norb, nb)
    occ_a = (strsa >> core_orb) & 1
    occ_b = (strsb >> core_orb) & 1
    return ((occ_a[:, None] + occ_b[None, :]) == 2).ravel().astype(float)


def _make_core_exc_mask(norb: int, nelec: tuple[int, int], core_orb: int) -> np.ndarray:
    """
    CVS-EE: Mask selecting determinants with core orbital occupation (α+β) == 1 (core excited).
    """
    na, nb = nelec
    strsa, strsb = _gen_strings(norb, na), _gen_strings(norb, nb)
    occ_a = (strsa >> core_orb) & 1
    occ_b = (strsb >> core_orb) & 1
    return ((occ_a[:, None] + occ_b[None, :]) == 1).ravel().astype(float)


def reshape_ci(ci_vec: np.ndarray, norb: int, nelec: tuple[int, int]) -> np.ndarray:
    """Reshape flattened CI vector to (nstrsa, nstrsb).

    Raises
    ------
    ValueError
        If the CI size does not match the expected determinant space.
    """
    strsa = _gen_strings(norb, nelec[0])
    strsb = _gen_strings(norb, nelec[1])
    expected = len(strsa) * len(strsb)
    flat = np.asarray(ci_vec, dtype=float).reshape(-1)
    if flat.size != expected:
        raise ValueError(
            f"CI size {flat.size} incompatible with determinant space "
            f"{expected} for norb={norb}, nelec={nelec}"
        )
    return flat.reshape((len(strsa), len(strsb)))


def compute_transition_rdm1(
    ci_bra,
    ci_ket,
    norb: int,
    nelec: tuple[int, int],
) -> np.ndarray:
    """Spin-summed transition 1-RDM <bra| a_p^† a_q |ket>."""

    if not hasattr(direct_spin1, "trans_rdm1s"):
        raise RuntimeError("PySCF direct_spin1.trans_rdm1s not available")

    rdm = direct_spin1.trans_rdm1s(ci_bra, ci_ket, norb, nelec)
    if isinstance(rdm, (list, tuple)):
        if len(rdm) != 2:
            raise ValueError(
                f"direct_spin1.trans_rdm1s returned {len(rdm)} blocks; expected 2 or 1"
            )
        return rdm[0] + rdm[1]
    return rdm


# ────────────────────────────────────────────────────────────────
# Core-hole FCI (CVS-IP)
# ────────────────────────────────────────────────────────────────
def corehole_fci(
    cisolver,
    h1e,
    eri,
    nelec,
    core_orb,
    nroots=20,
    max_cycle=80,
    hole_spin: str = "alpha",
):
    """
    Solve core-hole states in CVS-IP space using Davidson method.

    Parameters
    ----------
    cisolver : pyscf.fci.FCI
        FCI solver object.
    h1e : ndarray
        One-electron integrals in MO basis.
    eri : ndarray
        Two-electron integrals in MO basis.
    nelec : tuple[int, int]
        Number of electrons (nalpha, nbeta).
    core_orb : int
        Index of core orbital.
    nroots : int
        Number of roots to compute.
    max_cycle : int
        Maximum Davidson iterations.
    hole_spin : {"alpha", "beta"}
        Spin channel for the core hole sector.

    Returns
    -------
    e : ndarray
        Eigenvalues.
    ci : list
        CI vectors.
    """
    norb = cisolver.norb = int(h1e.shape[0])
    na, nb = nelec
    hole_spin_l = str(hole_spin).strip().lower()
    if hole_spin_l == "alpha":
        nelec_ip = (na - 1, nb)
    elif hole_spin_l == "beta":
        nelec_ip = (na, nb - 1)
    else:
        raise ValueError(f"Invalid hole_spin='{hole_spin}'. Expected 'alpha' or 'beta'.")
    if nelec_ip[0] < 0 or nelec_ip[1] < 0:
        raise ValueError(f"Invalid IP electron count {nelec_ip} from nelec={nelec}")
    cisolver.nelec = nelec_ip
    h2e = cisolver.absorb_h1e(h1e, eri, norb, nelec_ip, 0.5)
    link = cisolver.gen_linkstr(norb, nelec_ip)

    mask = _make_corehole_mask(norb, nelec_ip, core_orb)

    def project(vector):
        return vector * mask

    def hop(c):
        c = project(c.copy())
        hc = cisolver.contract_2e(h2e, c, norb, nelec_ip, link).ravel()
        return project(hc)

    hdiag = cisolver.make_hdiag(h1e, eri, norb, nelec_ip)
    pre_raw = cisolver.make_precond(hdiag)

    def pre(r, e0, x0):
        return project(pre_raw(project(r.copy()), e0, project(x0.copy())))

    support = np.nonzero(mask)[0].tolist()
    if not support:
        raise ValueError(
            "CVS-IP projector zeroes all determinants; "
            f"core_orb={core_orb}, nelec={nelec}, norb={norb}"
        )
    x0_list = []
    for idx in support[: max(1, min(len(support), nroots))]:
        vec = np.zeros_like(mask)
        vec[idx] = 1.0
        x0_list.append(vec)

    x0_seq = list(x0_list)
    e, ci = cisolver.eig(hop, x0_seq, pre, max_cycle=max_cycle, nroots=nroots, lindep=1e-14)
    e_arr = np.atleast_1d(np.asarray(e, dtype=float))
    ci_list = []
    if isinstance(ci, np.ndarray):
        if ci.ndim == 1:
            ci_list = [ci]
        elif ci.ndim == 2:
            ci_list = [ci[i].reshape(ci.shape[1]) for i in range(ci.shape[0])]
        else:
            raise ValueError(f"Unexpected CI array shape {ci.shape} from CVS-IP eigensolver")
    else:
        ci_list = list(ci)

    # Reshape CI vectors to (nstrsa, nstrsb) for downstream tensor ops
    nstrsa = _gen_strings(norb, nelec_ip[0]).shape[0]
    nstrsb = _gen_strings(norb, nelec_ip[1]).shape[0]
    dim_expected = nstrsa * nstrsb
    reshaped = []
    for idx, ci_vec in enumerate(ci_list):
        flat = np.asarray(ci_vec, dtype=float).reshape(-1)
        if flat.size != dim_expected:
            raise ValueError(
                f"CVS-IP CI[{idx}] size {flat.size} incompatible with determinant "
                f"dimension {dim_expected} for norb={norb}, nelec={nelec_ip}"
            )
        reshaped.append(flat.reshape((nstrsa, nstrsb)))
    return e_arr, reshaped


def corefilled_fci(
    cisolver,
    h1e,
    eri,
    nelec: tuple[int, int],
    core_orb: int,
    nroots: int = 20,
    max_cycle: int = 80,
):
    """Directly diagonalize the core-filled CASCI determinant subspace.

    The returned CI vectors remain embedded in the full orbital determinant
    representation so downstream Dyson-matrix evaluation needs no lifting or
    post-diagonalization projection.
    """

    norb = cisolver.norb = int(h1e.shape[0])
    na, nb = (int(nelec[0]), int(nelec[1]))
    if na < 1 or nb < 1:
        raise ValueError(
            "A doubly occupied core requires at least one alpha and one beta "
            f"electron; got nelec={nelec}"
        )
    if core_orb < 0 or core_orb >= norb:
        raise ValueError(f"core_orb={core_orb} outside orbital range 0..{norb - 1}")

    nelec_pair = (na, nb)
    cisolver.nelec = nelec_pair
    h2e = cisolver.absorb_h1e(h1e, eri, norb, nelec_pair, 0.5)
    link = cisolver.gen_linkstr(norb, nelec_pair)
    mask = _make_corefilled_mask(norb, nelec_pair, core_orb)

    def project(vector):
        return np.asarray(vector).reshape(-1) * mask

    def hop(ci_vector):
        projected = project(np.asarray(ci_vector).copy())
        contracted = cisolver.contract_2e(
            h2e, projected, norb, nelec_pair, link
        ).ravel()
        return project(contracted)

    hdiag = cisolver.make_hdiag(h1e, eri, norb, nelec_pair)
    precondition_raw = cisolver.make_precond(hdiag)

    def precondition(residual, energy, trial):
        return project(
            precondition_raw(
                project(np.asarray(residual).copy()),
                energy,
                project(np.asarray(trial).copy()),
            )
        )

    support = np.flatnonzero(mask).tolist()
    if not support:
        raise ValueError(
            "Core-filled restriction removes all determinants; "
            f"core_orb={core_orb}, nelec={nelec_pair}, norb={norb}"
        )
    requested_roots = max(1, min(int(nroots), len(support)))
    guesses = []
    for determinant_index in support[:requested_roots]:
        vector = np.zeros_like(mask)
        vector[determinant_index] = 1.0
        guesses.append(vector)

    energies, ci_vectors = cisolver.eig(
        hop,
        guesses,
        precondition,
        max_cycle=int(max_cycle),
        nroots=requested_roots,
        lindep=1.0e-14,
    )
    energy_array = np.atleast_1d(np.asarray(energies, dtype=float))
    if isinstance(ci_vectors, np.ndarray):
        if ci_vectors.ndim == 1:
            ci_candidates = [ci_vectors]
        elif ci_vectors.ndim == 2:
            ci_candidates = [ci_vectors[index] for index in range(ci_vectors.shape[0])]
        else:
            raise ValueError(
                f"Unexpected CI array shape {ci_vectors.shape} from core-filled eigensolver"
            )
    else:
        ci_candidates = list(ci_vectors)

    reshaped = []
    for index, ci_vector in enumerate(ci_candidates):
        flat = project(ci_vector)
        norm = float(np.linalg.norm(flat))
        if norm <= 1.0e-12:
            raise RuntimeError(
                f"Core-filled CI state {index} has vanishing norm {norm:.3e}"
            )
        flat /= norm
        reshaped.append(reshape_ci(flat, norb, nelec_pair))
    return energy_array, reshaped


# ────────────────────────────────────────────────────────────────
# Neutral core excitation FCI (CVS-EE)
# ────────────────────────────────────────────────────────────────
def core_excitation_fci(cisolver, h1e, eri, nelec, core_orb, nroots=20, max_cycle=120):
    """
    Solve neutral core excited states in CVS-EE space using Davidson method.

    Parameters
    ----------
    cisolver : pyscf.fci.FCI
        FCI solver object.
    h1e : ndarray
        One-electron integrals in MO basis.
    eri : ndarray
        Two-electron integrals in MO basis.
    nelec : tuple[int, int]
        Number of electrons (nalpha, nbeta).
    core_orb : int
        Index of core orbital.
    nroots : int
        Number of roots to compute.
    max_cycle : int
        Maximum Davidson iterations.

    Returns
    -------
    e : ndarray
        Eigenvalues.
    ci : list
        CI vectors.
    """
    norb = cisolver.norb = int(h1e.shape[0])
    cisolver.nelec = nelec
    h2e = cisolver.absorb_h1e(h1e, eri, norb, nelec, 0.5)
    link = cisolver.gen_linkstr(norb, nelec)

    mask = _make_core_exc_mask(norb, nelec, core_orb)

    def project(vector):
        return vector * mask

    def hop(c):
        c = project(c.copy())
        hc = cisolver.contract_2e(h2e, c, norb, nelec, link).ravel()
        return project(hc)

    hdiag = cisolver.make_hdiag(h1e, eri, norb, nelec)
    pre_raw = cisolver.make_precond(hdiag)

    def pre(r, e0, x0):
        return project(pre_raw(project(r.copy()), e0, project(x0.copy())))

    support = np.nonzero(mask)[0].tolist()
    if not support:
        raise ValueError(
            "CVS-EE projector zeroes all determinants; "
            f"core_orb={core_orb}, nelec={nelec}, norb={norb}"
        )
    x0_list = []
    for idx in support[: max(1, min(len(support), nroots))]:
        vec = np.zeros_like(mask)
        vec[idx] = 1.0
        x0_list.append(vec)

    x0_seq = list(x0_list)
    e, ci = cisolver.eig(hop, x0_seq, pre, max_cycle=max_cycle, nroots=nroots, lindep=1e-14)
    e_arr = np.atleast_1d(np.asarray(e, dtype=float))
    ci_list = []
    if isinstance(ci, np.ndarray):
        if ci.ndim == 1:
            ci_list = [ci]
        elif ci.ndim == 2:
            ci_list = [ci[i].reshape(ci.shape[1]) for i in range(ci.shape[0])]
        else:
            raise ValueError(f"Unexpected CI array shape {ci.shape} from CVS-EE eigensolver")
    else:
        ci_list = list(ci)
    return e_arr, ci_list


# ────────────────────────────────────────────────────────────────
# Single ionization FCI (standard IP)
# ────────────────────────────────────────────────────────────────
def ip_fci(
    h1e,
    eri,
    norb,
    nelec,
    cisolver=None,
    nroots=50,
    s2_target=0.75,
    s2_tol=0.1,
):
    """
    Compute single ionization states using standard FCI, filtering by S^2.

    Parameters
    ----------
    h1e : ndarray
        One-electron integrals.
    eri : ndarray
        Two-electron integrals.
    norb : int
        Number of orbitals.
    nelec : tuple[int, int]
        Number of active electrons for neutral (nalpha, nbeta).
    cisolver : pyscf.fci.FCI, optional
        FCI solver object.
    nroots : int
        Number of roots to compute.
    s2_target : float
        Target <S^2> value for filtering.
    s2_tol : float
        Tolerance for S^2 filtering.

    Returns
    -------
    e_ip : list[float]
        Filtered ionization energies.
    ci_ip : list
        CI vectors for filtered states.
    """
    na, nb = nelec
    nalpha = na
    nbeta = nb - 1  # Remove one β electron

    if cisolver is None:
        cisolver = fci.direct_spin1.FCI()

    e_all_raw, ci_all_raw = cisolver.kernel(h1e, eri, norb, (nalpha, nbeta), nroots=nroots)
    e_all = np.atleast_1d(np.asarray(e_all_raw, dtype=float))
    if isinstance(ci_all_raw, np.ndarray):
        ci_all = [ci_all_raw]
    else:
        ci_all = list(ci_all_raw)

    e_ip, ci_ip = [], []
    for e, ci in zip(e_all, ci_all):
        s2, _ = cisolver.spin_square(ci, norb, (nalpha, nbeta))
        if abs(s2 - s2_target) < s2_tol:
            e_ip.append(e)
            ci_ip.append(ci)
    return e_ip, ci_ip


def compute_auger_rdm_fci(
    ci_ip,
    ci_dip_list,
    norb,
    neleca,
    nelecb,
    core_idx=0,
):
    """
    Compute Auger RDM Γ_pq for FCI wavefunctions.

    Γ_pq = <DIP| a†_core a_p a_q |IP>

    Uses the SDA channel:
    - "sda": (aaa + bba) = a^†_{core,alpha} a_{p,alpha} a_{q,alpha}
             + a^†_{core,beta} a_{p,beta} a_{q,alpha}
    """
    gamma_list = []
    # SDA corresponds to q=-1/2 channel (AAA + BBA) with beta-hole IP sector.
    nelec_ip = (neleca, nelecb - 1)

    for ci_dip in ci_dip_list:
        gamma = np.zeros((norb, norb), dtype=float)

        for p in range(norb):
            for q in range(norb):
                # AAA term
                c1_aaa = addons.des_a(ci_ip, norb, nelec_ip, p)
                c2_aaa = addons.des_a(c1_aaa, norb, (neleca - 1, nelecb - 1), q)
                c3_aaa = addons.cre_a(c2_aaa, norb, (neleca - 2, nelecb - 1), core_idx)

                # BBA term
                c1_bba = addons.des_b(ci_ip, norb, nelec_ip, p)
                c2_bba = addons.des_a(c1_bba, norb, (neleca, nelecb - 2), q)
                c3_bba = addons.cre_b(c2_bba, norb, (neleca - 1, nelecb - 2), core_idx)

                amp = np.vdot(c3_aaa.ravel(), ci_dip.ravel()) + np.vdot(
                    c3_bba.ravel(), ci_dip.ravel()
                )
                gamma[p, q] = float(np.real(amp))

        gamma_list.append(gamma)

    return gamma_list
