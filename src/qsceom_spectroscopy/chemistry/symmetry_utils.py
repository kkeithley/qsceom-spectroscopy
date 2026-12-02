"""Utility helpers for symmetry-aware excitations and Hamiltonians."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence

from pyscf import gto, scf, symm
from pyscf.lib.exceptions import BasisNotFoundError

from qsceom_spectroscopy.types import Excitation


def _resolve_basis(
    geometry: Sequence[tuple[str, tuple[float, float, float]]],
    basis,
):
    """Return a basis spec compatible with ``gto.M``.

    If ``basis`` is a string referring to a named set (e.g. ``"sto-3g"``) and
    PySCF's bundled tables lack an entry for one of the elements in
    ``geometry``, fall back to ``basis_set_exchange`` for those elements only.
    Returns either the original basis string (if all elements are supported)
    or a per-element ``dict`` suitable for ``gto.M(basis=...)``.
    """
    if not isinstance(basis, str):
        return basis
    symbols = tuple({str(atom[0]) for atom in geometry})
    missing: list[str] = []
    for symb in symbols:
        try:
            gto.basis.load(basis, symb)
        except BasisNotFoundError:
            missing.append(symb)
    if not missing:
        return basis
    try:
        import basis_set_exchange as bse
    except ImportError as exc:
        raise BasisNotFoundError(
            f"Basis '{basis}' missing PySCF entries for {missing}. "
            "Install 'basis-set-exchange' to enable automatic fallback."
        ) from exc
    resolved: dict = {}
    for symb in symbols:
        if symb in missing:
            try:
                z = gto.charge(symb)
            except Exception:
                z = gto.mole.charge(symb)
            nw_text = bse.get_basis(basis, elements=[int(z)], fmt="nwchem")
            resolved[symb] = gto.basis.parse(nw_text)
        else:
            resolved[symb] = basis
    return resolved


def build_symmetry_molecule(
    geometry: list[tuple[str, tuple[float, float, float]]],
    basis: str,
    *,
    charge: int = 0,
    multiplicity: int = 1,
    unit: str = "Angstrom",
    symmetry: bool = True,
):
    """Build a symmetry-enabled PySCF molecule and run RHF.

    Returns (mol_symm, mf_symm).
    """
    resolved_basis = _resolve_basis(geometry, basis)
    mol_symm = gto.M(
        atom=geometry,
        basis=resolved_basis,
        charge=charge,
        spin=multiplicity - 1,
        symmetry=symmetry,
        unit=unit,
    )
    mf_symm = scf.RHF(mol_symm).run()
    return mol_symm, mf_symm


def get_irrep_labels(mol_symm, mf_symm) -> list[str]:
    """Return MO irrep labels (e.g., A1, B2) from symmetry-enabled PySCF objects."""
    irrep_ids = symm.label_orb_symm(
        mol_symm, mol_symm.irrep_id, mol_symm.symm_orb, mf_symm.mo_coeff
    )
    id_to_name = {id_: name for id_, name in zip(mol_symm.irrep_id, mol_symm.irrep_name)}
    return [id_to_name[i] for i in irrep_ids]


def _sym2id(group: str, label: str) -> int:
    g = group[0].upper() + group[1:].lower()
    if g == "So3":
        return symm.basis.so3_irrep_symb2id(label)
    if g in ("Dooh", "Coov"):
        return symm.basis.linearmole_irrep_symb2id(g, label)
    if g == "D2h":
        alias = {"A1g": "Ag", "A1u": "Au"}
        label = alias.get(label, label)
    return symm.param.IRREP_ID_TABLE[g][label]


def _id2sym(group: str, irid: int) -> str:
    g = group[0].upper() + group[1:].lower()
    if g == "So3":
        return symm.basis.so3_irrep_id2symb(irid)
    if g in ("Dooh", "Coov"):
        return symm.basis.linearmole_irrep_id2symb(g, irid)
    return symm.param.CHARACTER_TABLE[g][irid % 10][0]


def irrep_name_from_id(group: str, irrep_id: int) -> str:
    """Return an irrep label even when that irrep is absent from the MO list."""

    return _id2sym(group, int(irrep_id))


def multiply_irrep_labels(group: str, left: str, right: str) -> str:
    """Return the direct product of two real one-dimensional irreps."""

    product_id = _sym2id(group, left) ^ _sym2id(group, right)
    return _id2sym(group, product_id)


def classify_excitations(
    excitations: Iterable[Excitation],
    orb_irreps_spatial: Sequence[str | int],
    group: str,
    *,
    spin_orbitals: bool = True,
    ordering: str = "interleaved",
) -> dict[str, list[Excitation]]:
    """Bucket excitations by irreps.

    ordering: "interleaved" matches alpha/beta ordering used by cudaq.kernels.uccsd.
    """
    ordering = ordering.lower()
    if ordering not in ("block", "interleaved"):
        raise ValueError('ordering must be "block" or "interleaved"')

    if spin_orbitals:
        if ordering == "block":
            orb_irreps = list(orb_irreps_spatial) * 2
        else:
            tmp: list[str | int] = []
            for ir in orb_irreps_spatial:
                tmp.extend([ir, ir])
            orb_irreps = tmp
    else:
        orb_irreps = list(orb_irreps_spatial)

    orb_id = [(_sym2id(group, ir) if not isinstance(ir, int) else ir) for ir in orb_irreps]

    buckets: dict[str, list[Excitation]] = defaultdict(list)
    for holes, parts in excitations:
        ids = [orb_id[i] for i in holes] + [orb_id[a] for a in parts]
        irid = 0
        for x in ids:
            irid ^= x
        buckets[_id2sym(group, irid)].append((holes, parts))
    return buckets


def split_excitations_by_irrep(
    excitations: Iterable[Excitation],
    irrep_labels: Sequence[str | int],
    *,
    group: str = "C2v",
    ordering: str = "interleaved",
):
    """Return buckets for provided excitations and labels."""
    return classify_excitations(
        excitations,
        irrep_labels,
        group,
        spin_orbitals=True,
        ordering=ordering,
    )


def filter_irrep_excitations(
    buckets: dict[str, list[Excitation]],
    irrep: str,
):
    """Return single and double excitation index tuples for a specific irrep."""
    irrep_excitations = buckets.get(irrep, [])
    singles = [(h[0], p[0]) for (h, p) in irrep_excitations if len(h) == 1]
    doubles = [(h[0], h[1], p[0], p[1]) for (h, p) in irrep_excitations if len(h) == 2]
    return singles, doubles
