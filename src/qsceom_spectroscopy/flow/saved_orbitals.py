"""Read full-space RHF orbitals without optimizing, reordering or rephasing them."""

from pathlib import Path

import numpy as np

from qsceom_spectroscopy.errors import InputValidationError


def load_saved_rhf(
    path: str,
    *,
    geometry,
    basis,
    charge: int,
    multiplicity: int,
    symmetry: bool | str,
):
    """Load a trusted PySCF SCF checkpoint in its original AO and MO ordering.

    Only full, real, closed-shell RHF data are supported. Geometry (including
    atom order/orientation), AO basis and electron count must match the input.
    This validates compatibility, not the provenance of a training artifact.
    No SCF iteration, orbital matching, or energy-based phase search is run.
    """
    from pyscf.scf import chkfile

    checkpoint = Path(path)
    if not checkpoint.is_file():
        raise InputValidationError(f"SCF checkpoint not found: {checkpoint}")
    if multiplicity != 1:
        raise InputValidationError("Saved SCF orbitals currently require closed-shell RHF")
    try:
        saved_mol, data = chkfile.load_scf(str(checkpoint))
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise InputValidationError(f"Cannot read PySCF SCF checkpoint: {checkpoint}") from exc
    if not isinstance(data, dict) or not all(
        key in data for key in ("mo_coeff", "mo_occ", "mo_energy", "e_tot")
    ):
        raise InputValidationError("SCF checkpoint must contain mo_coeff, mo_occ, mo_energy, e_tot")

    return _restore_saved_rhf(saved_mol, data, geometry=geometry, basis=basis,
                              charge=charge, multiplicity=multiplicity, symmetry=symmetry)


def _restore_saved_rhf(saved_mol, data, *, geometry, basis, charge, multiplicity, symmetry):
    from pyscf import gto, lib, scf, symm

    from qsceom_spectroscopy.chemistry.symmetry_utils import _resolve_basis

    if multiplicity != 1:
        raise InputValidationError("Saved SCF orbitals currently require closed-shell RHF")

    mol = gto.M(
        atom=list(geometry), basis=_resolve_basis(geometry, basis), charge=charge,
        spin=multiplicity - 1, symmetry=symmetry, unit="Angstrom", verbose=0,
    )
    same_atoms = (
        saved_mol.natm == mol.natm
        and [saved_mol.atom_symbol(i) for i in range(saved_mol.natm)]
        == [mol.atom_symbol(i) for i in range(mol.natm)]
        and np.allclose(saved_mol.atom_coords(), mol.atom_coords(), atol=1e-10, rtol=0)
    )
    if not same_atoms or saved_mol.charge != mol.charge or saved_mol.spin != mol.spin:
        raise InputValidationError("SCF checkpoint geometry, atom order, charge or spin mismatch")
    if (
        saved_mol.cart != mol.cart
        or saved_mol._basis != mol._basis
        or saved_mol._ecp != mol._ecp
        or saved_mol.ao_labels() != mol.ao_labels()
        or saved_mol.nbas != mol.nbas
        # The exponent/coefficient pointers into _env can differ across builds.
        # Compare shell definitions and their actual values, not buffer offsets.
        or not np.array_equal(saved_mol._bas[:, :5], mol._bas[:, :5])
        or any(
            not np.array_equal(saved_mol.bas_exp(i), mol.bas_exp(i))
            or not np.array_equal(saved_mol.bas_ctr_coeff(i), mol.bas_ctr_coeff(i))
            for i in range(mol.nbas)
        )
    ):
        raise InputValidationError("SCF checkpoint AO basis or AO ordering mismatch")

    coeff = np.asarray(data["mo_coeff"])
    occupation = np.asarray(data["mo_occ"])
    energies = np.asarray(data["mo_energy"])
    n = mol.nao_nr()
    if coeff.shape != (n, n) or occupation.shape != (n,) or energies.shape != (n,):
        raise InputValidationError("SCF checkpoint requires full-space RHF orbital arrays")
    if any(np.iscomplexobj(a) or not np.all(np.isfinite(a)) for a in (coeff, occupation, energies)):
        raise InputValidationError("Saved RHF orbitals must be real and finite")
    try:
        total_energy = float(data["e_tot"])
    except (TypeError, ValueError) as exc:
        raise InputValidationError("SCF checkpoint energy must be a finite scalar") from exc
    if not np.isfinite(total_energy):
        raise InputValidationError("SCF checkpoint energy must be a finite scalar")
    expected_occ = np.zeros(n)
    expected_occ[:mol.nelectron // 2] = 2
    if mol.nelectron % 2 or not np.array_equal(occupation, expected_occ):
        raise InputValidationError(
            "Saved RHF occupations must have all doubly occupied orbitals before virtual orbitals"
        )
    overlap = mol.intor_symmetric("int1e_ovlp")
    if not np.allclose(coeff.T @ overlap @ coeff, np.eye(n), atol=1e-8, rtol=0):
        raise InputValidationError("Saved MO coefficients are not orthonormal in the configured AO basis")
    if mol.symmetry:
        try:
            irrep_ids = symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, coeff)
        except ValueError as exc:
            raise InputValidationError("Saved orbitals are not adapted to the configured point group") from exc
        coeff = lib.tag_array(coeff, orbsym=np.asarray(irrep_ids, dtype=int))

    mean_field = scf.RHF(mol)
    mean_field.mo_coeff = coeff
    mean_field.mo_occ = occupation
    mean_field.mo_energy = energies
    mean_field.e_tot = total_energy
    # Do not call kernel()/run()/canonicalize(): signs and ordering are inputs.
    return mol, mean_field


def restore_training_rhf(inputs, *, geometry, basis, charge, multiplicity, symmetry):
    """Restore raw orbitals from a GQE checkpoint without any SCF optimization.

    Fock diagonals and the RHF energy are evaluated once at the saved density
    to supply PySCF metadata. The supplied MO columns and their phases are inputs.
    """
    from pyscf import gto, scf

    saved_mol = gto.loads(inputs["pyscf_molecule"])
    coeff = np.asarray(inputs["mo_coeff"])
    n = saved_mol.nao_nr()
    if coeff.shape != (n, n):
        raise InputValidationError("GQE checkpoint requires full-space RHF orbital arrays")
    if np.iscomplexobj(coeff) or not np.isfinite(coeff).all():
        raise InputValidationError("Saved RHF orbitals must be real and finite")
    reference = inputs["reference_occupied_spatial_orbitals"]
    if saved_mol.spin != 0 or saved_mol.nelectron % 2 or reference != list(range(saved_mol.nelectron // 2)):
        raise InputValidationError("Embedded GQE orbitals require ordered closed-shell RHF occupations")
    occupation = np.zeros(n)
    occupation[reference] = 2
    density = (coeff * occupation) @ coeff.T
    mf = scf.RHF(saved_mol)
    hcore = mf.get_hcore()
    fock = hcore + mf.get_veff(dm=density)
    data = {
        "mo_coeff": coeff, "mo_occ": occupation,
        "mo_energy": np.diag(coeff.T @ fock @ coeff),
        "e_tot": float(0.5 * np.einsum("pq,pq->", density, hcore + fock) + saved_mol.energy_nuc()),
    }
    return _restore_saved_rhf(saved_mol, data, geometry=geometry, basis=basis,
                              charge=charge, multiplicity=multiplicity, symmetry=symmetry)


__all__ = ["load_saved_rhf", "restore_training_rhf"]
