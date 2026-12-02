import numpy as np
import pytest


def _annihilate(state: np.ndarray, orbital: int) -> np.ndarray:
    result = np.zeros_like(state)
    mask = 1 << orbital
    for basis, amplitude in enumerate(state):
        if basis & mask:
            sign = (-1) ** (basis & (mask - 1)).bit_count()
            result[basis ^ mask] = sign * amplitude
    return result


@pytest.mark.parametrize("backend", ["statevector", "observe"])
def test_h2_gqe_transition_rdm1_matches_statevector_contraction(backend: str) -> None:
    cudaq = pytest.importorskip("cudaq")
    from qsceom_spectroscopy.qsceom.rdm.one_body_transition_rdm import (
        compute_reference_transition_1rdm_nonhermitian_with_unitary,
    )
    from qsceom_spectroscopy.qsceom.reference_unitary import GQEReferenceUnitary

    previous_target = cudaq.get_target().name
    if previous_target != "qpp-cpu":
        cudaq.set_target("qpp-cpu")
    try:
        # A fixed Pauli-rotation circuit on H2/STO-3G's two-electron, four-qubit space.
        unitary = GQEReferenceUnitary(
            theta_opt=(0.23, -0.17),
            pauli_strings=("XXXX", "ZIII"),
            electron_count=2,
            qubit_count=4,
            matrix_backend=backend,
        )
        excitations = [((0,), (2,)), ((1,), (3,))]
        coefficients = np.array([3.0, 4.0j]) / 5.0
        bra = unitary.reference_statevector()
        ket = np.column_stack(
            [unitary.excitation_statevector(excitation) for excitation in excitations]
        ) @ coefficients

        # <bra|a_p^dagger a_q|ket> = <a_p bra|a_q ket>.
        bra_removed = np.column_stack([_annihilate(bra, p) for p in range(4)])
        ket_removed = np.column_stack([_annihilate(ket, q) for q in range(4)])
        expected = bra_removed.conj().T @ ket_removed
        assert np.max(np.abs(expected.imag)) > 1e-2
        assert not np.allclose(expected, expected.T)

        actual = compute_reference_transition_1rdm_nonhermitian_with_unitary(
            coefficients[:, None], unitary, excitations, spin_orbitals=range(4)
        )
        np.testing.assert_allclose(actual, expected[None, :, :], rtol=0.0, atol=1e-12)
    finally:
        if previous_target != "qpp-cpu":
            cudaq.set_target(previous_target)
