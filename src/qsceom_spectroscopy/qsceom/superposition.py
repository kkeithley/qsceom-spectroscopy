"""Helpers for preparing (G_I + G_J)|HF> superposition states with CUDA-Q."""

from __future__ import annotations

import cudaq

from qsceom_spectroscopy.types import Excitation


def select_control_and_diffs(exc_i: Excitation, exc_j: Excitation, electron_num: int | None = None):
    """Compute control/target qubits and flip flag for G_I, G_J.

    Control selection follows qiskit-nature-ext logic:
    1. unoccupied_J not in unoccupied_I -> flip=0
    2. occupied_I not in occupied_J -> flip=0
    3. occupied_J not in occupied_I -> flip=1
    4. unoccupied_I not in unoccupied_J -> flip=1

    Targets are ALL qubits in G_I and G_J (not just symmetric difference).
    Returns (control, targets, flip_control, g_i_qubits).
    """
    _ = electron_num  # kept for backward compatibility

    occupied_I, unoccupied_I = exc_i
    occupied_J, unoccupied_J = exc_j

    control = None
    flip_control = 0

    # Case 1: unoccupied_J not in unoccupied_I
    for qb in unoccupied_J:
        if qb not in unoccupied_I:
            control = qb
            flip_control = 0
            break

    # Case 2: occupied_I not in occupied_J
    if control is None:
        for qb in occupied_I:
            if qb not in occupied_J:
                control = qb
                flip_control = 0
                break

    # Case 3: occupied_J not in occupied_I
    if control is None:
        for qb in occupied_J:
            if qb not in occupied_I:
                control = qb
                flip_control = 1
                break

    # Case 4: unoccupied_I not in unoccupied_J
    if control is None:
        for qb in unoccupied_I:
            if qb not in unoccupied_J:
                control = qb
                flip_control = 1
                break

    if control is None:
        raise ValueError("G_I and G_J are identical or no control qubit found.")

    # Targets: ALL qubits in G_I and G_J (excluding control)
    # Note: Duplicates are intentional - CNOT twice = identity, so only
    # qubits that appear once (in symmetric difference) will be flipped
    all_qubits = list(occupied_I + unoccupied_I + occupied_J + unoccupied_J)
    targets = [qb for qb in all_qubits if qb != control]

    return control, targets, flip_control, list(occupied_I + unoccupied_I)


@cudaq.kernel
def apply_hf_and_gi(q: cudaq.qview, electron_num: int, g_qubits: list[int]):
    """Device helper: prepare |HF> then apply G_I on ``q``."""

    for i in range(electron_num):
        x(q[i])

    for qb in g_qubits:
        x(q[qb])


@cudaq.kernel
def apply_hf_and_gigj(
    q: cudaq.qview,
    electron_num: int,
    control_qubit: int,
    target_qubits: list[int],
    flip_control: int,
    g_i_qubits: list[int],
    theta: float,
):
    """Device helper: |HF>, G_I, then (G_I + e^{i theta} G_J) branch on ``q``.

    Follows qiskit-nature-ext logic:
    - flip_control=0: H -> CNOT -> phase(theta)
    - flip_control=1: H -> X -> CNOT -> X -> phase(-theta)
    """

    # |HF> reference
    for i in range(electron_num):
        x(q[i])

    # Apply G_I
    for qb in g_i_qubits:
        x(q[qb])

    h(q[control_qubit])

    if flip_control:
        x(q[control_qubit])

    for qb in target_qubits:
        x.ctrl(q[control_qubit], q[qb])

    if flip_control:
        x(q[control_qubit])
        # Use -theta for flip_control case
        if theta > 1e-12 or theta < -1e-12:
            rz(-theta, q[control_qubit])
    else:
        # Skip tiny phases to avoid emitting near-identity rotations
        if theta > 1e-12 or theta < -1e-12:
            rz(theta, q[control_qubit])
