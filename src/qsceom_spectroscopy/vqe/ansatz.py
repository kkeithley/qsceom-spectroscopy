"""Reusable UCCSD ansatz kernels and helpers for CUDA-Q."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import cudaq
from cudaq.kernels.uccsd import double_excitation_opt, single_excitation

kernel = cudaq.kernel


@kernel
def apply_uccsd_active_hf(
    qubit_num: int,
    electron_num: int,
    thetas: list[float],
    ansatz_singles: list[int],
    ansatz_doubles: list[int],
    n_singles_arg: int,
    n_doubles_arg: int,
):
    """Prepare |HF> then apply the active-space UCCSD ansatz."""

    q = cudaq.qvector(qubit_num)

    for i in range(electron_num):
        x(q[i])

    k = 0
    for idx in range(n_singles_arg):
        p = ansatz_singles[2 * idx]
        q_idx = ansatz_singles[2 * idx + 1]
        single_excitation(q, p, q_idx, thetas[k])
        k += 1

    for idx in range(n_doubles_arg):
        p = ansatz_doubles[4 * idx]
        q_idx = ansatz_doubles[4 * idx + 1]
        r = ansatz_doubles[4 * idx + 2]
        s = ansatz_doubles[4 * idx + 3]
        double_excitation_opt(q, p, q_idx, r, s, thetas[k])
        k += 1


def make_cost_function(
    spin_ham: cudaq.SpinOperator,
    qubit_count: int,
    electron_count: int,
    singles_flat: Sequence[int],
    doubles_flat: Sequence[int],
    n_singles: int,
    n_doubles: int,
) -> Callable[[Sequence[float]], float]:
    """Return cost(theta) = <psi(theta)|H|psi(theta)> using |HF>+UCCSD."""

    singles_list = list(singles_flat)
    doubles_list = list(doubles_flat)

    def cost(theta: Sequence[float]):
        theta_list = list(theta)
        obs = cudaq.observe(
            apply_uccsd_active_hf,
            spin_ham,
            qubit_count,
            electron_count,
            theta_list,
            singles_list,
            doubles_list,
            n_singles,
            n_doubles,
        )
        return obs.expectation()

    return cost


__all__ = [
    "apply_uccsd_active_hf",
    "make_cost_function",
]
