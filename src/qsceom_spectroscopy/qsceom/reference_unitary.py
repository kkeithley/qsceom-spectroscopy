"""Reference-unitary abstractions for qSCEOM observe backends."""

# CUDA-Q kernels expose gate names (x, h, rx, rz) through their DSL rather
# than Python imports.
# ruff: noqa: F821

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field

import cudaq
import numpy as np
from cudaq.kernels.uccsd import double_excitation_opt, single_excitation

from qsceom_spectroscopy.qsceom.superposition import (
    apply_hf_and_gi,
    apply_hf_and_gigj,
    select_control_and_diffs,
)
from qsceom_spectroscopy.types import Excitation
from qsceom_spectroscopy.vqe.ansatz import apply_uccsd_active_hf


@cudaq.kernel
def kernel_gi_uccsd(
    qubit_num: int,
    electron_num: int,
    thetas: list[float],
    g_qubits: list[int],
    ansatz_singles: list[int],
    ansatz_doubles: list[int],
    n_singles_arg: int,
    n_doubles_arg: int,
):
    """Prepare ``G_I|HF>`` then apply the active-space UCCSD unitary."""

    q = cudaq.qvector(qubit_num)

    apply_hf_and_gi(q, electron_num, g_qubits)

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


@cudaq.kernel
def kernel_gigj_uccsd(
    qubit_num: int,
    electron_num: int,
    thetas: list[float],
    control_qubit: int,
    target_qubits: list[int],
    flip_control: int,
    g_i_qubits: list[int],
    phi_param: float,
    ansatz_singles: list[int],
    ansatz_doubles: list[int],
    n_singles_arg: int,
    n_doubles_arg: int,
):
    """Prepare the ``G_I + e^{i phi} G_J`` superposition then apply UCCSD."""

    q = cudaq.qvector(qubit_num)

    apply_hf_and_gigj(
        q,
        electron_num,
        control_qubit,
        target_qubits,
        flip_control,
        g_i_qubits,
        phi_param,
    )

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


@cudaq.kernel
def apply_gqe_u(
    q: cudaq.qview,
    thetas: list[float],
    words: list[cudaq.pauli_word],
):
    """Apply the ordered circuit, with every layer defined as exp(+i theta P)."""

    for index in range(len(thetas)):
        exp_pauli(thetas[index], q, words[index])


@cudaq.kernel
def _kernel_ref_gqe(
    qubit_count: int,
    electron_count: int,
    thetas: list[float],
    words: list[cudaq.pauli_word],
):
    """Prepare ``U|HF>`` for a Pauli-rotation GQE unitary."""

    q = cudaq.qvector(qubit_count)
    for idx in range(electron_count):
        x(q[idx])
    apply_gqe_u(q, thetas, words)


@cudaq.kernel
def _kernel_gi_gqe(
    qubit_count: int,
    electron_count: int,
    thetas: list[float],
    g_i_qubits: list[int],
    words: list[cudaq.pauli_word],
):
    """Prepare ``U G_I|HF>`` for a Pauli-rotation GQE unitary."""

    q = cudaq.qvector(qubit_count)
    apply_hf_and_gi(q, electron_count, g_i_qubits)
    apply_gqe_u(q, thetas, words)


@cudaq.kernel
def _kernel_gigj_gqe(
    qubit_count: int,
    electron_count: int,
    thetas: list[float],
    control_qubit: int,
    target_qubits: list[int],
    flip_control: int,
    g_i_qubits: list[int],
    phase: float,
    words: list[cudaq.pauli_word],
):
    """Prepare ``U(G_I + e^{i phi} G_J)|HF>`` for a GQE unitary."""

    q = cudaq.qvector(qubit_count)
    apply_hf_and_gigj(
        q,
        electron_count,
        control_qubit,
        target_qubits,
        flip_control,
        g_i_qubits,
        phase,
    )
    apply_gqe_u(q, thetas, words)


class ReferenceUnitary(ABC):
    """Abstract reference unitary ``U`` used by qSCEOM observe backends."""

    electron_count: int
    qubit_count: int

    @abstractmethod
    def observe_reference(self, op: cudaq.SpinOperator) -> float:
        """Return ``<HF|U† op U|HF>``."""

    @abstractmethod
    def observe_excitation(
        self,
        op: cudaq.SpinOperator,
        excitation: Excitation,
    ) -> float:
        """Return ``<HF|G_I† U† op U G_I|HF>``."""

    @abstractmethod
    def observe_superposition(
        self,
        op: cudaq.SpinOperator,
        exc_i: Excitation,
        exc_j: Excitation,
        *,
        phase: float,
    ) -> float:
        """Return the superposition expectation used for off-diagonal recovery."""

    def observe_reference_many(
        self,
        operators: Sequence[cudaq.SpinOperator],
    ) -> list[float]:
        """Evaluate several operators while preparing the reference once."""

        return [self.observe_reference(operator) for operator in operators]

    def observe_excitation_many(
        self,
        operators: Sequence[cudaq.SpinOperator],
        excitation: Excitation,
    ) -> list[float]:
        """Evaluate several operators while preparing one excitation once."""

        return [self.observe_excitation(operator, excitation) for operator in operators]

    def observe_superposition_many(
        self,
        operators: Sequence[cudaq.SpinOperator],
        exc_i: Excitation,
        exc_j: Excitation,
        *,
        phase: float,
    ) -> list[float]:
        """Evaluate several operators on one excitation superposition."""

        return [
            self.observe_superposition(operator, exc_i, exc_j, phase=phase)
            for operator in operators
        ]

    def reference_statevector(self) -> np.ndarray:
        """Return the cached reference statevector when supported."""

        raise NotImplementedError(f"{type(self).__name__} has no statevector implementation")

    def excitation_statevector(self, excitation: Excitation) -> np.ndarray:
        """Return a cached excited-basis statevector when supported."""

        raise NotImplementedError(f"{type(self).__name__} has no statevector implementation")

    def _reference_kernel_call(self) -> tuple[object, tuple[object, ...]]:
        """Return the production kernel and arguments for the reference state."""

        raise NotImplementedError(f"{type(self).__name__} has no CUDA-Q reference kernel")

    def logical_resource_counts(self) -> dict[str, int]:
        """Count the production reference circuit with CUDA-Q itself."""

        kernel, arguments = self._reference_kernel_call()
        resources = cudaq.estimate_resources(kernel, *arguments)
        gates = {str(name): int(count) for name, count in resources.to_dict().items()}
        return {
            "depth": int(resources.depth),
            "one_qubit": int(resources.gate_count_for_arity(1)),
            "two_qubit": int(resources.gate_count_for_arity(2)),
            "total": int(sum(gates.values())),
            **{name: gates.get(name, 0) for name in ("cx", "h", "rx", "rz", "sx", "x")},
        }


def _expectation_values(results) -> list[float]:
    return [float(result.expectation()) for result in results]


def _state_to_numpy(state) -> np.ndarray:
    return np.asarray(state, dtype=complex).reshape(-1).copy()


@dataclass(frozen=True)
class UCCSDReferenceUnitary(ReferenceUnitary):
    """Reference unitary backed by active-space UCCSD parameters."""

    theta_opt: Sequence[float]
    singles_flat: Sequence[int]
    doubles_flat: Sequence[int]
    n_singles: int
    n_doubles: int
    electron_count: int
    qubit_count: int
    matrix_backend: str = "observe"
    _statevector_cache: dict[Excitation | None, np.ndarray] = field(
        default_factory=dict,
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        if self.n_singles < 0 or self.n_doubles < 0:
            raise ValueError("UCCSD excitation counts must be non-negative")
        parameter_count = int(self.n_singles) + int(self.n_doubles)
        if len(self.theta_opt) != parameter_count:
            raise ValueError("UCCSD parameter count must equal n_singles + n_doubles")
        if len(self.singles_flat) < 2 * int(self.n_singles):
            raise ValueError("singles_flat is shorter than n_singles")
        if len(self.doubles_flat) < 4 * int(self.n_doubles):
            raise ValueError("doubles_flat is shorter than n_doubles")

    def _reference_kernel_call(self) -> tuple[object, tuple[object, ...]]:
        return (
            apply_uccsd_active_hf,
            (
                int(self.qubit_count),
                int(self.electron_count),
                list(self.theta_opt),
                list(self.singles_flat),
                list(self.doubles_flat),
                int(self.n_singles),
                int(self.n_doubles),
            ),
        )

    def observe_reference(self, op: cudaq.SpinOperator) -> float:
        kernel, arguments = self._reference_kernel_call()
        return float(cudaq.observe(kernel, op, *arguments).expectation())

    def observe_reference_many(
        self,
        operators: Sequence[cudaq.SpinOperator],
    ) -> list[float]:
        if not operators:
            return []
        kernel, arguments = self._reference_kernel_call()
        return _expectation_values(cudaq.observe(kernel, list(operators), *arguments))

    def observe_excitation(
        self,
        op: cudaq.SpinOperator,
        excitation: Excitation,
    ) -> float:
        return float(
            cudaq.observe(
                kernel_gi_uccsd,
                op,
                int(self.qubit_count),
                int(self.electron_count),
                list(self.theta_opt),
                list(excitation[0] + excitation[1]),
                list(self.singles_flat),
                list(self.doubles_flat),
                int(self.n_singles),
                int(self.n_doubles),
            ).expectation()
        )

    def observe_excitation_many(
        self,
        operators: Sequence[cudaq.SpinOperator],
        excitation: Excitation,
    ) -> list[float]:
        if not operators:
            return []
        return _expectation_values(
            cudaq.observe(
                kernel_gi_uccsd,
                list(operators),
                int(self.qubit_count),
                int(self.electron_count),
                list(self.theta_opt),
                list(excitation[0] + excitation[1]),
                list(self.singles_flat),
                list(self.doubles_flat),
                int(self.n_singles),
                int(self.n_doubles),
            )
        )

    def observe_superposition(
        self,
        op: cudaq.SpinOperator,
        exc_i: Excitation,
        exc_j: Excitation,
        *,
        phase: float,
    ) -> float:
        control, targets, flip_control, g_i_qubits = select_control_and_diffs(
            exc_i,
            exc_j,
            int(self.electron_count),
        )
        return float(
            cudaq.observe(
                kernel_gigj_uccsd,
                op,
                int(self.qubit_count),
                int(self.electron_count),
                list(self.theta_opt),
                int(control),
                list(targets),
                int(flip_control),
                list(g_i_qubits),
                float(phase),
                list(self.singles_flat),
                list(self.doubles_flat),
                int(self.n_singles),
                int(self.n_doubles),
            ).expectation()
        )

    def observe_superposition_many(
        self,
        operators: Sequence[cudaq.SpinOperator],
        exc_i: Excitation,
        exc_j: Excitation,
        *,
        phase: float,
    ) -> list[float]:
        if not operators:
            return []
        control, targets, flip_control, g_i_qubits = select_control_and_diffs(
            exc_i,
            exc_j,
            int(self.electron_count),
        )
        return _expectation_values(
            cudaq.observe(
                kernel_gigj_uccsd,
                list(operators),
                int(self.qubit_count),
                int(self.electron_count),
                list(self.theta_opt),
                int(control),
                list(targets),
                int(flip_control),
                list(g_i_qubits),
                float(phase),
                list(self.singles_flat),
                list(self.doubles_flat),
                int(self.n_singles),
                int(self.n_doubles),
            )
        )

    def reference_statevector(self) -> np.ndarray:
        cached = self._statevector_cache.get(None)
        if cached is None:
            kernel, arguments = self._reference_kernel_call()
            state = cudaq.get_state(kernel, *arguments)
            cached = _state_to_numpy(state)
            self._statevector_cache[None] = cached
        return cached

    def excitation_statevector(self, excitation: Excitation) -> np.ndarray:
        cached = self._statevector_cache.get(excitation)
        if cached is None:
            state = cudaq.get_state(
                kernel_gi_uccsd,
                int(self.qubit_count),
                int(self.electron_count),
                list(self.theta_opt),
                list(excitation[0] + excitation[1]),
                list(self.singles_flat),
                list(self.doubles_flat),
                int(self.n_singles),
                int(self.n_doubles),
            )
            cached = _state_to_numpy(state)
            self._statevector_cache[excitation] = cached
        return cached


@dataclass(frozen=True)
class GQEReferenceUnitary(ReferenceUnitary):
    """Reference unitary with canonical exp(+i theta P) layers in file order.

    The circuit loader accepts canonical gate lists without angle conversion.
    The same U acts on HF, excited and superposed inputs.
    """

    theta_opt: Sequence[float]
    pauli_strings: Sequence[str]
    electron_count: int
    qubit_count: int
    matrix_backend: str = "observe"
    _statevector_cache: dict[Excitation | None, np.ndarray] = field(
        default_factory=dict,
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        angles = tuple(float(theta) for theta in self.theta_opt)
        words = tuple(self.pauli_strings)
        if self.qubit_count <= 0 or not 0 <= self.electron_count <= self.qubit_count:
            raise ValueError("Invalid GQE qubit/electron counts")
        if len(angles) != len(words):
            raise ValueError("GQE angles and Pauli words must have equal lengths")
        if not all(np.isfinite(theta) for theta in angles):
            raise ValueError("GQE angles must be finite")
        for word in words:
            if not isinstance(word, str) or len(word) != self.qubit_count or set(word) - set("IXYZ"):
                raise ValueError("GQE Pauli words must match the qubit count and contain only IXYZ")
        object.__setattr__(self, "theta_opt", angles)
        object.__setattr__(self, "pauli_strings", words)

    def _reference_kernel_call(self) -> tuple[object, tuple[object, ...]]:
        return (
            _kernel_ref_gqe,
            (
                int(self.qubit_count),
                int(self.electron_count),
                list(self.theta_opt),
                list(self.pauli_strings),
            ),
        )

    def observe_reference(self, op: cudaq.SpinOperator) -> float:
        kernel, arguments = self._reference_kernel_call()
        return float(cudaq.observe(kernel, op, *arguments).expectation())

    def observe_reference_many(
        self,
        operators: Sequence[cudaq.SpinOperator],
    ) -> list[float]:
        if not operators:
            return []
        kernel, arguments = self._reference_kernel_call()
        return _expectation_values(cudaq.observe(kernel, list(operators), *arguments))

    def observe_excitation(
        self,
        op: cudaq.SpinOperator,
        excitation: Excitation,
    ) -> float:
        return float(
            cudaq.observe(
                _kernel_gi_gqe,
                op,
                int(self.qubit_count),
                int(self.electron_count),
                list(self.theta_opt),
                list(excitation[0] + excitation[1]),
                list(self.pauli_strings),
            ).expectation()
        )

    def observe_excitation_many(
        self,
        operators: Sequence[cudaq.SpinOperator],
        excitation: Excitation,
    ) -> list[float]:
        if not operators:
            return []
        return _expectation_values(
            cudaq.observe(
                _kernel_gi_gqe,
                list(operators),
                int(self.qubit_count),
                int(self.electron_count),
                list(self.theta_opt),
                list(excitation[0] + excitation[1]),
                list(self.pauli_strings),
            )
        )

    def observe_superposition(
        self,
        op: cudaq.SpinOperator,
        exc_i: Excitation,
        exc_j: Excitation,
        *,
        phase: float,
    ) -> float:
        control, targets, flip_control, g_i_qubits = select_control_and_diffs(
            exc_i,
            exc_j,
            int(self.electron_count),
        )
        return float(
            cudaq.observe(
                _kernel_gigj_gqe,
                op,
                int(self.qubit_count),
                int(self.electron_count),
                list(self.theta_opt),
                int(control),
                list(targets),
                int(flip_control),
                list(g_i_qubits),
                float(phase),
                list(self.pauli_strings),
            ).expectation()
        )

    def observe_superposition_many(
        self,
        operators: Sequence[cudaq.SpinOperator],
        exc_i: Excitation,
        exc_j: Excitation,
        *,
        phase: float,
    ) -> list[float]:
        if not operators:
            return []
        control, targets, flip_control, g_i_qubits = select_control_and_diffs(
            exc_i,
            exc_j,
            int(self.electron_count),
        )
        return _expectation_values(
            cudaq.observe(
                _kernel_gigj_gqe,
                list(operators),
                int(self.qubit_count),
                int(self.electron_count),
                list(self.theta_opt),
                int(control),
                list(targets),
                int(flip_control),
                list(g_i_qubits),
                float(phase),
                list(self.pauli_strings),
            )
        )

    def reference_statevector(self) -> np.ndarray:
        cached = self._statevector_cache.get(None)
        if cached is None:
            kernel, arguments = self._reference_kernel_call()
            state = cudaq.get_state(kernel, *arguments)
            cached = _state_to_numpy(state)
            self._statevector_cache[None] = cached
        return cached

    def excitation_statevector(self, excitation: Excitation) -> np.ndarray:
        cached = self._statevector_cache.get(excitation)
        if cached is None:
            state = cudaq.get_state(
                _kernel_gi_gqe,
                int(self.qubit_count),
                int(self.electron_count),
                list(self.theta_opt),
                list(excitation[0] + excitation[1]),
                list(self.pauli_strings),
            )
            cached = _state_to_numpy(state)
            self._statevector_cache[excitation] = cached
        return cached


__all__ = [
    "GQEReferenceUnitary",
    "apply_gqe_u",
    "ReferenceUnitary",
    "UCCSDReferenceUnitary",
    "kernel_gi_uccsd",
    "kernel_gigj_uccsd",
]
