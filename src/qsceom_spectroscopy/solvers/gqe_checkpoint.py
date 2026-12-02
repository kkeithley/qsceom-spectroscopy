"""Replay the selected circuit from a self-contained GQE checkpoint."""

from typing import Any

from qsceom_spectroscopy.errors import InputValidationError
from qsceom_spectroscopy.qsceom.gqe_blocks import GQEAnsatz, GQEPauliRotation


def load_gqe_checkpoint(path: str) -> dict[str, Any]:
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "GQE checkpoint input requires PyTorch; install qsceom-spectroscopy[gqe-checkpoint]"
        ) from exc

    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    extra = checkpoint.get("extra_info", {})
    inputs = extra.get("training_inputs")
    if not isinstance(inputs, dict) or inputs.get("schema_version") != 1:
        raise InputValidationError("GQE checkpoint must contain self-contained training_inputs (version 1)")
    if extra.get("best_seq") is None:
        raise InputValidationError("GQE checkpoint has no selected circuit")
    return extra


def checkpoint_ansatz(checkpoint: dict[str, Any]) -> GQEAnsatz:
    inputs = checkpoint["training_inputs"]
    pool = inputs["operator_pool"]
    sequence = checkpoint["best_seq"].tolist()
    if not sequence or sequence[0] != 0:
        raise InputValidationError("GQE checkpoint must start with the condition token")
    tokens = sequence[1:]
    if any(not 0 <= token < len(pool) for token in tokens):
        raise InputValidationError("GQE checkpoint contains a token outside its operator pool")

    # Omit only the leading identity condition token; preserve the order within each token.
    rotations = tuple(
        GQEPauliRotation(word, angle)
        for token in tokens
        for word, angle in pool[token]
    )
    return GQEAnsatz(
        rotations,
        n_qubits=inputs["num_qubits"],
        best_energy=checkpoint.get("replay_reference_energy_hartree"),
    )
