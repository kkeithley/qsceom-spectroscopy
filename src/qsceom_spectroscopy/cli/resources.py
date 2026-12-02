"""CLI entry point for transpiled reference-circuit gate counts."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qsceom_spectroscopy.errors import InputValidationError
from qsceom_spectroscopy.run_config import load_run_config

DEFAULT_BASIS_GATES = ("rz", "sx", "x", "cx")
DEFAULT_OPTIMIZATION_LEVEL = 3
DEFAULT_TRANSPILER_SEED = 2749185631
DEFAULT_TARGETS = ("all_to_all", "lnn")
DEFAULT_MAX_VERIFY_QUBITS = 20

_COUNT_KEYS = (
    "depth",
    "one_qubit",
    "two_qubit",
    "total",
    "cx",
    "h",
    "rx",
    "rz",
    "sx",
    "x",
)
_REQUIRED_VQE_KEYS = (
    "theta_opt",
    "n_singles",
    "n_doubles",
    "singles_flat",
    "doubles_flat",
    "qubit_count_frozen",
    "electron_count_frozen",
)


@dataclass(frozen=True)
class _LoadedCircuitInput:
    source: str
    resolved_artifact: str
    method: str
    qubits: int
    electrons: int
    energy_hartree: float | None
    unitary: Any


def _normalize_target(target: str) -> str:
    normalized = target.strip().lower().replace("-", "_")
    if normalized in {"all_to_all", "all"}:
        return "all_to_all"
    if normalized in {"lnn", "linear", "bidirectional_linear"}:
        return "lnn"
    raise InputValidationError(
        f"Unsupported target {target!r}; choose from 'all_to_all' or 'lnn'"
    )


def _target_label(target: str, qubits: int) -> str:
    if target == "all_to_all":
        return f"all_to_all_{qubits}"
    if target == "lnn":
        return f"bidirectional_linear_{qubits}"
    raise ValueError(f"unexpected normalized target: {target}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qsceom-resources",
        description=(
            "Compute logical and Qiskit-transpiled gate counts for GQE checkpoints, "
            "saved VQE parameters, Pauli-rotation JSON files, or workflow YAML configs."
        ),
    )
    parser.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help="Input file path(s): .ckpt, .json, or .yaml/.yml",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Optional output path ending with .csv or .json",
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        default=list(DEFAULT_TARGETS),
        help="Synthetic coupling-map target(s): all_to_all and/or lnn (default: both)",
    )
    parser.add_argument(
        "--basis-gates",
        nargs="+",
        default=list(DEFAULT_BASIS_GATES),
        help="Target basis gates (default: rz sx x cx)",
    )
    parser.add_argument(
        "--optimization-level",
        type=int,
        choices=(0, 1, 2, 3),
        default=DEFAULT_OPTIMIZATION_LEVEL,
        help=f"Qiskit optimization level (default: {DEFAULT_OPTIMIZATION_LEVEL})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_TRANSPILER_SEED,
        help=f"Transpiler seed for SABRE layout/routing (default: {DEFAULT_TRANSPILER_SEED})",
    )
    parser.add_argument(
        "--max-verify-qubits",
        type=int,
        default=DEFAULT_MAX_VERIFY_QUBITS,
        help=(
            "Maximum qubit count for exact statevector equivalence verification "
            f"(default: {DEFAULT_MAX_VERIFY_QUBITS})"
        ),
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip statevector equivalence checks against CUDA-Q",
    )
    return parser


def _import_backends():
    try:
        import cudaq
    except ImportError as exc:
        raise ImportError(
            "Circuit resource counting requires CUDA-Q; install qsceom-spectroscopy[cudaq]"
        ) from exc

    try:
        import qiskit
        from qiskit.transpiler import CouplingMap

        from qsceom_spectroscopy.solvers.qiskit_transpilation import (
            TranspilationSettings,
            build_verified_qiskit_circuit,
            transpiled_counts,
        )
    except ImportError as exc:
        raise ImportError(
            "Circuit transpilation requires Qiskit; install qsceom-spectroscopy[resource]"
        ) from exc

    return (
        cudaq,
        qiskit.__version__,
        CouplingMap,
        TranspilationSettings,
        build_verified_qiskit_circuit,
        transpiled_counts,
    )


def _load_gqe_unitary(source: Path, artifact_path: Path) -> _LoadedCircuitInput:
    from qsceom_spectroscopy.qsceom.reference_unitary import GQEReferenceUnitary
    from qsceom_spectroscopy.solvers.gqe_checkpoint import (
        checkpoint_ansatz,
        load_gqe_checkpoint,
    )

    checkpoint = load_gqe_checkpoint(str(artifact_path))
    ansatz = checkpoint_ansatz(checkpoint)
    inputs = checkpoint["training_inputs"]
    qubits = int(inputs["num_qubits"])
    electrons = int(inputs["num_electrons"])
    energy = ansatz.best_energy
    if energy is None and checkpoint.get("best_energy") is not None:
        energy = float(checkpoint["best_energy"])
    unitary = GQEReferenceUnitary(
        theta_opt=ansatz.angles,
        pauli_strings=ansatz.pauli_strings,
        electron_count=electrons,
        qubit_count=qubits,
    )
    return _LoadedCircuitInput(
        source=str(source),
        resolved_artifact=str(artifact_path),
        method="GQE",
        qubits=qubits,
        electrons=electrons,
        energy_hartree=float(energy) if energy is not None else None,
        unitary=unitary,
    )


def _load_json_unitary(source: Path, artifact_path: Path) -> _LoadedCircuitInput:
    from qsceom_spectroscopy.qsceom.reference_unitary import (
        GQEReferenceUnitary,
        UCCSDReferenceUnitary,
    )

    try:
        data = json.loads(artifact_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise InputValidationError(f"Invalid JSON file {artifact_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise InputValidationError(f"Expected JSON object in {artifact_path}")

    if "theta_opt" in data:
        missing = [key for key in _REQUIRED_VQE_KEYS if key not in data]
        if missing:
            raise InputValidationError(
                f"VQE parameter file {artifact_path} is missing required keys: {', '.join(missing)}"
            )
        qubits = int(data["qubit_count_frozen"])
        electrons = int(data["electron_count_frozen"])
        energy = float(data["E_vqe"]) if data.get("E_vqe") is not None else None
        unitary = UCCSDReferenceUnitary(
            theta_opt=[float(value) for value in data["theta_opt"]],
            singles_flat=[int(value) for value in data["singles_flat"]],
            doubles_flat=[int(value) for value in data["doubles_flat"]],
            n_singles=int(data["n_singles"]),
            n_doubles=int(data["n_doubles"]),
            electron_count=electrons,
            qubit_count=qubits,
        )
        return _LoadedCircuitInput(
            source=str(source),
            resolved_artifact=str(artifact_path),
            method="VQE",
            qubits=qubits,
            electrons=electrons,
            energy_hartree=energy,
            unitary=unitary,
        )

    if {"rotations", "num_qubits", "num_electrons"} <= set(data):
        qubits = int(data["num_qubits"])
        electrons = int(data["num_electrons"])
        rotations = data["rotations"]
        if not isinstance(rotations, list) or not rotations:
            raise InputValidationError(f"Rotation list in {artifact_path} must be non-empty")
        pauli_strings = [str(item["pauli"]) for item in rotations]
        # Sequence files store exp(-i time * coefficient * P); GQEReferenceUnitary uses exp(+i theta P).
        angles = [
            -float(item["time"]) * float(item.get("coefficient", 1.0)) for item in rotations
        ]
        default_method = "VQE" if "vqe" in artifact_path.name.lower() else "PAULI"
        method = str(data.get("method", default_method))
        unitary = GQEReferenceUnitary(
            theta_opt=angles,
            pauli_strings=pauli_strings,
            electron_count=electrons,
            qubit_count=qubits,
        )
        return _LoadedCircuitInput(
            source=str(source),
            resolved_artifact=str(artifact_path),
            method=method,
            qubits=qubits,
            electrons=electrons,
            energy_hartree=None,
            unitary=unitary,
        )

    raise InputValidationError(
        f"Unsupported JSON schema in {artifact_path}: expected VQE parameter keys "
        "(theta_opt, singles_flat, doubles_flat, ...) or Pauli rotation keys "
        "(num_qubits, num_electrons, rotations)"
    )


def _resolve_input(path: Path) -> _LoadedCircuitInput:
    if not path.is_file():
        raise InputValidationError(f"Input file not found: {path}")
    suffix = path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        config = load_run_config(str(path))
        if config.solver == "gqe":
            ckpt_path = config.reference_state.gqe_checkpoint_path
            if ckpt_path is None:
                raise InputValidationError(
                    f"GQE config {path} has no reference_state.gqe_checkpoint_path"
                )
            return _load_gqe_unitary(path, Path(ckpt_path))
        if config.solver == "vqe":
            param_path = config.reference_state.initial_parameters_path
            if param_path is None:
                raise InputValidationError(
                    f"VQE config {path} has no reference_state.initial_parameters_path; "
                    "pass a saved vqe_parameters.json or uccsd_params.json file"
                )
            return _load_json_unitary(path, Path(param_path))
        raise InputValidationError(
            f"Solver {config.solver!r} in {path} does not define a quantum reference circuit"
        )
    if suffix == ".ckpt":
        return _load_gqe_unitary(path, path)
    if suffix == ".json":
        return _load_json_unitary(path, path)
    raise InputValidationError(
        f"Unsupported file extension {path.suffix!r} for {path}; expected .ckpt, .json, or .yaml"
    )


def _coupling_map_for_target(target: str, qubits: int, coupling_map_cls: Any) -> Any:
    if target == "all_to_all":
        return None
    if target == "lnn":
        return coupling_map_cls.from_line(qubits, bidirectional=True)
    raise ValueError(f"unexpected normalized target: {target}")


def evaluate_circuit_resources(
    paths: list[Path],
    *,
    targets: list[str],
    basis_gates: tuple[str, ...],
    optimization_level: int,
    seed: int,
    max_verify_qubits: int,
    verify: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate logical and transpiled gate counts for each input path."""

    (
        cudaq,
        qiskit_version,
        coupling_map_cls,
        settings_cls,
        build_verified_qiskit_circuit,
        transpiled_counts,
    ) = _import_backends()

    normalized_targets = [_normalize_target(target) for target in targets]
    if not basis_gates:
        raise InputValidationError("At least one basis gate is required")

    cudaq.set_target("qpp-cpu")
    settings = settings_cls(
        basis_gates=tuple(str(gate) for gate in basis_gates),
        optimization_level=int(optimization_level),
        seed=int(seed),
    )

    records: list[dict[str, Any]] = []
    flat_rows: list[dict[str, Any]] = []
    for path in paths:
        loaded = _resolve_input(path)
        verify_this = bool(verify and loaded.qubits <= int(max_verify_qubits))
        circuit, logical = build_verified_qiskit_circuit(
            loaded.unitary,
            verify_statevector=verify_this,
        )
        compiled_by_target: dict[str, dict[str, int]] = {}
        for target in normalized_targets:
            label = _target_label(target, loaded.qubits)
            compiled = transpiled_counts(
                circuit,
                coupling_map=_coupling_map_for_target(
                    target,
                    loaded.qubits,
                    coupling_map_cls,
                ),
                settings=settings,
                verify_statevector=verify_this,
            )
            compiled_by_target[label] = compiled
            flat_rows.append(
                {
                    "source": loaded.source,
                    "method": loaded.method,
                    "qubits": loaded.qubits,
                    "electrons": loaded.electrons,
                    "energy_hartree": (
                        "" if loaded.energy_hartree is None else repr(loaded.energy_hartree)
                    ),
                    "target": label,
                    "basis_gates": " ".join(settings.basis_gates),
                    "optimization_level": settings.optimization_level,
                    "seed_transpiler": settings.seed,
                    "layout_method": settings.layout_method,
                    "routing_method": settings.routing_method,
                    **{f"logical_{key}": logical[key] for key in _COUNT_KEYS},
                    **{f"transpiled_{key}": compiled[key] for key in _COUNT_KEYS},
                }
            )
        records.append(
            {
                "source": loaded.source,
                "resolved_artifact": loaded.resolved_artifact,
                "method": loaded.method,
                "qubits": loaded.qubits,
                "electrons": loaded.electrons,
                "energy_hartree": loaded.energy_hartree,
                "statevector_verified": verify_this,
                "logical": logical,
                "transpiled": compiled_by_target,
            }
        )

    payload = {
        "qiskit_version": qiskit_version,
        "settings": {
            "basis_gates": list(settings.basis_gates),
            "optimization_level": settings.optimization_level,
            "seed_transpiler": settings.seed,
            "layout_method": settings.layout_method,
            "routing_method": settings.routing_method,
        },
        "results": records,
    }
    return payload, flat_rows


def _format_table(payload: dict[str, Any]) -> str:
    display_rows: list[tuple[str, ...]] = []
    for item in payload["results"]:
        source = str(item["source"])
        method = str(item["method"])
        qubits = str(item["qubits"])
        logical = item["logical"]
        display_rows.append(
            (
                source,
                method,
                qubits,
                "logical",
                str(logical["depth"]),
                str(logical["one_qubit"]),
                str(logical["two_qubit"]),
                str(logical["total"]),
                str(logical["cx"]),
                str(logical["rz"]),
                str(logical["sx"]),
                str(logical["x"]),
            )
        )
        for target_label, counts in item["transpiled"].items():
            display_rows.append(
                (
                    source,
                    method,
                    qubits,
                    str(target_label),
                    str(counts["depth"]),
                    str(counts["one_qubit"]),
                    str(counts["two_qubit"]),
                    str(counts["total"]),
                    str(counts["cx"]),
                    str(counts["rz"]),
                    str(counts["sx"]),
                    str(counts["x"]),
                )
            )

    headers = (
        "Source",
        "Method",
        "Qubits",
        "Target",
        "Depth",
        "1Q",
        "2Q",
        "Total",
        "CX",
        "RZ",
        "SX",
        "X",
    )
    widths = [
        max(len(headers[col]), *(len(row[col]) for row in display_rows))
        for col in range(len(headers))
    ]
    left_aligned = {0, 1, 3}

    def render_row(values: tuple[str, ...]) -> str:
        cells = [
            values[col].ljust(widths[col])
            if col in left_aligned
            else values[col].rjust(widths[col])
            for col in range(len(headers))
        ]
        return "  ".join(cells)

    lines = [
        render_row(headers),
        "  ".join("-" * width for width in widths),
        *(render_row(row) for row in display_rows),
    ]
    return "\n".join(lines)


def _write_output(output_path: Path, payload: dict[str, Any], flat_rows: list[dict[str, Any]]) -> None:
    suffix = output_path.suffix.lower()
    if suffix not in {".csv", ".json"}:
        raise InputValidationError(
            f"Output path {output_path} must end with .csv or .json"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if suffix == ".json":
        output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(flat_rows[0]),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(flat_rows)


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, evaluate transpiled gate counts, and write results."""

    args = _build_parser().parse_args(argv)
    if args.output is not None and args.output.suffix.lower() not in {".csv", ".json"}:
        raise InputValidationError(
            f"Output path {args.output} must end with .csv or .json"
        )
    payload, flat_rows = evaluate_circuit_resources(
        list(args.paths),
        targets=list(args.targets),
        basis_gates=tuple(args.basis_gates),
        optimization_level=int(args.optimization_level),
        seed=int(args.seed),
        max_verify_qubits=int(args.max_verify_qubits),
        verify=not bool(args.no_verify),
    )
    print(_format_table(payload))
    if args.output is not None:
        _write_output(args.output, payload, flat_rows)
        print(f"\nSaved circuit resource counts to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
