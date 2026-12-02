from pathlib import Path

import pytest

from qsceom_spectroscopy import load_run_config
from qsceom_spectroscopy.solvers.gqe_checkpoint import checkpoint_ansatz, load_gqe_checkpoint

ROOT = Path(__file__).resolve().parents[2]


def test_gqe_h2o_example_checkpoint_matches_paper_spec():
    pytest.importorskip("torch")
    config = load_run_config(str(ROOT / "examples/h2o-auger-gqe/input/config.yaml"))
    assert config.molecule.scf_checkpoint_path is None
    checkpoint = load_gqe_checkpoint(config.reference_state.gqe_checkpoint_path)
    ansatz = checkpoint_ansatz(checkpoint)
    inputs = checkpoint["training_inputs"]
    assert ansatz.n_qubits == 12
    assert inputs["num_electrons"] == 8
    assert len(inputs["operator_pool"]) == 2689
    assert len(ansatz.rotations) == 60
    assert ansatz.best_energy == pytest.approx(-75.0119979944205, abs=1e-12)


def test_gqe_lih_example_checkpoint_matches_si_spec():
    pytest.importorskip("torch")
    config = load_run_config(str(ROOT / "examples/lih-xas-gqe/input/config.yaml"))
    assert config.molecule.scf_checkpoint_path is None
    checkpoint = load_gqe_checkpoint(config.reference_state.gqe_checkpoint_path)
    ansatz = checkpoint_ansatz(checkpoint)
    inputs = checkpoint["training_inputs"]
    assert ansatz.n_qubits == 10
    assert inputs["num_electrons"] == 2
    assert len(inputs["operator_pool"]) == 769
    assert len(ansatz.rotations) == 20
    assert ansatz.best_energy is not None


def test_gqe_json_configuration_is_rejected(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        "workflow: auger\nsolver: gqe\nmolecule: {}\norbital_space: {}\nexport: {}\n"
        "reference_state:\n  gqe_circuit_path: artifacts/gqe_circuit.json\n"
    )
    with pytest.raises(ValueError, match="GQE JSON inputs are no longer supported"):
        load_run_config(str(path))
