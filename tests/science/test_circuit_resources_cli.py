import csv
import json
from pathlib import Path

import pytest

from qsceom_spectroscopy.cli.resources import main
from qsceom_spectroscopy.errors import InputValidationError

ROOT = Path(__file__).resolve().parents[2]


def test_resources_cli_matches_published_gqe_and_vqe_counts(tmp_path):
    pytest.importorskip("qiskit")
    pytest.importorskip("torch")

    json_out = tmp_path / "counts.json"
    csv_out = tmp_path / "counts.csv"

    status = main(
        [
            str(ROOT / "examples/h2o-auger-gqe/input/config.yaml"),
            str(ROOT / "examples/h2o-auger-vqe/input/config.yaml"),
            "-o",
            str(json_out),
        ]
    )
    assert status == 0
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    gqe_res, vqe_res = payload["results"]

    assert gqe_res["method"] == "GQE"
    assert gqe_res["qubits"] == 12
    assert gqe_res["statevector_verified"] is True
    assert gqe_res["transpiled"]["all_to_all_12"]["depth"] == 645
    assert gqe_res["transpiled"]["all_to_all_12"]["one_qubit"] == 675
    assert gqe_res["transpiled"]["all_to_all_12"]["cx"] == 481
    assert gqe_res["transpiled"]["all_to_all_12"]["total"] == 1156
    assert gqe_res["transpiled"]["bidirectional_linear_12"]["depth"] == 1243
    assert gqe_res["transpiled"]["bidirectional_linear_12"]["one_qubit"] == 839
    assert gqe_res["transpiled"]["bidirectional_linear_12"]["cx"] == 1264
    assert gqe_res["transpiled"]["bidirectional_linear_12"]["total"] == 2103

    assert vqe_res["method"] == "VQE"
    assert vqe_res["qubits"] == 12
    assert vqe_res["statevector_verified"] is True
    assert vqe_res["transpiled"]["all_to_all_12"]["depth"] == 2519
    assert vqe_res["transpiled"]["all_to_all_12"]["one_qubit"] == 2285
    assert vqe_res["transpiled"]["all_to_all_12"]["cx"] == 1682
    assert vqe_res["transpiled"]["all_to_all_12"]["total"] == 3967
    assert vqe_res["transpiled"]["bidirectional_linear_12"]["depth"] == 2872
    assert vqe_res["transpiled"]["bidirectional_linear_12"]["one_qubit"] == 2511
    assert vqe_res["transpiled"]["bidirectional_linear_12"]["cx"] == 2200
    assert vqe_res["transpiled"]["bidirectional_linear_12"]["total"] == 4711

    status_csv = main(
        [
            str(ROOT / "examples/h2o-auger-vqe/input/artifacts/vqe_parameters.json"),
            str(ROOT / "examples/lih-xas-gqe/input/artifacts/last.ckpt"),
            "--targets",
            "all_to_all",
            "-o",
            str(csv_out),
        ]
    )
    assert status_csv == 0
    rows = list(csv.DictReader(csv_out.open(encoding="utf-8")))
    assert len(rows) == 2
    assert rows[0]["method"] == "VQE"
    assert rows[0]["qubits"] == "12"
    assert rows[0]["logical_total"] == "2628"
    assert rows[0]["logical_cx"] == "1504"
    assert rows[0]["transpiled_depth"] == "2519"
    assert rows[0]["transpiled_cx"] == "1682"
    assert rows[0]["transpiled_total"] == "3967"
    assert rows[1]["method"] == "GQE"
    assert rows[1]["qubits"] == "10"


def test_resources_cli_rejects_fci_config_and_bad_output_suffix(tmp_path):
    pytest.importorskip("qiskit")
    with pytest.raises(InputValidationError, match="does not define a quantum reference circuit"):
        main([str(ROOT / "examples/h2o-auger-fci/input/config.yaml")])

    with pytest.raises(InputValidationError, match="must end with .csv or .json"):
        main(
            [
                str(ROOT / "examples/h2o-auger-vqe/input/artifacts/vqe_parameters.json"),
                "-o",
                str(tmp_path / "out.txt"),
            ]
        )
