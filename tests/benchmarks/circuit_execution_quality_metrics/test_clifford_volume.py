"""Tests for the Clifford Volume benchmark."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from qcmet.benchmarks.circuit_execution_quality_metrics.clifford_volume import (
    CliffordVolume,
)
from qcmet import AerSimulator


def test_analyze_applies_stabilizer_and_destabilizer_thresholds():
    """Verify the individual and average threshold conditions."""
    benchmark = CliffordVolume(
        qubits=2,
        num_circuits=1,
        num_measured_stabilizers=2,
        seed=1,
    )
    benchmark.generate_circuits()

    # Pauli.to_label() uses little-endian qubit order, while QCMet
    # count keys are big-endian. For "IZ", the rightmost bit determines
    # the Z parity after restoring the count key to Pauli order.
    benchmark.experiment_data["pauli_label"] = "IZ"

    # <S> = (900 - 100) / 1000 = 0.8
    # <D> = (500 - 500) / 1000 = 0
    benchmark.load_circuit_measurements(
        [
            {"00": 900, "10": 100},
            {"00": 900, "10": 100},
            {"00": 500, "10": 500},
            {"00": 500, "10": 500},
        ]
    )

    result = benchmark.analyze()

    assert np.allclose(
        result["stabilizer_expectation_values"],
        [[0.8, 0.8]],
    )
    assert np.allclose(
        result["destabilizer_expectation_values"],
        [[0.0, 0.0]],
    )

    # sqrt((1 - 0.8**2) / 1000) = sqrt(0.36 / 1000)
    assert np.allclose(
        result["stabilizer_standard_deviations"],
        [[np.sqrt(0.36 / 1000), np.sqrt(0.36 / 1000)]],
    )

    # sqrt((1 - 0**2) / 1000) = sqrt(1 / 1000)
    assert np.allclose(
        result["destabilizer_standard_deviations"],
        [[np.sqrt(1 / 1000), np.sqrt(1 / 1000)]],
    )

    assert result["stabilizer_worst_case_pass"] == [[True, True]]
    assert result["destabilizer_worst_case_pass"] == [[True, True]]
    assert result["stabilizer_average_pass"] == [True]
    assert result["destabilizer_average_pass"] == [True]
    assert result["protocol_compliant_shot_count"]
    assert result["passes"]

    benchmark.config["destabilizer_threshold"] = 0.05

    failed_result = benchmark.analyze()

    assert failed_result["destabilizer_worst_case_pass"] == [
        [False, False]
    ]
    assert failed_result["destabilizer_average_pass"] == [False]
    assert not failed_result["passes"]


def test_generated_circuits_include_measurements_and_pauli_metadata():
    """Verify generated measurement circuits can be analyzed from their counts."""
    benchmark = CliffordVolume(
        qubits=2,
        num_circuits=1,
        num_measured_stabilizers=2,
        seed=1,
    )
    benchmark.generate_circuits()

    assert len(benchmark.circuits) == 4
    assert set(benchmark.experiment_data["measurement_type"]) == {
        "stabilizer",
        "destabilizer",
    }
    assert all("measure" in circuit.count_ops() for circuit in benchmark.circuits)

def test_rejects_more_measured_generators_than_qubits():
    """The number of measured generators cannot exceed the qubit count."""
    benchmark = CliffordVolume(
        qubits=5,
        num_circuits=2,
        num_measured_stabilizers=10,
        seed=7,
    )

    with pytest.raises(
        ValueError,
        match=(
            r"Cannot select 10 distinct stabilizer and "
            r"destabilizer generators from a 5-qubit Clifford"
        ),
    ):
        benchmark.generate_circuits()


def test_noiseless_simulator_returns_unit_stabilizer_expectations():
    """All sampled stabilizers have expectation value +1 without noise."""
    benchmark = CliffordVolume(
        qubits=5,
        num_circuits=2,
        num_measured_stabilizers=4,
        seed=42,
    )
    benchmark.generate_circuits()

    benchmark.run(
        device=AerSimulator(
            method="stabilizer",
            seed_simulator=42,
        ),
        num_shots=512,
    )

    result = benchmark.analyze()

    expected_stabilizers = np.ones((2, 4))

    assert np.allclose(
        result["stabilizer_expectation_values"],
        expected_stabilizers,
    )
    assert np.allclose(
        result["average_stabilizer_expectation_values"],
        np.ones(2),
    )
    assert np.allclose(
        result["stabilizer_standard_deviations"],
        np.zeros((2, 4)),
    )
    assert result["stabilizer_worst_case_pass"] == [
        [True, True, True, True],
        [True, True, True, True],
    ]
    assert result["stabilizer_average_pass"] == [True, True]


def test_noiseless_simulator_returns_zero_mean_destabilizers():
    """Noiseless destabilizer expectations are statistically consistent with zero."""
    num_circuits = 4
    num_measured = 4
    num_shots = 4096

    benchmark = CliffordVolume(
        qubits=5,
        num_circuits=num_circuits,
        num_measured_stabilizers=num_measured,
        seed=42,
    )
    benchmark.generate_circuits()
    benchmark.run(
        device=AerSimulator(
            method="stabilizer",
            seed_simulator=42,
        ),
        num_shots=num_shots,
    )

    result = benchmark.analyze()

    destabilizers = np.asarray(
        result["destabilizer_expectation_values"]
    )
    average_destabilizers = np.asarray(
        result["average_destabilizer_expectation_values"]
    )

    # A zero-expectation Pauli has standard error at most 1/sqrt(shots).
    # Eight standard errors gives a robust bound across the 16 measurements.
    assert np.all(
        np.abs(destabilizers) < 8 / np.sqrt(num_shots)
    )
    assert np.all(
        np.abs(average_destabilizers)
        < 8 / np.sqrt(num_measured * num_shots)
    )


def test_expectation_value_applies_negative_pauli_phase():
    """A negative Pauli phase reverses the unsigned expectation value."""
    positive, positive_shots = CliffordVolume._expectation_value(
        {"00": 900, "10": 100},
        "IZ",
    )
    negative, negative_shots = CliffordVolume._expectation_value(
        {"00": 900, "10": 100},
        "-IZ",
    )

    assert positive_shots == 1000
    assert negative_shots == 1000
    assert np.isclose(positive, 0.8)
    assert np.isclose(negative, -0.8)


def test_expectation_value_keeps_pauli_and_qcmet_qubit_order():
    """Pauli labels and QCMet count keys use the same qubit positions."""
    iz_expectation, iz_shots = CliffordVolume._expectation_value(
        {"00": 900, "10": 100},
        "IZ",
    )
    zi_expectation, zi_shots = CliffordVolume._expectation_value(
        {"00": 900, "01": 100},
        "ZI",
    )

    assert iz_shots == 1000
    assert zi_shots == 1000
    assert np.isclose(iz_expectation, 0.8)
    assert np.isclose(zi_expectation, 0.8)

def test_generator_mode_selects_tableau_generators(monkeypatch):
    """Selected observables come from the sampled Clifford tableau."""
    benchmark = CliffordVolume(
        qubits=5,
        num_circuits=1,
        num_measured_stabilizers=4,
        seed=7,
    )
    clifford = benchmark._sample_random_clifford()

    monkeypatch.setattr(
        benchmark,
        "_sample_clifford_ensemble",
        lambda: [clifford],
    )

    benchmark.generate_circuits()

    def normalized_label(label):
        """Remove an optional leading positive phase."""
        return label.removeprefix("+")

    stabilizer_labels = {
        normalized_label(label)
        for label in clifford.to_labels(mode="S")
    }
    destabilizer_labels = {
        normalized_label(label)
        for label in clifford.to_labels(mode="D")
    }

    generated_stabilizers = {
        normalized_label(label)
        for label in benchmark.experiment_data.loc[
            benchmark.experiment_data["measurement_type"] == "stabilizer",
            "pauli_label",
        ]
    }
    generated_destabilizers = {
        normalized_label(label)
        for label in benchmark.experiment_data.loc[
            benchmark.experiment_data["measurement_type"] == "destabilizer",
            "pauli_label",
        ]
    }

    assert generated_stabilizers <= stabilizer_labels
    assert generated_destabilizers <= destabilizer_labels
    assert len(generated_stabilizers) == 4
    assert len(generated_destabilizers) == 4