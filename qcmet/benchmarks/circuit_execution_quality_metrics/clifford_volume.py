"""Clifford Volume benchmark.

This module implements the Clifford Volume benchmark described in
https://arxiv.org/pdf/2512.19413.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, List

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import (
    Clifford,
    Pauli,
    StabilizerState,
    random_clifford,
)

from qcmet.benchmarks import BaseBenchmark

if TYPE_CHECKING:
    from pathlib import Path

    from qcmet.core import FileManager


class CliffordVolume(BaseBenchmark):
    """Clifford Volume benchmark.

    By default, the benchmark samples stabilizer and destabilizer tableau
    generators, matching the benchmark protocol. Setting
    ``observable_sampling="group"`` instead samples signed members of the full
    stabilizer group and Pauli operators outside that group. The latter mode is
    intended for reproducing the paper's expectation-value distribution study,
    where more observables than qubits may be requested.
    """

    def __init__(
        self,
        qubits: int | List[int],
        num_circuits: int = 4,
        num_measured_stabilizers: int = 4,
        observable_sampling: str = "generators",
        stabilizer_threshold: float = 1 / np.exp(1),
        destabilizer_threshold: float = 1 / (2 * np.exp(1)),
        seed: int | None = None,
        save_path: str | Path | FileManager | None = None,
    ):
        """Initialize the Clifford Volume benchmark.

        Args:
            qubits: Number of qubits or a list of qubit indices.
            num_circuits: Number of distinct uniformly sampled Clifford
                operations. The benchmark protocol uses four.
            num_measured_stabilizers: Number of stabilizer and destabilizer
                observables measured for each Clifford. The benchmark protocol
                uses four.
            observable_sampling: ``"generators"`` samples tableau generators,
                as required by the benchmark protocol. ``"group"`` samples
                full stabilizer-group members and arbitrary Pauli operators
                outside the stabilizer group, as used for the paper's
                distribution study.
            stabilizer_threshold: Lower acceptance threshold for stabilizer
                expectation values. The paper uses 1/e.
            destabilizer_threshold: Upper acceptance threshold for the
                magnitude of destabilizer expectation values. The paper uses
                1/(2e).
            seed: Random seed for reproducibility.
            save_path: Path or file manager used to save benchmark results.
        """
        if num_circuits < 1:
            raise ValueError("num_circuits must be at least 1.")
        if num_measured_stabilizers < 1:
            raise ValueError("num_measured_stabilizers must be at least 1.")
        if observable_sampling not in {"generators", "group"}:
            raise ValueError(
                "observable_sampling must be 'generators' or 'group'."
            )

        super().__init__(
            name="CliffordVolume",
            qubits=qubits,
            save_path=save_path,
        )

        self.config["num_circuits"] = num_circuits
        self.config["num_measured_stabilizers"] = num_measured_stabilizers
        self.config["observable_sampling"] = observable_sampling
        self.config["stabilizer_threshold"] = stabilizer_threshold
        self.config["destabilizer_threshold"] = destabilizer_threshold
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def _clifford_group_size(num_qubits: int) -> int:
        """Return the size of the projective n-qubit Clifford group."""
        size = 2 ** (num_qubits**2 + 2 * num_qubits)
        for index in range(1, num_qubits + 1):
            size *= 4**index - 1
        return size

    def _sample_random_clifford(self) -> Clifford:
        """Uniformly sample an n-qubit Clifford operation."""
        seed = int(
            self.rng.integers(
                low=0,
                high=2**32,
                dtype=np.uint64,
            )
        )
        return random_clifford(self.num_qubits, seed=seed)

    @staticmethod
    def _clifford_key(clifford: Clifford) -> tuple[str, ...]:
        """Return a hashable Clifford representation for duplicate detection."""
        return tuple(clifford.to_labels(mode="B"))

    def _sample_clifford_ensemble(self) -> list[Clifford]:
        """Sample distinct Clifford operations uniformly without replacement."""
        num_circuits = self.config["num_circuits"]
        group_size = self._clifford_group_size(self.num_qubits)
        if num_circuits > group_size:
            raise ValueError(
                f"Requested {num_circuits} distinct Clifford operations, but "
                f"the projective {self.num_qubits}-qubit Clifford group has "
                f"only {group_size} elements."
            )

        cliffords: list[Clifford] = []
        seen: set[tuple[str, ...]] = set()

        while len(cliffords) < num_circuits:
            clifford = self._sample_random_clifford()
            key = self._clifford_key(clifford)
            if key not in seen:
                seen.add(key)
                cliffords.append(clifford)

        return cliffords

    def _random_nonzero_mask(self) -> int:
        """Return a uniform nonzero bit mask of length ``self.num_qubits``."""
        num_bytes = (self.num_qubits + 7) // 8
        mask_limit = 1 << self.num_qubits
        while True:
            mask = int.from_bytes(
                self.rng.bytes(num_bytes),
                byteorder="little",
            ) % mask_limit
            if mask:
                return mask

    def _sample_stabilizer_group_members(
        self,
        clifford: Clifford,
        count: int,
    ) -> np.ndarray:
        """Sample distinct signed, non-identity stabilizer-group members."""
        available = 2**self.num_qubits - 1
        if count > available:
            raise ValueError(
                f"Cannot select {count} distinct non-identity stabilizers "
                f"from a {self.num_qubits}-qubit stabilizer group, which "
                f"contains {available}."
            )

        generators = [Pauli(label) for label in clifford.to_labels(mode="S")]
        selected: set[str] = set()

        while len(selected) < count:
            mask = self._random_nonzero_mask()
            product = Pauli("I" * self.num_qubits)
            for index, generator in enumerate(generators):
                if mask & (1 << index):
                    product = product.compose(generator)
            selected.add(product.to_label())

        labels = np.asarray(sorted(selected), dtype=str)
        return self.rng.choice(labels, size=count, replace=False)

    def _sample_nonstabilizer_paulis(
        self,
        clifford: Clifford,
        count: int,
    ) -> np.ndarray:
        """Sample distinct unsigned Paulis outside the stabilizer group."""
        available = 4**self.num_qubits - 2**self.num_qubits
        if count > available:
            raise ValueError(
                f"Cannot select {count} distinct non-stabilizer Paulis for "
                f"{self.num_qubits} qubits; only {available} exist."
            )

        state = StabilizerState(clifford)
        symbols = np.asarray(["I", "X", "Y", "Z"])
        selected: set[str] = set()

        while len(selected) < count:
            indices = self.rng.integers(0, 4, size=self.num_qubits)
            label = "".join(symbols[indices].tolist())
            if label in selected:
                continue
            if state.expectation_value(Pauli(label)) == 0:
                selected.add(label)

        labels = np.asarray(sorted(selected), dtype=str)
        return self.rng.choice(labels, size=count, replace=False)

    def _select_observables(
        self,
        clifford: Clifford,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Select stabilizer and destabilizer observables for one Clifford."""
        count = self.config["num_measured_stabilizers"]
        mode = self.config["observable_sampling"]

        if mode == "generators":
            if count > self.num_qubits:
                raise ValueError(
                    f"Cannot select {count} distinct stabilizer and "
                    f"destabilizer generators from a {self.num_qubits}-qubit "
                    "Clifford."
                )

            stabilizer_labels = np.asarray(
                clifford.to_labels(mode="S"),
                dtype=str,
            )
            destabilizer_labels = np.asarray(
                clifford.to_labels(mode="D"),
                dtype=str,
            )
            return (
                self.rng.choice(stabilizer_labels, size=count, replace=False),
                self.rng.choice(destabilizer_labels, size=count, replace=False),
            )

        return (
            self._sample_stabilizer_group_members(clifford, count),
            self._sample_nonstabilizer_paulis(clifford, count),
        )

    def _generate_circuits(self) -> List[QuantumCircuit]:
        """Generate stabilizer and destabilizer measurement circuits."""
        circuits: list[QuantumCircuit] = []

        for circuit_index, clifford in enumerate(
            self._sample_clifford_ensemble()
        ):
            preparation_circuit = clifford.to_circuit()
            stabilizers, destabilizers = self._select_observables(clifford)

            for measurement_type, labels in (
                ("stabilizer", stabilizers),
                ("destabilizer", destabilizers),
            ):
                for observable_index, label in enumerate(labels):
                    pauli = Pauli(label)
                    measurement_circuit = self._pauli_measurement_circuit(
                        preparation_circuit,
                        pauli,
                    )
                    circuits.append(
                        self._circ_with_metadata_dict(
                            measurement_circuit,
                            circuit_index=circuit_index,
                            observable_index=observable_index,
                            measurement_type=measurement_type,
                            pauli_label=pauli.to_label(),
                        )
                    )

        return circuits

    def _pauli_measurement_circuit(
        self,
        preparation_circuit: QuantumCircuit,
        pauli: Pauli,
    ) -> QuantumCircuit:
        """Prepare the Clifford state and measure a signed Pauli observable."""
        if len(pauli) != self.num_qubits:
            raise ValueError(
                f"Pauli acts on {len(pauli)} qubits, but the benchmark "
                f"circuit has {self.num_qubits} qubits."
            )

        measurement_circuit = QuantumCircuit(self.num_qubits)
        measurement_circuit.compose(
            preparation_circuit,
            qubits=range(self.num_qubits),
            inplace=True,
        )
        measurement_circuit.barrier()

        for qubit in range(self.num_qubits):
            has_x = bool(pauli.x[qubit])
            has_z = bool(pauli.z[qubit])

            if has_x and not has_z:
                measurement_circuit.h(qubit)
            elif has_x and has_z:
                measurement_circuit.sdg(qubit)
                measurement_circuit.h(qubit)

        measurement_circuit.measure_all()
        return measurement_circuit

    @staticmethod
    def _expectation_value(
        counts: dict[str, int],
        pauli_label: str,
    ) -> tuple[float, int]:
        """Calculate a signed Pauli expectation value from measurement counts."""
        sign = -1.0 if pauli_label.startswith("-") else 1.0

        # QCMet's current result representation exposes measurement bits in
        # the opposite order to Pauli.to_label().
        pauli_string = pauli_label.lstrip("+-")[::-1]

        total_shots = sum(counts.values())
        if total_shots == 0:
            raise ValueError("Cannot calculate an expectation from empty counts.")

        weighted_sum = 0
        for outcome, count in counts.items():
            bitstring = outcome.replace(" ", "")
            if len(bitstring) != len(pauli_string):
                raise ValueError(
                    "Measurement bitstring and Pauli label have incompatible "
                    f"lengths: {bitstring!r} and {pauli_label!r}."
                )

            eigenvalue = 1
            for bit, operator in zip(bitstring, pauli_string, strict=True):
                if operator != "I" and bit == "1":
                    eigenvalue *= -1
            weighted_sum += eigenvalue * count

        return sign * weighted_sum / total_shots, total_shots

    def _measurement_statistics(
        self,
        measurement_type: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return expectation values, standard errors, and shot counts."""
        num_circuits = self.config["num_circuits"]
        num_measured = self.config["num_measured_stabilizers"]

        measurements = self.experiment_data[
            self.experiment_data["measurement_type"] == measurement_type
        ]
        if "observable_index" in measurements.columns:
            measurements = measurements.sort_values(
                ["circuit_index", "observable_index"]
            )
        elif "circuit_index" in measurements.columns:
            measurements = measurements.sort_values("circuit_index")

        expected_count = num_circuits * num_measured
        if len(measurements) != expected_count:
            raise ValueError(
                f"Expected {expected_count} {measurement_type} measurements, "
                f"received {len(measurements)}."
            )

        values_and_shots = [
            self._expectation_value(counts, pauli_label)
            for counts, pauli_label in zip(
                measurements["circuit_measurements"],
                measurements["pauli_label"],
                strict=True,
            )
        ]

        expectations = np.asarray(
            [value for value, _ in values_and_shots],
            dtype=float,
        ).reshape(num_circuits, num_measured)
        shot_counts = np.asarray(
            [shots for _, shots in values_and_shots],
            dtype=float,
        ).reshape(num_circuits, num_measured)
        standard_deviations = np.sqrt(
            np.maximum(0.0, 1.0 - expectations**2) / shot_counts
        )
        return expectations, standard_deviations, shot_counts

    def _analyze(self) -> dict[str, Any]:
        """Analyze Clifford Volume stabilizer measurement results."""
        num_measured = self.config["num_measured_stabilizers"]

        stabilizers, stabilizer_std, stabilizer_shots = (
            self._measurement_statistics("stabilizer")
        )
        destabilizers, destabilizer_std, destabilizer_shots = (
            self._measurement_statistics("destabilizer")
        )

        stabilizer_worst_case = (
            stabilizers - 2 * stabilizer_std
            >= self.config["stabilizer_threshold"]
        )
        destabilizer_worst_case = (
            np.abs(destabilizers) + 2 * destabilizer_std
            <= self.config["destabilizer_threshold"]
        )

        average_stabilizers = np.mean(stabilizers, axis=1)
        average_destabilizers = np.mean(destabilizers, axis=1)
        average_stabilizer_std = (
            np.sqrt(np.sum(stabilizer_std**2, axis=1)) / num_measured
        )
        average_destabilizer_std = (
            np.sqrt(np.sum(destabilizer_std**2, axis=1)) / num_measured
        )

        stabilizer_average = (
            average_stabilizers - 5 * average_stabilizer_std
            >= self.config["stabilizer_threshold"]
        )
        destabilizer_average = (
            np.abs(average_destabilizers) + 5 * average_destabilizer_std
            <= self.config["destabilizer_threshold"]
        )

        protocol_compliant_shot_count = bool(
            np.all(stabilizer_shots >= 512)
            and np.all(destabilizer_shots >= 512)
        )

        return {
            "stabilizer_expectation_values": stabilizers.tolist(),
            "destabilizer_expectation_values": destabilizers.tolist(),
            "stabilizer_standard_deviations": stabilizer_std.tolist(),
            "destabilizer_standard_deviations": destabilizer_std.tolist(),
            "average_stabilizer_expectation_values": (
                average_stabilizers.tolist()
            ),
            "average_destabilizer_expectation_values": (
                average_destabilizers.tolist()
            ),
            "average_stabilizer_standard_deviations": (
                average_stabilizer_std.tolist()
            ),
            "average_destabilizer_standard_deviations": (
                average_destabilizer_std.tolist()
            ),
            "stabilizer_worst_case_pass": stabilizer_worst_case.tolist(),
            "destabilizer_worst_case_pass": destabilizer_worst_case.tolist(),
            "stabilizer_average_pass": stabilizer_average.tolist(),
            "destabilizer_average_pass": destabilizer_average.tolist(),
            "protocol_compliant_shot_count": protocol_compliant_shot_count,
            "passes": bool(
                np.all(stabilizer_worst_case)
                and np.all(destabilizer_worst_case)
                and np.all(stabilizer_average)
                and np.all(destabilizer_average)
            ),
        }
