"""Simultaneous Randomised Benchmarking crosstalk (addressability) metric.

The metric quantifies how much the error rate of a set of qubits degrades
when neighbouring qubits are active (i.e. not idle) at the same time,
and whether the additional error is correlated between subsets.
It therefore measures crosstalk.

The protocol follows Phys. Rev. Lett. 109, 240504 (2012),
generalised from single qubits to arbitrary disjoint qubit subsets.

Three families of numbers are produced:

- the isolated error per Clifford of each subset, obtained from a standard
  Clifford RB decay measured while every other subset idles;
- the simultaneous error per Clifford of each subset, obtained from the same
  random Clifford sequence (i.e., active).
- a correlation parameter for each pair of subsets, obtained from the decay of
  the joint Pauli-Z parity observable, which vanishes identically when the
  noise acting on the two subsets is a tensor product.
"""

from __future__ import annotations

from itertools import combinations
from typing import TYPE_CHECKING, Any, Dict, List, Sequence, Tuple

if TYPE_CHECKING:
    from pathlib import Path

    from qcmet.core import FileManager

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.quantum_info import Clifford, random_clifford

from qcmet.benchmarks import BaseBenchmark
from qcmet.utils.rb_decay import error_per_clifford, exponential_decay, fit_rb_decay


class SimultaneousRB(BaseBenchmark):
    """Implements the simultaneous randomised benchmarking crosstalk metric.

    The register is partitioned into disjoint subsets. For every sequence
    length and every random seed the class emits

    - one simultaneous circuit in which each subset executes its own
    independent random Clifford sequence in parallel, and
    - one isolated circuit per subset, in which only that subset executes its
      sequence and every other subset idles.

    The isolated and simultaneous circuits for a given seed reuse the *same*
    random Clifford sequences, so the only difference between them is the
    presence of gates on the spectator subsets. This common-random-number
    pairing removes the sampling noise that would otherwise dominate the
    difference of two independently estimated error rates.

    All circuits measure the whole register, so readout is identical in the
    isolated and simultaneous cases and the metric isolates gate-induced
    crosstalk rather than differences in readout conditions.

    Attributes:
        labels (List[str]): One label per subset, derived from the physical
            qubit indices, e.g. ``"q0"`` or ``"q2_3"``.

    """

    def __init__(
        self,
        sequence_lengths: List[int],
        subsets: Sequence[Sequence[int]],
        circuits_per_sequence_length: int = 10,
        seed: int | None = None,
        save_path: str | Path | FileManager | None = None,
    ):
        """Initialize the simultaneous randomised benchmark.

        Args:
            sequence_lengths (List[int]): The numbers of random Clifford gates in
                each benchmark sequence.
            subsets (Sequence[Sequence[int]]): Disjoint groups of physical qubit
                indices that are benchmarked against each other, for example
                ``[[0], [1]]`` for two single qubits or ``[[0, 1], [2, 3]]`` for
                two qubit pairs. At least two subsets must be supplied.
            circuits_per_sequence_length (int): The number of random seeds
                generated for each sequence length. Each seed produces one
                simultaneous circuit and one isolated circuit per subset.
            seed (int, optional): Seed for the random Clifford sampling, used to make
                circuit generation reproducible. Defaults to None.
            save_path (str | Path | FileManager | None, optional): Directory path to
                save results. Defaults to None.

        Raises:
            ValueError: If fewer than two subsets are given, if a subset is empty,
                if the subsets are not disjoint, or if a qubit index is not a
                non-negative int.

        """
        subsets = [list(subset) for subset in subsets]

        if len(subsets) < 2:
            raise ValueError(
                "At least two qubit subsets are required to measure crosstalk."
            )
        flat: List[int] = []
        for subset in subsets:
            if len(subset) == 0:
                raise ValueError("Qubit subsets must not be empty.")
            if not all(isinstance(qb, (int, np.integer)) for qb in subset):
                raise ValueError("Qubits indices must be int")
            if any(qb < 0 for qb in subset):
                raise ValueError("Invalid number of qubits specified")
            flat.extend(subset)
        if len(set(flat)) != len(flat):
            raise ValueError("Qubit subsets must be disjoint.")
        flat = [int(qb) for qb in flat]
        subsets = [[int(qb) for qb in subset] for subset in subsets]

        super().__init__("SimultaneousRB", qubits=flat, save_path=save_path)

        self.config["sequence_lengths"] = sorted(
            int(sequence_length) for sequence_length in sequence_lengths
        )
        self.config["circuits_per_sequence_length"] = circuits_per_sequence_length
        self.config["subsets"] = subsets
        self.config["seed"] = seed

        self.labels: List[str] = ["q" + "_".join(str(qb) for qb in s) for s in subsets]
        self.config["subset_labels"] = self.labels

        # Position of each subset inside the compact register handed back to
        # BaseBenchmark.generate_circuits, which routes compact index i onto the
        # physical qubit self.qubits[i].
        index = {qb: i for i, qb in enumerate(flat)}
        self._positions: List[List[int]] = [[index[qb] for qb in s] for s in subsets]

    # circuit generation

    @property
    def subsets(self) -> List[List[int]]:
        """Physical qubit indices of each benchmarked subset.

        Returns:
            List[List[int]]: The disjoint qubit subsets.

        """
        return self.config["subsets"]

    @property
    def pairs(self) -> List[Tuple[int, int]]:
        """Index pairs of subsets for which a correlation parameter is computed.

        Returns:
            List[Tuple[int, int]]: All unordered pairs of subset indices.

        """
        return list(combinations(range(len(self.subsets)), 2))

    def _random_sequence(
        self, num_qubits: int, sequence_length: int
    ) -> Dict[str, Any]:
        """Draw a random Clifford sequence together with its inverting Clifford.

        Elements are sampled uniformly from the ``num_qubits``-qubit Clifford
        group, which is a unitary 2-design and therefore twirls the noise into a
        depolarizing channel, giving a single exponential decay.

        Args:
            num_qubits (int): Width of the subset the sequence acts on.
            sequence_length (int): Number of random Clifford elements in the
                sequence.

        Returns:
            Dict[str, Any]: Dictionary with key 'layers', the list of Clifford
                element circuits, and key 'inverse', the circuit implementing
                the inverse of their product.

        """
        total = Clifford(QuantumCircuit(num_qubits))
        layers = []
        for _ in range(sequence_length):
            element = random_clifford(num_qubits, seed=self._rng)
            layers.append(element.to_circuit())
            total = total.compose(element)
        return {"layers": layers, "inverse": total.adjoint().to_circuit()}

    def _build_circuit(
        self,
        sequences: List[Dict[str, Any]],
        active: Sequence[int],
        sequence_length: int,
    ) -> QuantumCircuit:
        """Assemble one benchmarking circuit on the compact register.

        Args:
            sequences (List[Dict[str, Any]]): One random sequence per subset, as
                returned by ``_random_sequence``.
            active (Sequence[int]): Indices of the subsets that are active. Subsets
                that are not listed idle for the whole circuit.
            sequence_length (int): Number of random Clifford elements in the
                sequence.

        Returns:
            QuantumCircuit: Circuit of ``self.num_qubits`` qubits, layer separated
            by barriers, ending in a measurement of the whole register.

        """
        q_reg = QuantumRegister(self.num_qubits, name="q")
        circ = QuantumCircuit(q_reg)
        for layer in range(sequence_length):
            for k in active:
                circ.compose(
                    sequences[k]["layers"][layer],
                    qubits=self._positions[k],
                    inplace=True,
                )
            circ.barrier()
        for k in active:
            circ.compose(
                sequences[k]["inverse"], qubits=self._positions[k], inplace=True
            )
        circ.measure_all()
        return circ

    def _generate_circuits(self):
        """Generate the isolated and simultaneous randomised benchmarking circuits.

        For each sequence length and each random seed:
            1. Draw an independent random Clifford sequence for every subset,
               together with its inverting Clifford.
            2. Build one circuit in which all subsets run their sequence in parallel.
            3. Build one circuit per subset in which only that subset runs its
               sequence, reusing the sequence drawn in step 1.

        Returns:
            List[Dict]: Each dict contains:
                'circuit' (QuantumCircuit): The benchmark circuit.
                'sequence_length' (int): The number of random Clifford elements
                    in the sequence.
                'mode' (str): Either 'isolated' or 'simultaneous'.
                'active' (str): Subset label of active qubits, or 'all'.
                'seq_id' (int): Index of the random seed, shared by the isolated
                    and simultaneous circuits built from the same sequences.

        """
        self._rng = np.random.default_rng(self.config["seed"])
        data = []
        all_subsets = range(len(self.subsets))
        for sequence_length in self.config["sequence_lengths"]:
            for seq_id in range(self.config["circuits_per_sequence_length"]):
                sequences = [
                    self._random_sequence(len(subset), sequence_length)
                    for subset in self.subsets
                ]

                data.append(
                    self._circ_with_metadata_dict(
                        self._build_circuit(
                            sequences, all_subsets, sequence_length
                        ),
                        sequence_length=sequence_length,
                        mode="simultaneous",
                        active="all",
                        seq_id=seq_id,
                    )
                )
                for k in all_subsets:
                    data.append(
                        self._circ_with_metadata_dict(
                            self._build_circuit(sequences, [k], sequence_length),
                            sequence_length=sequence_length,
                            mode="isolated",
                            active=self.labels[k],
                            seq_id=seq_id,
                        )
                    )
        return data

    # estimators

    @staticmethod
    def _survival(probabilities: Dict[str, float], positions: Sequence[int]) -> float:
        """Marginal probability that the given qubits all return outcome zero.

        Args:
            probabilities (Dict[str, float]): Outcome probabilities keyed by
                bitstring, where character i corresponds to qubit i.
            positions (Sequence[int]): Compact indices of the subset.

        Returns:
            float: Marginal survival probability of the subset.

        """
        total = 0.0
        for bits, prob in probabilities.items():
            bits = bits.replace(" ", "")
            if all(bits[i] == "0" for i in positions):
                total += prob
        return total

    @staticmethod
    def _parity(probabilities: Dict[str, float], positions: Sequence[int]) -> float:
        """Estimate the expectation value of the Pauli-Z parity over the given qubits.

        This estimates the Pauli transfer matrix eigenvalue of the tensor
        product of Z operators on ``positions``. Under a tensor product noise
        channel the eigenvalue of a joint observable factorises into the product
        of the eigenvalues of its parts, which is what the correlation parameter
        tests for.

        Args:
            probabilities (Dict[str, float]): Outcome probabilities keyed by
                bitstring, where character i corresponds to qubit i.
            positions (Sequence[int]): Compact indices to take the parity over.

        Returns:
            float: Expectation value in [-1, 1].

        """
        total = 0.0
        for bits, prob in probabilities.items():
            bits = bits.replace(" ", "")
            weight = sum(int(bits[i]) for i in positions)
            total += prob * (-1.0) ** weight
        return total

    # analysis

    def _add_estimator_columns(self) -> None:
        """Add per-subset survival and parity columns to experiment_data."""
        self.measurements_to_probabilities()
        probabilities = self._experiment_data["meas_prob"]

        for label, positions in zip(self.labels, self._positions, strict=True):
            self._experiment_data[f"p_surv_{label}"] = probabilities.apply(
                lambda x, pos=positions: self._survival(x, pos)
            )
            self._experiment_data[f"parity_{label}"] = probabilities.apply(
                lambda x, pos=positions: self._parity(x, pos)
            )
        for i, j in self.pairs:
            joint = self._positions[i] + self._positions[j]
            key = f"parity_{self.labels[i]}|{self.labels[j]}"
            self._experiment_data[key] = probabilities.apply(
                lambda x, pos=joint: self._parity(x, pos)
            )

    def _fit_all(self) -> None:
        """Fit every survival and parity decay and store the fits in self.fits."""
        data = self._experiment_data
        simultaneous = data[data["mode"] == "simultaneous"]

        self.fits: Dict[str, Dict[str, Any]] = {
            "isolated": {},
            "simultaneous": {},
            "parity": {},
        }
        for label, subset in zip(self.labels, self.subsets, strict=True):
            isolated = data[(data["mode"] == "isolated") & (data["active"] == label)]
            column, floor = f"p_surv_{label}", 1 / 2 ** len(subset)
            self.fits["isolated"][label] = fit_rb_decay(isolated, column, floor)
            self.fits["simultaneous"][label] = fit_rb_decay(simultaneous, column, floor)
            self.fits["parity"][label] = fit_rb_decay(
                simultaneous, f"parity_{label}", 0.0
            )
        for i, j in self.pairs:
            key = f"{self.labels[i]}|{self.labels[j]}"
            self.fits["parity"][key] = fit_rb_decay(simultaneous, f"parity_{key}", 0.0)

    def _correlation(self, label_i: str, label_j: str) -> Tuple[float, float]:
        """Compute the correlation parameter of a pair of subsets.

        Args:
            label_i (str): Label of the first subset.
            label_j (str): Label of the second subset.

        Returns:
            Tuple[float, float]: The correlation parameter
                alpha_ij - alpha_i * alpha_j and its standard error.

        """
        parity = self.fits["parity"]
        fit_i, fit_j = parity[label_i], parity[label_j]
        joint = parity[f"{label_i}|{label_j}"]
        value = joint["alpha"] - fit_i["alpha"] * fit_j["alpha"]
        stderr = np.sqrt(
            joint["alpha_stderr"] ** 2
            + (fit_j["alpha"] * fit_i["alpha_stderr"]) ** 2
            + (fit_i["alpha"] * fit_j["alpha_stderr"]) ** 2
        )
        return value, float(stderr)

    def _analyze(self):
        """Analyze measurements to obtain the crosstalk metrics.

        Survival probabilities are taken on each subset and fitted
        separately for the isolated and the simultaneous circuits, giving an
        error per Clifford for each case. The difference gives the
        addressability error of that subset. Pauli-Z parity decays measured on
        the simultaneous circuits give the correlation parameter of each pair of
        subsets.

        Returns:
            dict: {
              'qubits': List[int],
              'subsets': {label: List[int]},
              'IsolatedEPC': {label: float},
              'SimultaneousEPC': {label: float},
              'AddressabilityError': {label: float},
              'AddressabilityRatio': {label: float},
              'CorrelationParameter': {'labelA|labelB': float},
              'alpha': {'isolated': ..., 'simultaneous': ..., 'parity': ...},
              'uncertainties': {...},
              'fit_result': {...}
            }

        """
        self._add_estimator_columns()
        self._fit_all()
        subsets = dict(zip(self.labels, self.subsets, strict=True))

        def epc(mode):
            return {
                label: error_per_clifford(self.fits[mode][label]["alpha"], len(subset))
                for label, subset in subsets.items()
            }

        def epc_stderr(mode):
            # d(EPC)/d(alpha) has magnitude (d - 1) / d
            return {
                label: (1 - 1 / 2 ** len(subset))
                * self.fits[mode][label]["alpha_stderr"]
                for label, subset in subsets.items()
            }

        isolated, simultaneous = epc("isolated"), epc("simultaneous")
        isolated_err, simultaneous_err = (
            epc_stderr("isolated"),
            epc_stderr("simultaneous"),
        )
        correlation = {
            f"{self.labels[i]}|{self.labels[j]}": self._correlation(
                self.labels[i], self.labels[j]
            )
            for i, j in self.pairs
        }

        self.run_id = self.file_manager.run_id if self.file_manager else None

        return {
            "qubits": list(self.qubits),
            "subsets": subsets,
            "IsolatedEPC": isolated,
            "SimultaneousEPC": simultaneous,
            "AddressabilityError": {k: simultaneous[k] - isolated[k] for k in subsets},
            "AddressabilityRatio": {
                k: simultaneous[k] / isolated[k] if isolated[k] > 0 else float("nan")
                for k in subsets
            },
            "CorrelationParameter": {k: value for k, (value, _) in correlation.items()},
            "alpha": {
                mode: {k: fit["alpha"] for k, fit in fits.items()}
                for mode, fits in self.fits.items()
            },
            "uncertainties": {
                "IsolatedEPC": isolated_err,
                "SimultaneousEPC": simultaneous_err,
                "AddressabilityError": {
                    k: float(np.hypot(isolated_err[k], simultaneous_err[k]))
                    for k in subsets
                },
                "CorrelationParameter": {
                    k: stderr for k, (_, stderr) in correlation.items()
                },
            },
            "fit_result": {
                mode: {
                    k: {
                        "fitted_parameters": fit["fitted_parameters"],
                        "parameter_covariance": fit["parameter_covariance"],
                    }
                    for k, fit in fits.items()
                }
                for mode, fits in self.fits.items()
            },
        }

    def _plot(self, axes):
        """Plot isolated and simultaneous survival decays for every subset.

        Isolated decays are drawn with open circles and dashed fits, simultaneous
        decays with crosses and solid fits. A visible gap between the two curves
        for a subset is the signature of crosstalk.

        Args:
            axes (matplotlib.axes.Axes): Axes to draw the plots on.

        Returns:
            matplotlib.legend.Legend: Legend for the plot.

        """
        max_sequence_length = max(self.config["sequence_lengths"])
        fit_xxs = np.linspace(0, max_sequence_length, 500)
        colours = [f"C{i}" for i in range(len(self.labels))]

        for label, colour in zip(self.labels, colours, strict=True):
            for context, marker, style in (
                ("isolated", "o", "--"),
                ("simultaneous", "x", "-"),
            ):
                fit = self.fits[context][label]
                axes.plot(
                    fit["sequence_lengths"],
                    fit["mean"],
                    linestyle="",
                    marker=marker,
                    markerfacecolor="none",
                    c=colour,
                    label=f"{label} {context}",
                )
                axes.plot(
                    fit_xxs,
                    exponential_decay(fit_xxs, *fit["fitted_parameters"]),
                    linestyle=style,
                    c=colour,
                )

        smallest = min(len(subset) for subset in self.subsets)
        axes.set_xlim((0, max_sequence_length))
        axes.set_ylim((1 / 2**smallest - 0.05, 1.02))
        axes.set_xlabel(r"$\text{Sequence Length}, m$")
        axes.set_ylabel("Survival Probability, $p_0$")

        return axes.legend()
