"""QCMet benchmarks module.

This module contains all benchmarks implemented in QCMet.
"""

from .base_benchmark import BaseBenchmark
from .benchmark_collection import BenchmarkCollection
from .circuit_execution_quality_metrics import (
    CliffordLinearXEB,
    LinearXEB,
    MirroredCircuits,
    QuantumVolumeFixedQubits,
    UpperBoundOnVD,
)
from .gate_execution_quality_metrics import (
    GST,
    CliffordRB,
    CycleBenchmarking,
    InterleavedRB,
    OverUnderRotationAngle,
)
from .qubit_quality_metrics import T1, T2, IdleQubitOscillationFrequency
from .well_studied_task_execution_quality_metrics import (
    QFT,
    VQE,
    HamiltonianSimulation,
    QScoreSingleInstance,
    Simulation1DFermiHubbard,
    VQE1DFermiHubbard,
)

__all__ = [
    "BaseBenchmark",
    "CliffordRB",
    "CycleBenchmarking",
    "InterleavedRB",
    "OverUnderRotationAngle",
    "QFT",
    "GST",
    "HamiltonianSimulation",
    "Simulation1DFermiHubbard",
    "VQE",
    "MirroredCircuits",
    "VQE1DFermiHubbard",
    "QScoreSingleInstance",
    "QuantumVolumeFixedQubits",
    "T1",
    "IdleQubitOscillationFrequency",
    "T2",
    "UpperBoundOnVD",
    "BenchmarkCollection",
    "CliffordLinearXEB",
    "LinearXEB"
]

__version__ = "0.1.0"