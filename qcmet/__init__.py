"""QCMet module.

QCMet provides a collection of metrics and benchmarks for quantum
computers.
"""


from .benchmarks import (
    GST,
    QFT,
    T1,
    T2,
    VQE,
    BenchmarkCollection,
    CliffordLinearXEB,
    CliffordRB,
    CycleBenchmarking,
    HamiltonianSimulation,
    IdleQubitOscillationFrequency,
    InterleavedRB,
    LinearXEB,
    MirroredCircuits,
    OverUnderRotationAngle,
    QScoreSingleInstance,
    QuantumVolumeFixedQubits,
    Simulation1DFermiHubbard,
    UpperBoundOnVD,
    VQE1DFermiHubbard,
)
from .core import FileManager
from .devices import (
    AerSimulator,
    IdealSimulator,
    NoisySimulator,
    QiskitDevice,
)

__all__ = [
    "FileManager",
    "QuantumVolumeFixedQubits",
    "QFT",
    "GST",
    "HamiltonianSimulation",
    "Simulation1DFermiHubbard",
    "VQE",
    "VQE1DFermiHubbard",
    "QScoreSingleInstance",
    "CliffordRB",
    "CycleBenchmarking",
    "OverUnderRotationAngle",
    "FileManager",
    "QiskitDevice",
    "NoisySimulator",
    "IdealSimulator",
    "AerSimulator",
    "T1",
    "T2",
    "InterleavedRB",
    "MirroredCircuits",
    "IdleQubitOscillationFrequency",
    "UpperBoundOnVD",
    "CliffordLinearXEB",
    "LinearXEB",
    "BenchmarkCollection",
]

__version__ = "0.1.0"