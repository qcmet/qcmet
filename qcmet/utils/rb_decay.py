"""rb_decay.py.

This module provides the decay fitting shared by the randomised benchmarking metrics.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
from scipy.optimize import curve_fit


def exponential_decay(sequence_length, alpha, a0, b0):
    """Exponential decay fit function.

    Args:
        sequence_length (series): Number of random Clifford gates in a sequence.
        alpha (float): decay fitting parameter.
        a0 (float): amplitude fitting parameter.
        b0 (float): baseline fitting parameter.

    Returns:
        ndarray: fitting function datapoints.

    """
    return a0 * alpha**sequence_length + b0


def fit_rb_decay(frame, column: str, floor: float) -> Dict[str, Any]:
    """Average an estimator over circuits and fit an exponential decay to it.

    Args:
        frame (pandas.DataFrame): Rows of experiment_data to fit, with a
            'sequence_length' column.
        column (str): Column holding the per-circuit estimator.
        floor (float): Expected asymptotic value of the estimator, used as the
            initial guess for the baseline and to set its bounds.

    Returns:
        Dict[str, Any]: Dictionary with the sorted sequence lengths, the averaged
        estimator, the fitted parameters, the covariance matrix, the decay
        parameter and its standard error.

    """
    averaged = frame.groupby("sequence_length")[column].mean().sort_index()
    sequence_lengths = averaged.index.to_numpy(dtype=float)
    mean = averaged.to_numpy(dtype=float)

    lower = (0.0, 0.0, min(floor, 0.0) - 0.1)
    upper = (1.0, 1.0 - floor + 1e-9, floor + 0.1)
    p0 = (0.99, max(mean[0] - floor, 1e-3), floor)
    popt, pcov = curve_fit(
        exponential_decay,
        sequence_lengths,
        mean,
        p0=np.clip(p0, lower, upper),
        bounds=(lower, upper),
        maxfev=20000,
    )
    return {
        "sequence_lengths": sequence_lengths,
        "mean": mean,
        "fitted_parameters": popt,
        "parameter_covariance": pcov,
        "alpha": float(popt[0]),
        "alpha_stderr": float(np.sqrt(np.abs(pcov[0, 0]))),
    }


def error_per_clifford(alpha: float, num_qubits: int) -> float:
    """Convert a decay parameter into an average error per Clifford.

    Args:
        alpha (float): Fitted decay parameter.
        num_qubits (int): Number of qubits the sequence acts on.

    Returns:
        float: Error per Clifford, (d - 1)(1 - alpha) / d with d = 2**num_qubits.

    """
    d = 2**num_qubits
    return (d - 1) * (1 - alpha) / d
