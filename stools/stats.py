#
#   2023 - 2026 Fabian Jankowski
#   Statistics helper functions.
#

import numpy as np


def get_iqr(data, axis):
    """
    Compute the interquartile range.

    Parameters
    ----------
    data: np.array
        The input data as numpy float array.

    Returns
    -------
    iqr: float
        The interquartile range.
    """

    q25, q75 = np.nanpercentile(data, [25.0, 75.0], axis=axis)

    iqr = q75 - q25

    return iqr


def get_robust_std(data, axis, mode="Gaussian"):
    """
    Compute the robust standard deviation using the IQR.

    Parameters
    ----------
    data: np.array
        The input data.
    mode: str
        The underlying distribution to assume when computing the robust standard deviation.

    Returns
    -------
    sr: float
        The robust standard deviation.
    """

    iqr = get_iqr(data, axis=axis)

    if mode == "Gaussian":
        fact = 0.7413
    elif mode == "Rice":
        fact = 0.9183
    elif mode == "Exponential":
        fact = 0.9102
    else:
        raise RuntimeError("Distribution not known: {0}".format(mode))

    sr = fact * iqr

    return sr
