#
#   2023 - 2026 Fabian Jankowski
#   Statistics helper functions.
#

import numpy as np
import pandas as pd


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


def running_median(t_data, params):
    """
    Calculate a running median across the data.

    Parameters
    ----------
    t_data: ~np.array
        The data to be analysed.
    params: dict
        Additional parameters for the processing.

    Returns
    -------
    rmedian: ~np.array
        The running median.
    """

    data = np.copy(t_data)

    if "window" in params:
        window = params["window"]
    else:
        window = 20

    if "win_type" in params:
        win_type = params["win_type"]
    else:
        win_type = None

    df = pd.DataFrame(data, columns=["data"])
    rmedian = (
        df["data"]
        .rolling(center=True, min_periods=1, window=window, win_type=win_type)
        .median()
        .to_numpy()
    )

    return rmedian
