#
#   Coherent 1D cross-correlation along the time axis across frequency channels.
#

import numpy as np


def _next_fft_len(n):
    """Smallest power-of-two FFT length >= n."""
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def cross_correlate_1d(x, h, mode="same"):
    """Coherent 1D cross-correlation summed across frequency channels.

    Computes ``sum_c (x[c] ⋆ h[c])`` along the time axis (axis 1) for 2D
    frequency-time arrays ``x`` and ``h`` using a single inverse FFT after
    summing the per-channel cross-spectra coherently.

    Parameters
    ----------
    x : np.ndarray, 2D
        Input array of shape ``(nchan, nsamp)``.
    h : np.ndarray, 2D
        Template array of shape ``(nchan, ntemp)``.
    mode : str
        ``'full'``, ``'same'``, or ``'valid'`` (matching ``np.correlate``).

    Returns
    -------
    out : np.ndarray, 1D
        Coherently summed 1D cross-correlation along the time axis.
    """
    x = np.asarray(x)
    h = np.asarray(h)

    if x.ndim != 2 or h.ndim != 2:
        raise ValueError(
            f"Expected 2D arrays (nchan, nsamp), got x.ndim={x.ndim}, h.ndim={h.ndim}"
        )
    if x.shape[0] != h.shape[0]:
        raise ValueError(
            f"Channel counts must match, got x:{x.shape[0]}, h:{h.shape[0]}"
        )
    if mode not in ("full", "same", "valid"):
        raise ValueError(f"Unsupported mode: {mode!r}. Use 'full', 'same', or 'valid'.")

    nsamp = x.shape[1]
    ntemp = h.shape[1]
    full_len = nsamp + ntemp - 1
    n_fft = _next_fft_len(full_len)

    is_complex = np.iscomplexobj(x) or np.iscomplexobj(h)
    if is_complex:
        xf = np.fft.fft(x, n=n_fft, axis=1)
        hf = np.fft.fft(h, n=n_fft, axis=1)
        cross_spectrum = np.sum(xf * np.conj(hf), axis=0)
        full = np.fft.ifft(cross_spectrum, n=n_fft)
    else:
        xf = np.fft.rfft(x, n=n_fft, axis=1)
        hf = np.fft.rfft(h, n=n_fft, axis=1)
        cross_spectrum = np.sum(xf * np.conj(hf), axis=0)
        full = np.fft.irfft(cross_spectrum, n=n_fft)

    # Order lags identically to np.correlate(x[c], h[c], mode='full'):
    # lags go from -(ntemp - 1) to +(nsamp - 1).
    lags = np.arange(-(ntemp - 1), nsamp) % n_fft
    full = full[lags]

    if mode == "full":
        return full
    if mode == "same":
        out_len = max(nsamp, ntemp)
        start = (full_len - out_len) // 2
        return full[start : start + out_len]
    # mode == "valid"
    out_len = max(nsamp, ntemp) - min(nsamp, ntemp) + 1
    start = min(nsamp, ntemp) - 1
    return full[start : start + out_len]


def normalized_cross_correlate_1d(x, h, eps=1e-12):
    """Normalized coherent 1D cross-correlation |r(t)| along the time axis.

    Evaluates the exact zero-frequency-shift slice of the 2D normalized
    cross-correlation between FT-order arrays ``x`` and ``h`` without
    introducing frequency-domain edge effects.

    For each time offset, ``x`` is normalized over the overlapping elements
    using the exact overlap sample count (avoiding edge-padding bias), while
    ``h`` is zero-meaned and unit-normed globally.

    Parameters
    ----------
    x : np.ndarray, 2D
        Input array of shape ``(nchan, nsamp)``.
    h : np.ndarray, 2D
        Template array of shape ``(nchan, ntemp)``. The template centre is
        assumed to be at index ``ntemp // 2``.
    eps : float
        Minimum local norm threshold below which correlation is set to 0.

    Returns
    -------
    normcorr : np.ndarray, 1D
        Absolute normalized cross-correlation of shape ``(nsamp,)``.
    """
    x = np.asarray(x, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)

    if x.ndim != 2 or h.ndim != 2:
        raise ValueError(
            f"Expected 2D arrays (nchan, nsamp), got x.ndim={x.ndim}, h.ndim={h.ndim}"
        )
    if x.shape[0] != h.shape[0]:
        raise ValueError(
            f"Channel counts must match, got x:{x.shape[0]}, h:{h.shape[0]}"
        )

    nchan, nsamp = x.shape
    ntemp = h.shape[1]
    h_mid = ntemp // 2

    h_zero = h - np.mean(h)
    h_norm = np.linalg.norm(h_zero)
    if h_norm <= eps:
        return np.zeros(nsamp, dtype=np.float64)
    h_unit = h_zero / h_norm

    n_fft = _next_fft_len(nsamp + ntemp - 1)
    # Lag for output index idx (h[:, h_mid] overlaid on x[:, idx]) is idx - h_mid.
    lags = np.arange(-h_mid, nsamp - h_mid) % n_fft

    xf = np.fft.rfft(x, n=n_fft, axis=1)
    x2f = np.fft.rfft(x * x, n=n_fft, axis=1)
    hf = np.fft.rfft(h_unit, n=n_fft, axis=1)
    ones_xf = np.fft.rfft(np.ones(nsamp, dtype=np.float64), n=n_fft)
    ones_hf = np.fft.rfft(np.ones(ntemp, dtype=np.float64), n=n_fft)

    corr = np.fft.irfft(np.sum(xf * np.conj(hf), axis=0), n=n_fft)[lags]
    s_sum = np.fft.irfft(np.sum(xf, axis=0) * np.conj(ones_hf), n=n_fft)[lags]
    ss_sum = np.fft.irfft(np.sum(x2f, axis=0) * np.conj(ones_hf), n=n_fft)[lags]
    n_overlap = (
        nchan * np.fft.irfft(ones_xf * np.conj(ones_hf), n=n_fft)[lags]
    )

    # Exact sample variance of x over the overlapping window (clamped >= 0).
    local_var = np.where(
        n_overlap > 0.5,
        ss_sum - (s_sum * s_sum) / np.maximum(n_overlap, 1.0),
        0.0,
    )
    local_var = np.maximum(local_var, 0.0)
    local_norm = np.sqrt(local_var)

    normcorr = np.zeros(nsamp, dtype=np.float64)
    valid = local_norm > eps
    if np.any(valid):
        # Account for the template's residual mean over partial-overlap edges.
        h_sum = np.fft.irfft(ones_xf * np.conj(np.sum(hf, axis=0)), n=n_fft)[lags]
        mean_x = np.where(n_overlap > 0.5, s_sum / np.maximum(n_overlap, 1.0), 0.0)
        centered_corr = corr - mean_x * h_sum
        normcorr[valid] = np.abs(centered_corr[valid] / local_norm[valid])
    return normcorr
