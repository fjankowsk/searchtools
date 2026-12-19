#
#   2023 - 2026 Fabian Jankowski
#   Plot a DM trial - time diagram from PRESTO's prepsubband output.
#

import argparse
import glob
import os.path
import sys

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
from presto import infodata
from scipy.ndimage import uniform_filter1d
from tqdm import tqdm

from stools.stats import get_robust_std, running_median


def parse_args():
    """
    Parse the commandline arguments.

    Returns
    -------
    args: populated namespace
        The commandline arguments.
    """

    parser = argparse.ArgumentParser(
        description="Plot a DM trial - time diagram from PRESTO's prepsubband output.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "-c",
        "--convolve",
        type=int,
        dest="convolve",
        default=None,
        metavar=("samples"),
        help="Convolve the time series with a boxcar kernel of this width in samples.",
    )

    parser.add_argument(
        "-l",
        "--loop",
        dest="loop",
        action="store_true",
        default=False,
        help="Loop over the data in the time domain and output the individual dynamic spectra.",
    )

    parser.add_argument(
        "--markfile",
        type=str,
        dest="markfile",
        default=None,
        metavar=("filename"),
        help="A CSV file with timestamps to highlight.",
    )

    parser.add_argument(
        "-o",
        "--output",
        dest="output",
        action="store_true",
        default=False,
        help="Output plots to file rather than to screen.",
    )

    parser.add_argument(
        "--tscrunch",
        type=int,
        dest="tscrunch",
        default=None,
        metavar=("factor"),
        help="Decimate the data in time by this factor.",
    )

    parser.add_argument(
        "--window",
        type=float,
        dest="window",
        default=30.0,
        metavar=("seconds"),
        help="Time window of the running median in seconds.",
    )

    args = parser.parse_args()

    return args


def check_args(args):
    """
    Sanity check the commandline arguments.

    Parameters
    ----------
    args: populated namespace
        The commandline arguments.
    """

    # convolve
    if args.convolve is not None:
        if args.convolve >= 2:
            pass
        else:
            print(f"Convolve setting invalid: {args.convolve}")
            sys.exit(1)

    # markfile
    if args.markfile is not None:
        if not os.path.isfile(args.markfile):
            print(f"Markfile is invalid: {args.markfile}")
            sys.exit(1)


def main():
    args = parse_args()
    check_args(args)

    # exclude the zerodm files
    all_files = glob.glob("prepsub_DM*.dat")
    zerodm_files = glob.glob("prepsub_DM0.*.dat")

    files = [item for item in all_files if item not in zerodm_files]
    files = sorted(files)
    print("Number of files: {0}".format(len(files)))

    _data = np.fromfile(files[0], dtype=np.float32)
    print("Number of time samples: {0}".format(_data.shape[0]))

    if args.tscrunch is not None:
        assert _data.shape[0] % args.tscrunch == 0

    total = np.zeros(shape=(len(files), _data.shape[0]), dtype=np.float32)
    print("Total array shape: {0}".format(total.shape))

    # info file
    info_file = os.path.splitext(files[0])[0] + ".inf"
    info = infodata.infodata(info_file)
    tsamp = info.dt
    print("Sampling time: {0:.2f} ms".format(tsamp * 1e3))

    # markfile
    if args.markfile is not None:
        markfile = pd.read_csv(args.markfile)
        markfile.info()
        print(markfile.to_string())

    # running median window length
    print(f"Running median window length: {args.window} s")
    rparams = {"window": int(np.ceil(args.window / tsamp))}

    # boxcar convolution kernel
    if args.convolve is not None:
        print(
            "Boxcar convolution kernel width: {1:.2f} ms ({0} samples)".format(
                args.convolve, args.convolve * tsamp * 1e3
            )
        )

    dms = np.empty(len(files), dtype=np.float64)

    for i, file in enumerate(tqdm(files)):
        _temp = np.fromfile(file, dtype=np.float32)

        # subtract a running median from each time series
        _temp -= running_median(_temp, params=rparams)

        if args.convolve is not None:
            # boxcar convolve
            _temp = uniform_filter1d(_temp, size=args.convolve, mode="nearest")

        total[i, :] = _temp

        # save dm
        info_file = os.path.splitext(file)[0] + ".inf"
        info = infodata.infodata(info_file)
        dms[i] = info.DM

    # sort by increasing dm
    _idxs = np.argsort(dms)
    dms = dms[_idxs]
    total = total[_idxs, :]

    if args.tscrunch is not None:
        # average time samples
        tsamp *= args.tscrunch
        total = total.reshape(total.shape[0], -1, args.tscrunch)
        total = np.mean(total, axis=-1)
        print("Time integrated to: {0:.2f} ms".format(tsamp * 1e3))

    figsize = (10.4, 7.4)

    fig, axs = plt.subplots(
        figsize=figsize,
        nrows=6,
        ncols=1,
        sharex=False,
        sharey=False,
        gridspec_kw={
            "height_ratios": [0.2, 0.2, 0.2, 0.2, 1, 0.08],
            "hspace": 0,
        },
    )

    plot_range = np.arange(total.shape[1]) * tsamp

    idxs = [total.shape[0] - 1, total.shape[0] // 2, 0]

    min_y = 0
    max_y = 0

    for i, idx in enumerate(idxs):
        # convert to s/n
        _mean = np.mean(total[idx, :])
        _rstd = get_robust_std(total[idx, :], axis=None)
        snr1d = (total[idx, :] - _mean) / _rstd

        _min_y = np.min(snr1d)
        _max_y = np.max(snr1d)

        if _min_y < min_y:
            min_y = _min_y

        if _max_y > max_y:
            max_y = _max_y

        axs[i].plot(plot_range, snr1d, color="black", zorder=3)
        axs[i].set_ylabel("{0:.1f} DM".format(dms[idx]))
        if i > 0:
            axs[i].sharex(axs[0])
            axs[i].sharey(axs[0])

    _pad = 0.05 * (max_y - min_y)
    assert _pad >= 0
    axs[0].set_ylim(min_y - _pad, max_y + _pad)

    _ampmax = np.max(total, axis=0)
    axs[3].plot(plot_range, _ampmax, color="C0", zorder=3)
    axs[3].set_ylabel("Max")
    axs[3].sharex(axs[0])

    bin_width_x = tsamp
    bin_width_y = abs(dms[1] - dms[0])

    # check that the dm step is always the same
    assert np.all(np.isclose(np.abs(np.diff(dms)), bin_width_y))

    # convert to s/n
    _mean = np.mean(total)
    _rstd = get_robust_std(total, axis=None)
    snr2d = (total - _mean) / _rstd

    extent = (
        0 - 0.5 * bin_width_x,
        (snr2d.shape[1] - 1) * bin_width_x + 0.5 * bin_width_x,
        dms[0] - 0.5 * bin_width_y,
        dms[-1] + 0.5 * bin_width_y,
    )

    # colour scale selection
    vmin = np.min(snr2d)
    vmax = 0.75 * np.max(snr2d)
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax, clip=True)

    _im = axs[4].imshow(
        snr2d, cmap="Greys", aspect="auto", extent=extent, origin="lower", norm=norm
    )

    fig.colorbar(_im, cax=axs[5], orientation="horizontal")

    # add contour to make significant peaks easier visible
    levels = np.linspace(0.5, 0.95, 6) * np.max(snr2d)
    axs[4].contour(
        snr2d,
        levels=levels,
        cmap="viridis",
        origin="lower",
        extent=extent,
        antialiased=True,
    )

    # highlight markfile entries
    if args.markfile is not None:
        for i in range(len(markfile.index)):
            axs[4].axvline(
                x=markfile.loc["toa_s_since_start", i],
                color="tab:red",
                ls="dashed",
                zorder=7,
            )

    axs[4].set_ylabel("Trial DM")
    axs[4].sharex(axs[0])

    axs[5].set_xlabel("Time (s)")
    axs[5].set_ylabel("S/N")

    fig.align_ylabels()

    fig.tight_layout()

    # entire timeline
    fig.savefig("candidate_fdmt_all.png", bbox_inches="tight", dpi=300)

    if args.loop:
        # step through the data
        window = 30.0  # seconds
        t0 = 0
        t1 = t0 + window
        pbar = tqdm(
            total=plot_range[-1],
            bar_format="{l_bar}{bar}| {n:.0f}/{total:.0f} [{elapsed}<{remaining}]",
        )

        while t1 < plot_range[-1]:
            axs[4].set_xlim(t0, t1)
            fig.canvas.draw()
            fig.savefig(
                f"candidate_fdmt_start_{t0:.1f}s.png", bbox_inches="tight", dpi=300
            )
            t0 = t1
            t1 = t0 + window
            pbar.update(window)

        pbar.update(plot_range[-1] - pbar.n)
        pbar.close()

    if not args.output:
        # reset zoom for interactive display
        axs[4].set_xlim(0, plot_range[-1])
        fig.canvas.draw()
        plt.show()

    print("All done.")


if __name__ == "__main__":
    main()
