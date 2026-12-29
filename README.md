# SearchTools: Tools for manipulating search mode data #

[![GitHub issues](https://img.shields.io/badge/issue_tracking-GitHub-blue.svg)](https://github.com/fjankowsk/searchtools/issues/)
[![License - MIT](https://img.shields.io/pypi/l/fitpdf.svg)](https://github.com/fjankowsk/searchtools/blob/master/LICENSE)

This repository contains tools to manipulate time domain search mode data. This is relevant for pulsar or fast radio burst (FRB) data analysis.

## Author ##

The software is primarily developed and maintained by Fabian Jankowski. For more information, feel free to contact me via: fabian.jankowski at cnrs-orleans.fr.

## Installation ##

The easiest and recommended way to install the software is via the Python command `pip` directly from the `searchtools` GitHub software repository. For instance, to install the master branch of the code, use the following command:  
`pip install git+https://github.com/fjankowsk/searchtools.git@master`

This will automatically install all dependencies. Depending on your Python installation, you might want to replace `pip` with `pip3` in the above command.

## Usage ##

```console
$ stools-align-lanes -h
usage: stools-align-lanes [-h] files [files ...]

Time align and frequency splice search mode data.

positional arguments:
  files       Names of search mode data files to process.

optional arguments:
  -h, --help  show this help message and exit

This program time-aligns and splices frequency sub-band data together. It works for SIGPROC filterbank files, where each sub-band or lane contains a fraction of the total bandwidth. The resulting data are written to the merged.fil file. The time alignment is performed with better than sampling-time precision using Fourier shifting.
```

```console
$ stools-convert-data -h
usage: stools-convert-data [-h] [-m start end] [-o filename] [--plot] [--rfi] [--rmedian] [--tscrunch factor] [--overlap seconds] [--2dcorr] [--zdot] file

Convert PSRFITS to SIGPROC filterbank data.

positional arguments:
  file                  Filename of PSRFITS file to process.

optional arguments:
  -h, --help            show this help message and exit
  -m start end, --mask start end
                        Mask the static frequency range given in MHz from start to end inclusive. Can use several times to specify multiple
                        frequency ranges. (default: None)
  -o filename, --output filename
                        Name of the output SIGPROC filerbank file. (default: converted.fil)
  --plot                Display the data at each step. (default: False)
  --rfi                 Perform RFI excision. (default: False)
  --rmedian             Remove a running median from the data in each channel to flatten the baseline and bandpass. (default: False)
  --tscrunch factor     Decimate the data in time by this factor. (default: None)
  --overlap seconds     Overlap adjacent gulps by this many seconds (automatic for --rmedian and --2dcorr, 0 to disable). (default: None)
  --2dcorr              Remove the NenuFAR 6 minute analogue re-pointing jumps by cross-correlating with a 2D impulse template. (default: False)
  --zdot                Apply the zdot zero-DM filter. (default: False)
```

For example, `stools-convert-data --overlap 10 observation.fits` reads 50-second
gulps starting at 0, 40, 80 seconds and so on. Cleaning uses the entire gulp.
The output switches from one gulp to the next halfway through the overlap,
so each sample is written once.

By default, the overlap covers the running median window with `--rmedian`
or the widest dispersed impulse with `--2dcorr`. The larger width wins when
both are enabled. Other conversions use disjoint gulps unless you specify
`--overlap`. Each half of the overlap rounds up to a whole output time bin.
With `--tscrunch`, only an incomplete final bin is dropped.

```console
$ stools-fix-chunks -h
usage: stools-fix-chunks [-h] [--mode {default,parkes}] files [files ...]

Fix multi-chunk contiguous PSRFITS search mode data.

positional arguments:
  files                 Names of search mode data files to process.

optional arguments:
  -h, --help            show this help message and exit
  --mode {default,parkes}
                        Operating mode. In 'default' mode, it recomputes the starting time by advancing it by the given NSUBOFFS offsets and
                        resets NSUBOFFS to zero. In 'parkes' mode, it only resets the NSUBOFFS values to zero. (default: default)

This program fixes time-tagging issues in multi-chunk, contiguous PSRFITS search mode data. Contiguous search mode data can be split into several files (data chunks), where the second and further files are identified by non-zero values of the NSUBOFFS keyword in the SUBINT HDU, which specifies the subint offset from the start of the first file. Later files carry the starting time of the first file. Processing software is expected to advance the starting time of the later files by the NSUBOFFS amount. However, in practice, this does not work in DSPSR (May 2026).

This program fixes the issue by advancing the starting times of the later files by their NSUBOFFS amounts and resetting their NSUBOFFS values to zero. Each file in the fixed multi-chunk dataset has NSUBOFFS = 0, but now has fully consecutive starting times as given by STT_IMJD, STT_SMJD, and STT_OFFS.

Select the operating mode depending on your data.
* Use the 'default' mode if the telescope backend advances the NSUBOFFS value, but keeps the high-resolution time stamp (STT_IMJD, STT_SMJD, and STT_OFFS) from the first file. This is the case for NRT data.

* Use the 'parkes' mode if the telescope backend advances BOTH the high-resolution multi-chunk time stamp AND the NSUBOFFS value. This is the case for Parkes UWL / Medusa data.
```

```console
$ stools-plot-fdmt-prepsub -h
usage: stools-plot-fdmt-prepsub [-h] [-c samples] [-l] [-o] [--tscrunch factor] [--window seconds]

Plot a DM trial - time diagram from PRESTO's prepsubband output.

optional arguments:
  -h, --help            show this help message and exit
  -c samples, --convolve samples
                        Convolve the time series with a boxcar kernel of this width in samples. (default: None)
  -l, --loop            Loop over the data in the time domain and output the individual dynamic spectra. (default: False)
  -o, --output          Output plots to file rather than to screen. (default: False)
  --tscrunch factor     Decimate the data in time by this factor. (default: None)
  --window seconds      Time window of the running median in seconds. (default: 30.0)
```

```console
$ stools-plot-search -h
usage: stools-plot-search [-h] [-o]

Plot single pulse search output.

optional arguments:
  -h, --help    show this help message and exit
  -o, --output  Output plots to file rather than to screen. (default: False)
```

```console
$ stools-truncate-rows -h
usage: stools-truncate-rows [-h] --nrows value files [files ...]

Truncate PSRFITS search mode data.

positional arguments:
  files          Names of search mode data files to process.

optional arguments:
  -h, --help     show this help message and exit
  --nrows value  The number of the data rows to retain in the output files. (default: None)

This program truncates PSRFITS search mode data to a given number of sub:nrows of samples, specified on the command line.

This is useful for time-aligned data that differ in row count due to subtle offsets in backend process or thread synchronisation when a stop command is received. The program truncates all input files to the same number of rows so that they can be processed. A common task is to truncate all frequency lanes to the same nrows to splice them together.
```
