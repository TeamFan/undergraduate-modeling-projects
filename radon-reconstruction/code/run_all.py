"""Reproduce every table, figure and number of the report.

    python code/run_all.py            # sweep, spectral analysis, supplementary runs, figures
    python code/run_all.py figures    # redraw the figures from results/

The matched-data control and binned reconstructions use the same phantom arrays.
The masked paths require a C++17 compiler and run sequentially."""

import sys
import time

import ablations
import figures
import path_length
import selected_figure
import selection
import spectral
import sweep

if __name__ == "__main__":
    t0 = time.time()
    if len(sys.argv) == 1:
        sweep.main()
        spectral.main()
        ablations.main()
        selection.main()
        path_length.main()
    elif sys.argv[1:] != ["figures"]:
        raise SystemExit("usage: python code/run_all.py [figures]")
    figures.main()
    selected_figure.main()
    print(f"total {time.time() - t0:.0f} s")
