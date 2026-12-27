# Sparse-view reconstruction from Radon projections

Scientific Computing Applications and Practice, June–July 2024.

[Read PDF](https://teamfan.github.io/undergraduate-modeling-projects/radon-reconstruction.pdf) · [GitHub](report/main.pdf) · [LaTeX](report/main.tex) · [Reconstruction errors](results/selection.csv)

The reconstruction experiments vary the grid resolution while holding the projection data fixed. I simulate parallel-beam scans of the digits “0038” and the Shepp–Logan phantom on a 400 × 400 grid. The detector has 143 bins per view. All methods return a 100 × 100 image for scoring against block averages of the original.

## Geometry and parameter selection

With ten views, the point projector has 1,430 rows and numerical rank 1,243 at a relative singular-value cutoff of 10⁻⁷. The discarded directions account for 73.4% of the norm of the digits and 51.1% of the norm of Shepp–Logan. A lower bound from the exact null space applies to reconstructions in the row space. The numerical projections depend on the cutoff. With 90 and 180 views both matrices have full numerical column rank, with condition numbers of 4.32 × 10⁶ and 1.44 × 10⁴.

The baseline compares filtered back-projection, LSQR, Tikhonov regularisation and total variation (TV). The [sweep](results/all_runs.csv) contains 2,940 fits to fine-grid measurements and 1,260 controls with matching projection and reconstruction geometry. The grid oracle uses the image to choose a parameter. The discrepancy rule comes within 0.01 of its mean relative error in 27 of 72 comparisons using the noise norm and 61 using the total data error. The latter requires the true image. At 1% noise the threshold based on noise alone falls below the smallest residual in the retained singular subspace for each of the nine digits scans with 5, 10 or 20 views.

To choose a TV penalty from the scan, I hide 17 bins per view, fit seven weights on the remaining measurements and select the weight with the smallest prediction error on the hidden bins. The selected fit then uses all the measurements. A primal–dual gap bounds the optimisation error of each refit.

## Reconstruction accuracy

The entries are mean relative image errors at 1% noise over three realisations. The two binned projectors integrate a pixel footprint over the detector channels. The last column averages each 2 × 2 block of the fitted image before scoring.

| Phantom | Views | Point, 100 × 100 | Binned, 100 × 100 | Binned, 200 × 200 |
|---|---:|---:|---:|---:|
| Digits | 10 | 0.2643 | 0.2275 | 0.1314 |
| Digits | 45 | 0.1115 | 0.1056 | 0.0427 |
| Digits | 180 | 0.0977 | 0.0958 | 0.0326 |
| Shepp–Logan | 10 | 0.2314 | 0.2316 | 0.1691 |
| Shepp–Logan | 45 | 0.0890 | 0.0856 | 0.0478 |
| Shepp–Logan | 180 | 0.0991 | 0.0918 | 0.0316 |

Across both noise levels (1% and 5%), the finer grid has lower image error than both coarse projectors on all 36 paired scans. The size of the gain varies with the image and the noise. For Shepp–Logan at 45 views and 5% noise, refining the binned grid lowers the error from 0.1334 to 0.1283. The study fixes relative noise at each view count, so it does not establish an optimal allocation of a fixed radiation dose.

## Reproduction

Run these commands from this directory with the [Python dependencies](../requirements.txt) and a C++17 compiler on a Unix-like system. The masked fits compile the projection kernel in a temporary directory using `CXX` (default `c++`). Spectral calculations store dense Gram matrices of up to 10,000 × 10,000 entries and require several gigabytes of memory.

```bash
python -m unittest discover -s code
python code/run_all.py
```

The plots and report can also be built directly from the archived arrays.

```bash
python code/run_all.py figures
latexmk -cd -pdf report/main.tex
```

| Calculation | Source | Numerical output |
|---|---|---|
| Discrete projector, phantoms and solvers | [tomo.py](code/tomo.py), [common.py](code/common.py) | [Example reconstructions](results/recon_examples.npz) |
| Numerical rank and spectral projections | [spectral.py](code/spectral.py) | [Dimensions](results/system_sizes.csv), [singular values](results/singular_values.csv), [discarded components](results/nullspace_bound.csv), [sparse-view residual floors](results/digits_residuals.csv), [Picard coefficients](results/picard.csv) |
| Baseline and matched controls | [sweep.py](code/sweep.py) | [Oracle](results/best_by_method.csv), [discrepancy](results/discrepancy.csv), [matched data](results/inverse_crime.csv), [LSQR paths](results/lsqr_paths.csv) |
| Windows, angle limits and convergence | [ablations.py](code/ablations.py) | [Filters](results/fbp_windows.csv), [limited angles](results/limited_angle.csv), [TV iterations](results/tv_convergence.csv), [timings](results/timing.csv) |
| Pixel footprints and masked selection | [footprint.py](code/footprint.py), [beam.cpp](code/beam.cpp), [selection.py](code/selection.py) | [Candidate scores](results/selection_path.csv), [refits and second mask](results/selection.csv), [images](results/selected_examples.npz) |
| Longer paths with two smaller weights | [path_length.py](code/path_length.py) | [Candidate scores](results/long_path.csv), [refits](results/long_refit.csv) |
| Figures | [figures.py](code/figures.py), [selected_figure.py](code/selected_figure.py) | [Plots and image panels](results/figures/) |
