# Ancient glass composition analysis (CUMCM 2022, Problem C)

Mathematical-modelling training project at Southwest Petroleum University (2023).
The [report](report/main.pdf) compares surface chemistry within glass types, estimates
unweathered compositions and assigns types to eight unknown objects.

## Results

* Among 58 artefacts, 28 of 40 Pb–Ba and six of 18 high-K objects show weathering
  (Fisher p = 0.0113). In the high-K group the six weathered objects are exactly
  those with decoration B. Ordinary-site profiles give multivariate permutation
  p-values of 0.251 and 0.062 for high-K and Pb–Ba glass.
* On the two paired objects, the median log-ratio shift yields errors of 2.81 and
  3.63 percentage points on seven major oxides. A baseline using only the
  unweathered training mean gives 1.98 and 4.42. The calibrated shift places all
  seven estimates inside the observed unweathered ranges at 25 of 26 Pb–Ba sites.
* A PbO + BaO threshold fitted separately in each of 56 leave-one-artefact-out
  folds classifies 67 of 67 sites correctly. The 4-group Ward partition describes
  chemical variation within Pb–Ba glass. No high-K cut from 2 to 5 groups meets
  the minimum group size.
* A1, A6 and A7 fall in the high-K group. The remaining five fall in Pb–Ba.
  With log-scale noise of 0.40 the threshold changes A5’s assignment in 8.91% of
  100,000 draws. The logistic model retained A5 in 2,000 of 2,000 trials.
* The largest difference in weathering-adjusted correlations between glass types
  is Fe₂O₃–CuO. With one ordinary-site profile per object the correlations are
  0.797 and −0.447. The difference has a pointwise 95% bootstrap interval of
  [0.514, 1.552].

## Contents

| Path | Content |
|---|---|
| `data/attachment.xlsx` | Contest data (sheet 1: 58 artefacts; sheet 2: 69 sampling points; sheet 3: 8 unknowns) |
| `data/problem_C_2022.pdf` | Problem statement (Chinese) |
| `code/run_all.py` | Complete analysis; writes every table and figure |
| `code/composition.py` | Shared sampling labels, closure and log-ratio transforms |
| `code/artefacts.py` | Ordinary-site inference, grouped margins, benchmarks and whole-object resampling |
| `results/` | CSV/JSON outputs; `results/figures/` PDF + PNG figures |
| `report/main.tex`, `report/main.pdf` | Report |

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r ../requirements.txt
python code/run_all.py      # about 1 minute
cd report && latexmk -pdf main.tex
```

The grouped analyses run independently with `python code/artefacts.py`.
The point analyses use seeds 2022 and 2023. Seeds 10261–10263 separate
ordinary-site inference, threshold perturbations and reconstruction intervals.

| Report item | Output file (in `results/`) |
|---|---|
| Table 1 (associations, pooled and by type) | `q1_association.csv`, `q1_association_by_type.csv`, `q1_table_*.csv` |
| Tables 2 and 9, Fig. 2 (composition by type and weathering) | `q1_composition_stats.csv`, `q1_centre_test.csv`, `figures/q1_boxplots.pdf` |
| Fig. 3, weathering shift and calibration gains | `q1_clr_shift.csv`, `q1_calibration.csv`, `figures/q1_clr_correction.pdf` |
| Table 3, Fig. 4 (test of the corrections) | `q1_correction_models.csv`, `q1_correction_plausibility.csv`, `q1_prediction_validation.csv`, `q1_weathering_direction.csv`, `figures/q1_prediction_validation.pdf` |
| Table 10 (pre-weathering predictions with 90% intervals) | `q1_pre_weathering_predictions.csv` (calibrated), `q1_pre_weathering_predictions_shift.csv` (plain shift) |
| Table 4, type rule and classifiers | `q2_separability.csv`, `q2_random_forest_importance.csv`, `q2_logistic_coefficients.csv`, `results.json` |
| Table 5, Figs. 5–6 (sub-classes) | `q2_subclasses.csv`, `q2_subclass_profiles_*.csv`, `figures/q2_dendrograms.pdf`, `figures/q2_subclasses.pdf` |
| Table 6, gap statistic, stability | `q2_rationality.csv`, `q2_gap_statistic.csv`, `q2_sensitivity.csv`, `results.json` |
| Table 7 (unknown artefacts) | `q3_unknown_classification.csv`, `q3_unknown_subclass.csv` |
| Fig. 7, Problem 4 | `q4_within_type_pairs.csv`, `q4_clr_correlation_*.csv`, `q4_correlation_differences.csv`, `q4_bootstrap_intervals.csv`, `figures/q4_correlations.pdf` |
| Table 8 (sensitivity to δ, correction estimator and C) | `q5_sensitivity_delta_C.csv` |
| Ordinary-site centre tests and partial correlations | `q1_ordinary_sites.csv`, `q4_ordinary_sites.csv` |
| Mean and geometric-centre comparisons | `q1_location_benchmarks.csv` |
| Median reconstructions with 90% resampling intervals | `q1_median_reconstructions.csv` |
| Held-out threshold and noise comparisons | `q2_heldout_margin.csv`, `q3_threshold_sensitivity.csv` |
