# Composition and classification of ancient glass

[Read PDF](https://teamfan.github.io/undergraduate-modeling-projects/ancient-glass.pdf) · [GitHub](report/main.pdf) · [LaTeX](report/main.tex) · [Problem statement](data/problem_C_2022.pdf) · [Workbook](data/attachment.xlsx)

Weathering alters the oxide concentrations measured on ancient glass. Lead and barium still distinguish the two glass types in this sample.
This 2023 training project uses [CUMCM 2022, Problem C](https://www.mcm.edu.cn/html_cn/node/388239ded4b057d37b7b8e51e33fe903.html).
The workbook contains 58 classified artefacts, 69 sampling sites and eight
unknown objects. Of the 69 sites, 67 meet the oxide-total criterion.
Samples from the same object stay together during validation.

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

## Results by question

| Question | Numerical results |
| --- | --- |
| Which objects show weathering? | [Associations](results/q1_association.csv), [ordinary sites](results/q1_ordinary_sites.csv) |
| How well can the original composition be estimated? | [Held-out errors](results/q1_prediction_validation.csv), [location benchmarks](results/q1_location_benchmarks.csv), [resampling intervals](results/q1_median_reconstructions.csv) |
| How stable is the type boundary? | [Held-out margins](results/q2_heldout_margin.csv), [cluster diagnostics](results/q2_gap_statistic.csv) |
| Which type fits each unknown? | [Assignments](results/q3_unknown_classification.csv), [threshold sensitivity](results/q3_threshold_sensitivity.csv) |
| Which oxide correlations differ? | [Whole-object analysis](results/q4_ordinary_sites.csv), [site-level intervals](results/q4_bootstrap_intervals.csv) |

## Reproduction

Run both analyses from the project directory with the
[shared dependencies](../requirements.txt). The [site analysis](code/run_all.py)
uses seeds 2022 and 2023, with separate streams for the stratified site
bootstrap (2024) and classification perturbations (2025). It also runs
the [artefact analysis](code/artefacts.py), which
uses seeds 10261–10263 for ordinary-site inference, threshold perturbations
and reconstruction intervals. Both use the [composition transforms](code/composition.py).

```bash
python code/run_all.py
latexmk -cd -pdf report/main.tex
```
