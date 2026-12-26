# Parallel Monte Carlo and finite-difference pricing in the Black–Scholes model

Course project in Large-Scale Scientific Computing Infrastructure, 2024.

[Report](report/main.pdf) · [Download PDF](https://github.com/TeamFan/undergraduate-modeling-projects/raw/refs/heads/main/mpi-black-scholes/report/main.pdf) · [LaTeX](report/main.tex) · [Numerical results](results/)

## Pricing and precision

The main contracts have spot 50, strike 52, interest rate 5% and volatility 30%. Asian calls use 252 equally spaced observations over each maturity.

- **European call.** Crank–Nicolson with two implicit half-steps agrees with the analytical prices to within 0.00004 over maturities of one to four years. At a fixed ratio of eight spatial intervals per time step, [joint mesh refinement](results/cn_joint.csv) gives gamma orders of 0.98 for two initial half-steps and 1.98 for four.
- **Arithmetic Asian call.** For the one-year contract, integrating the exercise error along the log-geometric factor and subtracting two centred polynomial controls gives 3.08940899 with a standard error of 0.0000000102. The estimate uses 80 independent batches of 16,384 paths. The [estimator comparison](results/asian_controls.csv) includes a four-year maturity and a strike of 65.
- **Cost.** On the one-year, strike-52 contract, the conditional estimator has a batch standard deviation of 9.09 × 10⁻⁸, compared with 1.78 × 10⁻³ for the geometric control. Median [serial batch times](results/asian_cost.csv) are 0.214 and 0.030 seconds respectively.
- **Scaling.** The conventional path kernel reaches 3.49× speed-up on eight processes with eight million paths. The complete job reaches 2.67×. The [five-round timing comparison](results/scaling_intervals.csv) resamples each complete repetition, including its baseline. The two separately timed eight-rank workloads differ by about 15%.

## Reproduction

Run the following from this folder with the dependencies in [requirements.txt](../requirements.txt). The pricing identities, sample splits and conditional study can run without an MPI launcher.

```sh
python3 code/test_pricing.py
python3 code/asian_study.py
python3 code/experiments.py
python3 code/refinement.py
python3 code/diagnostics.py
python3 code/comparisons.py
latexmk -cd -pdf report/main.tex
```

The conditional study provides the independent price reference for the conventional convergence plots. The diagnostics and comparisons read the included scaling runs. To collect fresh MPI timings, run `python3 code/benchmark.py` before the diagnostics and comparisons. This measures the ordinary joint European and Asian path kernel.

```sh
mpiexec -n 8 python3 code/mpi_price.py --paths 1000000 --antithetic
mpiexec -n 3 python3 code/mpi_price.py --paths 200006 --chunk 8191 --antithetic --stream block
mpiexec -n 4 python3 code/conditional.py --paths 262144 --T 1 --K 52
```

The default stream uses a child seed per rank. With `--stream block`, the seed and global block index determine the stream, so the same path count and chunk size produce common draws across process counts. Antithetic runs divide complete pairs. The conditional solver uses block streams and returns the pooled price, standard error, sample count and analytic lower bound on rank zero.

## Results by experiment

| Quantity | Calculation | Numerical output |
|---|---|---|
| European and Asian prices | [Pricing kernels](code/bs.py), [MPI driver](code/mpi_price.py) | [Price table](results/price_table.csv) |
| Domain and time-step errors | [Diagnostics](code/diagnostics.py), [mesh refinement](code/refinement.py) | [Domain](results/cn_domain.csv), [separate refinement](results/cn_refinement.csv), [gamma](results/cn_greeks.csv), [joint refinement](results/cn_joint.csv) |
| Conventional estimators | [Replications](code/experiments.py), [comparisons](code/comparisons.py) | [Within-run errors](results/mc_variance_reduction.csv), [between-run variation](results/mc_between.csv), [correlations](results/mc_correlation.csv) |
| Conditional estimators | [Exercise threshold and moments](code/conditional.py), [independent batches](code/asian_study.py) | [Batches](results/asian_batches.csv), [contrasts and uncertainty](results/asian_controls.csv) |
| Parallel sampling | [Block allocation](code/streams.py), [tests](code/test_pricing.py) | [Fixed sample](results/merge_check.csv), [block streams](results/block_streams.csv) |
| Performance | [Benchmark](code/benchmark.py) | [Raw times](results/scaling_raw.csv), [means](results/scaling_summary.csv), [throughput](results/performance_model.csv) |
