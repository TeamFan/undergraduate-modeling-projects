# Medical-supply depot location and helicopter routing

Southwest Petroleum University Mathematical Modelling Contest 2023, Problem A (team entry, third prize).

[Read PDF](https://teamfan.github.io/undergraduate-modeling-projects/medical-depot-routing.pdf) · [GitHub](report/main.pdf) · [Problem statement](data/problem_A.pdf) · [LaTeX](report/main.tex)

## The choice of depot for hospital deliveries

Ziyang hospital minimises the sum of direct distances to Sichuan's 21 designated hospitals. The total is 3,847.95 km. A spherical vertex test gives a resultant of 0.73483 against a threshold of one. From Ziyang, a single closed tour requires 2,505.49 km, exceeding the 2,000 km range of a Mi-26. The shortest feasible plan uses two aircraft.

The ranking changes when cargo deteriorates in transit. We minimise kilometres flown and kilograms lost using the same demand, range and capacity limits throughout. Loss follows the 30 tabulated rates to four decimal places.

| Depot and criterion | Flights | Distance (km) | Loss (kg) | Last delivery (min) |
|---|---:|---:|---:|---:|
| Ziyang, minimum distance | 2 | 2,593.74 | 432.80 | 385.18 |
| Ziyang, nearest normalised ideal | 3 | 2,898.12 | 54.66 | 192.68 |
| Ziyang, minimum loss | 10 | 5,163.90 | 7.74 | 117.64 |
| Chengdu, best joint score of 47 sites | 3 | 2,831.25 | 53.53 | 210.46 |
| East of Chengdu, local search | 3 | 2,836.25 | 51.67 | 208.42 |

At Ziyang, the [68 efficient pairs](results/q3_tradeoff.csv) include a three-aircraft plan that saves 87.37% of estimated loss for 11.74% more flight distance. The shortest plan relies on extrapolation after 300 minutes. Even if the loss fraction remains at 12% beyond that point, the three-aircraft plan saves 80.15% at the same mileage premium.

We compare all [47 sites](results/q4_candidates.csv) using common distance and loss scales. [Chengdu](results/q4_route_detail.csv) saves both kilometres and cargo over the Ziyang compromise. A continuous search from the best grid point leads to [104.2304°E, 30.6217°N](results/q4_local_route_detail.csv). The routes minimise the common score at that coordinate. Across 1,139 flight sequences derived from the 270 retained plans, the feasible score is within 2 × 10⁻⁸ of the [continuous location lower bound](results/results_q4.json). Other stop orders remain possible outside this family.

## Delivery window

With the mileage of the Ziyang compromise, 40 of 47 sites can finish deliveries within the 300 minutes in the loss table. At 15 minutes per stop this falls to 25. The [stop allowances](results/q4_stop_budget.csv) and [timed routes](results/q4_timed_routes.csv) distinguish a common distance cap from the original commitments at Chengdu and the eastern site. At zero stop time the grid site at 104.50°E, 30.75°N minimises loss among the 47 within that mileage, using three aircraft and losing 46.33 kg. The contest comparison uses zero stop time throughout.

## Calculation

- [Geometry and loss model](code/model.py) compute great-circle distances, tangent gradients and the fitted exponent.
- [Route search](code/routes.cpp) computes minimum tours by subset dynamic programming and combines nondominated elementary routes into disjoint covers. [Experiment code](code/exact.py) evaluates the manifests independently from their stop sequences.
- [Sensitivity calculations](code/further_analysis.py) compare the vertex result with genetic search and the route optimum with savings, 2-opt and relocation moves.
- The [fleet schedule](results/q2_fleet_size.csv), [range and load scenarios](results/q2_range_payload.csv), [alternative loss laws](results/q3_loss_law.csv), [loss continuations](results/q3_continuation.csv), [joint site search](results/q4_joint.csv) and [unloading delays](results/q4_service_delays.csv) give the inputs to the report tables.

## Reproduction

Run from this directory with Python, NumPy, pandas, xlrd and a C++17 compiler. The compiler defaults to `c++` and can be set using `CXX`. The calculation reads the three original workbooks in [data](data/). The route tests compare the algorithm with exhaustive permutations and flight splits on 36 small instances and check stop budgets and timed routes on 24 more. The [location calculation](code/location.py) also has a small-instance check against feasible scores at nine depots.

```sh
python3 code/test_routes.py
python3 code/run_all.py --tables-only
```

To render the figures, run `python3 code/run_all.py` with pdfLaTeX, PGFPlots, standalone and pdftoppm available. Compile the report with `latexmk -cd -pdf report/main.tex`.
