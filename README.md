# Undergraduate modelling and scientific-computing projects

Five projects from my B.Sc. in Information and Computing Sciences at Southwest Petroleum University (2021–2025), covering facility location and vehicle routing, stochastic supply planning, parallel option pricing, tomographic reconstruction and compositional data analysis. Each folder contains the code, numerical results, figures and a report with its LaTeX source. The contest projects also include their data files.

My [bachelor's thesis on thyroid cancer recurrence](https://github.com/TeamFan/thyroid-cancer-recurrence) is in a separate repository.

| Project | Setting | Methods | Report |
|---|---|---|---|
| [medical-warehouse-location](medical-warehouse-location/) | SWPU modelling contest 2023, Problem A (team, third prize) | Spherical vertex condition, subset dynamic programming, Pareto route covers, joint location and routing | [PDF](medical-warehouse-location/report/main.pdf) |
| [supplier-selection-planning](supplier-selection-planning/) | CUMCM 2021 Problem C (training exercise, 2023) | Order-size forecasts, exact supplier count on scenarios, integer reservations, inventory feedback | [PDF](supplier-selection-planning/report/main.pdf) |
| [mpi-black-scholes](mpi-black-scholes/) | Course project, Large-Scale Scientific Computing (2024) | MPI block streams, conditional Monte Carlo for Asian calls, Crank–Nicolson and gamma convergence, scaling | [PDF](mpi-black-scholes/report/main.pdf) |
| [radon-reconstruction](radon-reconstruction/) | Course project, Scientific Computing Applications (2024) | Numerical rank, detector footprints, LSQR, Tikhonov and TV with held-out rays | [PDF](radon-reconstruction/report/main.pdf) |
| [ancient-glass-composition](ancient-glass-composition/) | CUMCM 2022 Problem C (training exercise, 2023) | Log-ratios, exact tests, held-out artefact classification, Ward clustering, whole-object resampling | [PDF](ancient-glass-composition/report/main.pdf) |

## Requirements

- Python 3.9 with the pinned packages in [`requirements.txt`](requirements.txt). The `mpich` wheel provides `mpiexec` for the MPI project, so no system MPI is needed.
- The depot and tomography calculations use a C++17 compiler. Rendering the depot plots also uses pdfLaTeX, standalone, PGFPlots and pdftoppm.
- Compiling the reports uses a TeX distribution with pdfLaTeX and `latexmk`.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing the results

Run the commands below from the repository root. The project folders give data sources, parameter settings and links to the results. Scaling times depend on the machine and the process layout.

| Project | Command |
|---|---|
| medical-warehouse-location | `python medical-warehouse-location/code/run_all.py` |
| supplier-selection-planning | `python supplier-selection-planning/code/run_all.py` |
| | `python supplier-selection-planning/code/supplementary.py` |
| | `python supplier-selection-planning/code/planning.py` |
| | `python supplier-selection-planning/code/support.py` |
| | `python supplier-selection-planning/code/feedback.py` |
| | `python supplier-selection-planning/code/service.py` |
| mpi-black-scholes | `python mpi-black-scholes/code/asian_study.py` |
| | `python mpi-black-scholes/code/experiments.py` |
| | `python mpi-black-scholes/code/refinement.py` |
| | `python mpi-black-scholes/code/benchmark.py` |
| | `python mpi-black-scholes/code/diagnostics.py` |
| | `python mpi-black-scholes/code/comparisons.py` |
| radon-reconstruction | `python radon-reconstruction/code/run_all.py` |
| ancient-glass-composition | `python ancient-glass-composition/code/run_all.py` |
| | `python ancient-glass-composition/code/artefacts.py` |

## Building the reports

```bash
cd <project>/report && latexmk -pdf main.tex
```

Figures are read from `../results/figures/`, so the reports build from the committed results without rerunning the code.

## Repository layout

```text
<project>/
├── README.md        # main results, contents, report item → output file
├── code/            # scripts (run_all.py or equivalent)
├── data/            # input data (contest attachments where applicable)
├── results/         # CSV/JSON and figures (PDF + PNG)
└── report/          # main.tex and compiled main.pdf
```
