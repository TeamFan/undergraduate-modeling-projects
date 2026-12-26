# Undergraduate modelling and scientific computing

Five projects on routing, production planning, parallel computation,
inverse problems and compositional data. Each project page links the
results to the code and gives the commands for that experiment.

| Project | Setting | Report |
| --- | --- | --- |
| [Medical supplies and helicopter routes](medical-warehouse-location/) | 2023 university modelling contest, Problem A, team entry | [PDF](medical-warehouse-location/report/main.pdf) · [Download](https://github.com/TeamFan/undergraduate-modeling-projects/raw/refs/heads/main/medical-warehouse-location/report/main.pdf) · [TeX](medical-warehouse-location/report/main.tex) |
| [Supplier selection and carrier allocation](supplier-selection-planning/) | 2023 training project on CUMCM 2021, Problem C | [PDF](supplier-selection-planning/report/main.pdf) · [Download](https://github.com/TeamFan/undergraduate-modeling-projects/raw/refs/heads/main/supplier-selection-planning/report/main.pdf) · [TeX](supplier-selection-planning/report/main.tex) |
| [Parallel option pricing with MPI](mpi-black-scholes/) | Large-scale scientific computing, 2024 | [PDF](mpi-black-scholes/report/main.pdf) · [Download](https://github.com/TeamFan/undergraduate-modeling-projects/raw/refs/heads/main/mpi-black-scholes/report/main.pdf) · [TeX](mpi-black-scholes/report/main.tex) |
| [Sparse-view Radon reconstruction](radon-reconstruction/) | Scientific computing applications, 2024 | [PDF](radon-reconstruction/report/main.pdf) · [Download](https://github.com/TeamFan/undergraduate-modeling-projects/raw/refs/heads/main/radon-reconstruction/report/main.pdf) · [TeX](radon-reconstruction/report/main.tex) |
| [Chemical composition of ancient glass](ancient-glass-composition/) | 2023 training project on CUMCM 2022, Problem C | [PDF](ancient-glass-composition/report/main.pdf) · [Download](https://github.com/TeamFan/undergraduate-modeling-projects/raw/refs/heads/main/ancient-glass-composition/report/main.pdf) · [TeX](ancient-glass-composition/report/main.tex) |

The [BibTeX file](CITATION.bib) contains one entry per report. The
[bachelor's thesis on thyroid cancer recurrence](https://github.com/TeamFan/thyroid-cancer-recurrence)
has its own repository.

## Reading and reproducing the reports

Each project includes the LaTeX source, report figures and numerical
results. To compile a report with pdfLaTeX and latexmk, use its project
directory in the path below. For example, from this repository root run

```bash
latexmk -cd -pdf radon-reconstruction/report/main.tex
```

The [reference environment](requirements.txt) uses Python 3.9.
To reproduce the numerical work, install the packages in a separate
environment with `python -m pip install -r requirements.txt` and follow
the commands in the individual project folders.

- Depot routing and tomography use a C++17 compiler.
- Drawing the depot maps also uses pdfLaTeX, standalone, PGFPlots and
  pdftoppm.
- Only the parallel pricing benchmarks require an MPI launcher.
  The reference environment uses MPICH and mpi4py.

The two CUMCM studies use the original [2021](https://www.mcm.edu.cn/html_cn/node/90d223833c1eb50f899aa096a66c6896.html)
and [2022](https://www.mcm.edu.cn/html_cn/node/388239ded4b057d37b7b8e51e33fe903.html)
contest data. The hospital locations, demand and loss rates come from
the [university contest attachments](medical-warehouse-location/data/).
