# `scripts/` — tooling around the runs

The repository keeps experiment material in three places, by what it does:

| Folder | What it is | Commit-checked |
|---|---|---|
| [`../experiments/`](../experiments/) | The code that runs, and that training and the runners import: trial runners, simulators, arms, metrics, scorers. | yes |
| `scripts/` (this folder) | The tooling around those runs: launching them, scoring them, making tables and figures. | no |
| [`../results/`](../results/) | What the runs recorded. | no (recorded files are never edited) |

The commit-first checks cover `hermes/` and `experiments/` only. `scripts/` sits outside them, and the reorganization kept it that way. Code that a runner or a test imports belongs in `experiments/`. A script that is run by hand, reads results or writes tables and figures belongs here.

| Folder | What is in it |
|---|---|
| [`exp5/`](exp5/) | The Experiment 5 (FeRRy) campaign. `launch.py` turns each stage into runs of `python -m experiments.exp4.runner_main`; `params.toml` holds its settings; `exp5.sh` and `exp5.cmd` start it with the right interpreter. `scoring.py`, `paper_tables.py`, `paper_figures.py` and the other scripts score the runs and write the paper's tables and figures. The procedure is in [`../docs/experiments/exp5/Experiment_5_Reproducibility_Guide.md`](../docs/experiments/exp5/Experiment_5_Reproducibility_Guide.md). |
| [`exp4/`](exp4/) | `exp4_analysis.py`, `exp4_figure.py` and `exp4_figure_layer1.py`: analysis and figures for the recorded Exp 4 results. |
| [`exp3/`](exp3/) | `reslice.py` and `reslice2.py`: re-slice an Exp 3 results file by regime and budget tightness. |

The scripts in `exp3/` and `exp4/` read a results folder through a path written in the script. Check it points at your copy before running.

Run Exp 5 scripts from the repository root.
