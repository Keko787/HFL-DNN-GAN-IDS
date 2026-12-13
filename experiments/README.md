# `experiments/` — the study index

`experiments/` holds the code that runs the studies and that training and the runners import: trial runners, simulators, arms, metrics, scorers. The commit-first checks cover it, as they cover `hermes/`. The tooling around the runs is in `scripts/`. The records are in `results/`. This page ties each study to its parts.

| Study | Code | Tooling | Results | Docs | Paper | Exercises |
|---|---|---|---|---|---|---|
| **Exp 1**: federated vs centralized at a fixed radio | [`experiments/exp1/`](exp1/), [`experiments/analysis/exp1*.py`](analysis/), [`experiments/calibration.py`](calibration.py) | the launch and link-shaping scripts in [`experiments/exp1/setup/`](exp1/setup/) | `results/exp1_chameleon*.csv` | [`docs/experiments/exp1/`](../docs/experiments/exp1/) (run guide and figures) | [`docs/papers/hermes_sec26/`](../docs/papers/hermes_sec26/) (code audit, rebuttal draft) | HERMES transport only. The clients send filler bytes, so no model trains. |
| **Exp 3**: A1 to A4 scheduler ablation | [`experiments/exp3/`](exp3/), [`experiments/analysis/exp3.py`](analysis/exp3.py) | [`scripts/exp3/`](../scripts/exp3/) | none committed (the run guide writes `results/exp3.csv`) | [`docs/experiments/exp3/`](../docs/experiments/exp3/); the figures it writes go under `docs/experiments/exp1/figures/exp3*` and are not committed | [`docs/papers/hermes_sec26/`](../docs/papers/hermes_sec26/) | HERMES's scheduler on a simulator. No model. |
| **Exp 4**: the integrated HERMES stack | [`experiments/exp4/`](exp4/), [`experiments/analysis/exp4.py`](analysis/exp4.py) | [`scripts/exp4/`](../scripts/exp4/), the `run_*.sh` files in `experiments/exp4/` | `results/exp4_*` | [`docs/experiments/exp4/`](../docs/experiments/exp4/) | none | HERMES with the NIDS model (`exp4/model_task.py`, see the overview). |
| **Exp 5**: FeRRy, Studies 5.1 to 5.15 | the Exp 4 harness (`experiments/exp4/runner_main.py`) with the FeRRy flags, [`experiments/ferrysim/`](ferrysim/), [`experiments/analysis/traces_scorer.py`](analysis/traces_scorer.py) | [`scripts/exp5/`](../scripts/exp5/) | `results/exp5/`, `results/exp5_*` | [`docs/experiments/exp5/`](../docs/experiments/exp5/), [`docs/hermes/ferry/`](../docs/hermes/ferry/) | [`docs/papers/ferry/`](../docs/papers/ferry/) | FeRRy, which lives in `hermes/`, with the NIDS model. |
| **Planner optimality**: how far the planner's plans are from the best | [`experiments/planner_optimality/`](planner_optimality/) | none | `results/planner_optimality/` | [`docs/experiments/planner_optimality/`](../docs/experiments/planner_optimality/) | none | FeRRy's route planner (`hermes/scheduler/plan/`). No model. |

The shared pieces are the trial runner and CSV log in [`runner/`](runner/), and the energy and radio priors in [`calibration.toml`](calibration.toml) with its sensitivity variants in [`calibration_sensitivity/`](calibration_sensitivity/). The design behind Exp 1, 3 and 4 is [`docs/experiments/HERMES_Experiments_Implementation_Plan.md`](../docs/experiments/HERMES_Experiments_Implementation_Plan.md).

## `experiments/` is commit-checked, `scripts/` is not

The commit-first checks cover `hermes/` and `experiments/`. They do not cover `scripts/`, and the reorganization did not change that. So the rule for a new file is: if a runner, a test or another module imports it, or it decides what a run does, it goes in `experiments/`. If it is run by hand to launch, score or draw, it goes in `scripts/`. The same split gives `results/` the records and nothing else.

How the studies connect to the two applications is in [`docs/overview/How_The_Apps_Connect.md`](../docs/overview/How_The_Apps_Connect.md), point 5.
