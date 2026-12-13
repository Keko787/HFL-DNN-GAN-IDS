# `results/` — what the runs recorded

Every folder here is the record of a run or a campaign. Nothing in it is edited after the run. Each record names the paths that existed when it was written, including the old layout from before the reorganization. Those names are history, not links. The old-to-new table is in [`../docs/README.md`](../docs/README.md) and at the end of [`../README.md`](../README.md).

| Folder or file | Experiment | What it holds | Docs | Code |
|---|---|---|---|---|
| `exp1_chameleon.csv`, `exp1_chameleon_jittery.csv`, `exp1_chameleon_no1gb.csv` | Exp 1 | trial rows: federated vs centralized at a fixed radio, plain and jittery | [`docs/experiments/exp1/`](../docs/experiments/exp1/) | [`experiments/exp1/`](../experiments/exp1/), [`experiments/analysis/exp1*.py`](../experiments/analysis/) |
| `exp4_matrix/`, `exp4_paper/`, `exp4_s3b/`, `exp4_s3c/`, `exp4_sota/`, `exp4_sweep.csv` | Exp 4 | trial CSVs, event traces and figures of the integrated HERMES runs: the matrix, the paper sweep, the budget sweeps, the baseline comparison | [`docs/experiments/exp4/`](../docs/experiments/exp4/) | [`experiments/exp4/`](../experiments/exp4/), [`scripts/exp4/`](../scripts/exp4/) |
| `exp5/` | Exp 5 | the FeRRy campaign: stage folders (`b1`, `b2`, `b3`, `knee`, `p3`, `rl`, `sens`, `sstar`, `ttl`), `checkpoints/`, `scores/`, `paper/` (the tables and figure list), `archives/` | [`docs/experiments/exp5/`](../docs/experiments/exp5/) | [`scripts/exp5/`](../scripts/exp5/), [`experiments/ferrysim/`](../experiments/ferrysim/) |
| `exp5_ddil1/`, `exp5_ddil1_bnarrow/`, `exp5_fqs1/` | Exp 5 | the DDIL robustness steps and the trained FQ-s1 checkpoint | [`docs/hermes/ferry/FeRRy_DDIL_Unified_Plan.md`](../docs/hermes/ferry/FeRRy_DDIL_Unified_Plan.md) | [`scripts/exp5/`](../scripts/exp5/) |
| `exp5_probe_*/`, `exp5_p1mbh/`, `exp5_rd10/`, `exp5_relaxed1800/` | Exp 5 | loss, window, budget and band probes, each in its own out-root | [`docs/experiments/exp5/Experiment_5_Loss_Probes_Plan.md`](../docs/experiments/exp5/Experiment_5_Loss_Probes_Plan.md) and the other Exp 5 docs | [`scripts/exp5/launch.py`](../scripts/exp5/launch.py) |
| `planner_optimality/` | Planner optimality | the frozen results of the planner study; [`PROVENANCE.md`](planner_optimality/PROVENANCE.md) says which code produced them | [`docs/experiments/planner_optimality/`](../docs/experiments/planner_optimality/) | [`experiments/planner_optimality/`](../experiments/planner_optimality/) |

Exp 3 has no folder here. Its run guide writes `results/exp3.csv`, which is not committed. The index of studies is [`experiments/README.md`](../experiments/README.md).
