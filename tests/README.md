# `tests/`

Run everything from the repository root. `pytest.ini` puts `hfl_nids/` on the import path, so `import Config` and `import App` work with no `PYTHONPATH`.

| Folder | What it holds |
|---|---|
| [`unit/`](unit/) | Unit tests, one file per part. |
| [`integration/`](integration/) | End-to-end tests: real subprocesses and TCP links, the multi-process topology, fault injection, the mule supervisor, scheduler re-ranking, observability, and small Exp 4 runs. Tests marked `slow` spawn real subprocesses. |
| [`golden/`](golden/) | Pinned outputs of the scheduler, mission and trial code, recorded before the FeRRy changes. See [`golden/README.md`](golden/README.md). |

## Which tests cover which application

**HERMES** (`hermes/`). Most of `unit/` and `integration/`. The names follow the parts: `test_fl_scheduler.py`, `test_s1_eligibility.py` to `test_s3c_mission_window.py` (scheduler stages), `test_host_mission.py`, `test_client_mission.py`, `test_client_cluster.py`, `test_host_cluster.py`, `test_partial_fedavg.py`, `test_cross_mule_fedavg.py`, `test_rf_link.py`, `test_dock_link.py`, `test_wire.py`, `test_selector_*.py`, `test_p3_*.py` to `test_p5_*.py` (the FeRRy phases), `test_mule_*.py`.

**The NIDS app** (`hfl_nids/`).
- `unit/test_mode_switch.py` checks the `--mode legacy` and `--mode hermes` switch of `TrainingClient.py` and `HFLHost.py`.
- `unit/test_model_task_nids_path.py` checks that `experiments/exp4/model_task.py` finds the NIDS app without `PYTHONPATH`.
- `unit/test_exp4_model_task.py`, `unit/test_exp4_ciciot_canonical.py`, `unit/test_exp5_model_arch.py` and `unit/test_exp5_data.py` cover the real model and the CICIoT2023 data as Exp 4 and Exp 5 use them.
- `integration/test_exp4_realmodel_smoke.py` runs the real model through the HERMES stack.

**The experiments** (`experiments/`).
- Exp 1: `unit/test_exp1_*.py` and `integration/test_exp1_server_client.py`.
- Exp 3: `unit/test_exp3_*.py`.
- Exp 4: `unit/test_exp4_*.py` and `integration/test_exp4_smoke.py`.
- Exp 5: `unit/test_exp5_*.py`.
- Planner optimality: `unit/test_planner_optimality_*.py`.

**The repository checks.** `unit/test_reorg_checks.py` covers the checking package in `docs/overview/review_tooling/reorg_checks/`.

## How to run them

```bash
# Unit tests:
python -m pytest tests/unit -q

# Everything except the slow tests:
python -m pytest tests -q -m "not slow"

# Only the slow tests (real subprocesses):
python -m pytest tests -m slow

# One test:
python -m pytest tests/integration/test_e2e_faults.py::test_pass_2_unreachable_device_marked_undelivered -v
```

Some tests are timing-sensitive. Run them with no flight or training going on the same machine.
