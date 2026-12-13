# Phase 3: exact solver, test layouts and harness (T2)

Planner optimality analysis, steps 3.1 to 3.10, 16 November 2026. The code, tests and results are commit `124940e4` (made under the old name `cs8050`). The planner (`hermes/scheduler/plan/`) is unchanged; every run below used it as committed at `1820ad55`, with a clean `hermes/` tree.

On 24 November the tests and both runs were repeated on `main` at `4d5f65b2`, after the DDIL builds (D1, D2 and B10) had landed. The 95 tests pass, and the match and reach rows are the same, timings aside. The DDIL changes are switches that are off by default, and the harness turns none of them on.

## What was built

| Step | File | Checked by |
| --- | --- | --- |
| 3.1 Layout generator | `experiments/planner_optimality/layouts.py` | `tests/unit/test_planner_optimality_layouts.py` |
| 3.2 Exact solver | `experiments/planner_optimality/exact.py`, `solve` | `tests/unit/test_planner_optimality_exact.py` |
| 3.3 One-stop methods | `exact.py`, `best_one_stop` (T1 Prop. 2), `best_one_site` (Prop. 4) | `test_planner_optimality_exact.py` |
| 3.4 Solver tests | `tests/unit/_planner_optimality_brute.py` (enumeration) | `test_planner_optimality_exact.py` |
| 3.5 Harness | `experiments/planner_optimality/harness.py` | `tests/unit/test_planner_optimality_bounds_harness.py` |
| 3.6 Two stop lists | `harness.instances`: `planner` and `full` | the same, and the 3.8 run |
| 3.7 Conversion check | `reductions.from_euclidean_tsp` added | `tests/unit/test_planner_optimality_conversions_check.py` |
| 3.8 Match the planner | `experiments/planner_optimality/runs.py match`, `exact.solve_grouped` | `results/planner_optimality/phase3/match_summary.json` |
| 3.9 Solver reach | `runs.py reach` | `results/planner_optimality/phase3/reach_summary.json` |
| 3.10 Upper bound | `experiments/planner_optimality/bounds.py`, `lp_bound` | `test_planner_optimality_bounds_harness.py` |

### How the solver works

`solve` uses a fact from T1 (the proof of Proposition 4): splitting a stop into one-device stops at the same site keeps a plan valid, since each device is then checked at its own finish. So some best plan serves one device per stop.

The dynamic program runs over (set of devices served, site the drone is at) and keeps the earliest time for each. It runs once per setting, in numpy, by layers of the set size. A state is kept only if the drone can still get home in time.

The planner cannot split a stop: it serves a stop's members together, and every member must meet the stop's finish. Its own family of plans gets a solver of its own, `solve_grouped`: each offered stop visited at most once, serving a subset of its members as one stop. The 3.4 test case shows the difference. Serving a and b as one stop at (100, 0) is late for a, but as two stops at that site, a first, it is valid, and the plan is worth 6 rather than 4.

### How the harness works

`run_planner` builds the planner as the mule does, following `_t2_ferry` in `tests/unit/test_p4_fl_scheduler_plan.py`:
- a `FerryRuntime` and its `plan_classes`;
- a plan-mode `FLScheduler`, which ingests the layout's devices;
- `build_ferry_plan`, which runs `plan_search` unchanged.

`instances` reads the planner's own inputs with `o1_oracle.capture`: demand, weights, S3's deadlines, the budget's end and each class's offered stops. From them it builds one simplified instance per setting and list. Each device sends the planner's session bytes (2 MB a pass at 1 MB payload). The setting's rate steps are built at every device-to-site distance that occurs, so the checker's send time equals the planner's member dwell wherever a plan can stop.

The planner's extra rules stay off throughout: no age cap, so no hover stops; no energy limit (checked); deadlines bound a stop's finish; `coverage_rank` lexicographic.

## The exit check

**The solver equals enumeration on every small case.**
- **500 random cases of at most 7 devices:** 1 to 3 settings with 1 to 3 rate steps each, deadlines on about half the devices, exact travel or travel rounded to 1 s or 2.5 s. The solver's value equals a depth-first enumeration of every plan of one-device stops (every order, every site in reach) in all 500. Every plan the solver returns passes `check_plan` with the value it reports.
- **150 cases of at most 4 devices:** the one-device family equals enumeration of every plan with stops of any size, which confirms the splitting fact.
- **The one-stop and one-site methods:**
  - `best_one_site` equals the solver on 200 one-site cases with deadlines.
  - `best_one_stop` equals it on 200 one-site cases without deadlines.
  - `best_one_stop` also equals enumeration of every single stop on 200 general cases.

**The planner's `exact` search equals the solver with the extra rules off.** The run covered 528 layouts of 3 to 6 devices:
- both families (spread and clustered);
- fields of 200, 300 and 500 m;
- loose and tight limits;
- 11 layouts per cell.

Results:
- The planner ran `exact` on every layout.
- Its plan passed `check_plan` on the instance built from its inputs every time.
- Its served importance equals `solve_grouped` on the same stops in all 528, and each class's best equals that class's grouped best.
- **There are no differences to explain.**

**The largest solvable size is known:** 20 devices on the planner's stops (step 3.9 below).

**The conversions check (step 3.7).** The solver gives the source problem's answer on every case:
- 60 random connected grid graphs of 3 to 8 points, for exact travel and for travel rounded to 1 s or 2.5 s;
- 40 Euclidean TSP cases of 3 to 7 cities, at bounds 10⁻⁶ above and below the optimal tour;
- 60 knapsack cases of up to 12 items, at the optimum and one above, exact and rounded.

**The bound (step 3.10)** is never below the exact best on 300 random cases. The same holds on the planner's instances in the harness tests.

## Step 3.9: how far the solver goes

The run used 20 spread layouts per size on a 300 m field, with the loose limit, on the planner's stops. Each time is all three settings together, on this machine (in 381 s for the whole run).

| Devices | Median | Slowest | Within 60 s and the table limit |
| --- | --- | --- | --- |
| 6 | 0.005 s | 0.006 s | 20 of 20 |
| 10 | 0.016 s | 0.030 s | 20 of 20 |
| 14 | 0.09 s | 0.15 s | 20 of 20 |
| 16 | 0.37 s | 0.54 s | 20 of 20 |
| 18 | 2.0 s | 3.0 s | 20 of 20 |
| 20 | 8.6 s | 11.7 s | 20 of 20 |
| 22 | | | 0 of 20: table over 40 million cells |
| 24 | | | 0 of 20: table over 40 million cells |

**The largest size every layout finishes is 20 devices.** Beyond it, memory stops the solver before time does: the table has 2^n entries per site, about 440 MB at the 40-million-cell limit (`exact.MAX_CELLS`). The time grows about four to five times per two devices, so 22 devices would take roughly 40 s given about 1 GB.

The warning sign set in advance was "under 15 devices", so it has not happened. The exact best covers the whole 7-to-20 range the study targets, on the planner's own stops.

The full site list has up to about n² sites, so it runs out sooner. On one 300 m layout it reaches 16 devices, in about 40 s across the three settings (narrow alone takes 33 s on 206 sites). At 18 devices the narrow setting's 294 sites exceed the table. Above 16, the bound of step 3.10 stands in for the full list (step 5.4).

## First numbers, not yet the gap study

These come from the 3.8 run at 6 devices or fewer. Phase 5 measures the gap on its frozen grid.

| Compared with | Layouts where the planner is below | Mean gap | Worst gap |
| --- | --- | --- | --- |
| Its own family on its own stops (`solve_grouped`) | 0 of 528 | 0 | 0 |
| Any plan on its own stops (`solve`) | 14 of 528 | 0.8 % | |
| Any plan on the full site list | 260 of 528 | 19 % | 100 % |

Gap = 1 − planner's served importance / best.

The loss at these sizes is almost all **stop placement**. The worst cases are tight limits where the planner serves no one, because its group centres are too far out for the limit. A device's own position, or a point where two reach circles cross nearer the dock, serves 2 or 3. This is step 4.4's question, and the tricky layouts of 4.3 can start from these.

## Assumptions to confirm

- **Field size.** `field_m` is the half-width of the square, as `device_positions`' `spread_m` is, so a 300 m field spans 600 m.
- **Time limits.** Loose and tight are 0.8 and 0.4 of one full tour: every device's own position on wide, with a short 2-opt tour and the upload. They are provisional until step 5.2.
- **Deadlines never bind in these runs.** The harness keeps S3's deadline unit of the T2 trial (time scale 25 s), which puts every deadline 1,500 s out. So these runs test the time limit, not the deadlines; the solver's deadline handling is tested on the random cases. Whether the Phase 5 grid should have binding deadlines is a decision for step 5.1.
- **Planner spec.** The planner runs on the T2 trial's spec: 60 m RF range, wide as the reference, the seconds backhaul, 52-byte θ, and 1 MB payload by default.

## Data

`results/planner_optimality/phase3/`:
- `match.jsonl`, one row per layout, with:
  - the layout and its seed;
  - the planner's plan, mode and time;
  - the best plans on both lists, and the per-setting values.
- `match_summary.json`
- `reach.jsonl` and `reach_summary.json`

Rerun with `python -m experiments.planner_optimality.runs match` and `python -m experiments.planner_optimality.runs reach`.
