# Phase 4: shortcut limits and tipping point (T3, T4)

Planner optimality analysis, steps 4.1 to 4.11, 5 December 2026. The code, tests and results are commit `263a4506` (made under the old name `cs8050`). The runs record commit `d98ad847`, its parent: the Phase 4 files were not yet committed then (they are as in `263a4506`), and `hermes/` was clean. The planner (`hermes/scheduler/plan/`) is unchanged; the new code only imports from it.

The proofs are in `docs/experiments/planner_optimality/proofs/t3_t4.tex`, included in `proofs.tex` after T1.

## What was built

| Step | File | Checked by |
| --- | --- | --- |
| 4.1 Placement rule | `experiments/planner_optimality/placement.py`, `s3a_groups` (runs the planner's `cluster_by_rf_range`) | `tests/unit/test_planner_optimality_placement.py` |
| 4.2 Placement limit | T3 Theorem 2; `placement.min_stops` (exact fewest stops) | the same, and `phase4 placement` |
| 4.3 Placement bad case | `placement.pentagon(s)`; `experiments/planner_optimality/tricky.py` (`pentagon-k1` to `-k4`) | `tests/unit/test_planner_optimality_tricky.py` |
| 4.4 Stop count and importance | `tricky.py` (`pentagon-near`, `pentagon-dock`); T3 Props. 6 and 7 | `phase4 stopcount`, `test_planner_optimality_tricky.py` |
| 4.5 Route-search moves | T3, "The moves" (from `plan_search.py`) | read from the code |
| 4.6 Route-search bad cases | `tricky.py` (`exchange-m4` to `-m14`); `phase4 route` | `test_planner_optimality_tricky.py` |
| 4.7 Route-search limit | T3 Prop. 8 and "The limit" | `phase4 route` |
| 4.8 Tipping formula | `experiments/planner_optimality/tipping.py`; T4 Prop. 9 | `tests/unit/test_planner_optimality_tipping.py` |
| 4.9 Fit the constant | `tipping.fit_beta`; `phase4 tour` | `test_planner_optimality_tipping.py` |
| 4.10 Skip rule | `tipping.served_upper_bound`, `tipping.skip`; T4 Prop. 10 | `test_planner_optimality_tipping.py` |
| 4.11 Write T3 and T4 | `docs/experiments/planner_optimality/proofs/t3_t4.tex` | needs a LaTeX build (Overleaf) |

`experiments/planner_optimality/exact.py` changed too: `solve_grouped` now expands its states by the number of devices served and prunes, within a stop, every member set that contains one already refused. Its tests pass and the Phase 3 match of 528 layouts still shows no differences.

## The exit check

- **The placement limit is proved.** T3 Theorem 2: the planner makes at most 5 times the fewest stops, by packing. The pentagons reach exactly 5 times, in any priority order.
- **A route-search bad-case family has a measured gap.** The exchange trap: on the wide setting the local search serves 2 devices where m fit, a gap of 1 − 2/m, measured for m = 4 to 22 (up to 91 %).
- **The formula has unit tests.** `test_planner_optimality_tipping.py` checks the tour term, the mean send rate, the data-size tie (both sides), the closed form for the device count, the field bisection, the fit of the constant and the skip rule's soundness.

The analysis's suite is 129 tests, all passing (`pytest tests/unit -k planner_optimality`, 25 s).

## Results

### Placement (steps 4.1 to 4.3)

`phase4 placement`: 240 random layouts (spread and clustered; 6, 12, 24 and 48 devices; half-widths 100, 300 and 500 m; 10 each), at all three reaches, 720 cases.

| Setting (reach) | Mean ratio | Largest ratio |
| --- | --- | --- |
| wide (60 m) | 1.58 | 2.67 |
| medium (119.5 m) | 1.61 | 4.00 |
| narrow (232.2 m) | 1.44 | 3.00 |
| all | 1.54 | 4.00 |

No case exceeded 5. The pentagon layouts give 5, 10, 15 and 20 stops against 1, 2, 3 and 4.

### Stop count and served importance (step 4.4)

`phase4 stopcount`: the two pentagon layouts over a range of limits. Values are devices served.

| Layout | Limit (s) | Wide, own stops | Wide, full list | Planner (setting) | Best |
| --- | --- | --- | --- | --- | --- |
| pentagon-dock | 14 | 0 | 3 | 3 (medium) | 3 |
| pentagon-dock | 16 | 0 | 4 | 3 (medium) | 4 |
| pentagon-dock | 18 | 0 | 5 | 4 (medium) | 5 |
| pentagon-dock | 20 | 0 | 5 | 4 (medium) | 5 |
| pentagon-dock | 22 | 0 | 5 | 5 (medium) | 5 |
| pentagon-dock | 24 | 1 | 5 | 5 (medium) | 5 |
| pentagon-near | 60 | 2 | 3 | 2 (wide) | 4 |
| pentagon-near | 70 | 2 | 4 | 2 (medium) | 4 |
| pentagon-near | 75 | 2 | 5 | 3 (medium) | 5 |
| pentagon-near | 80 | 2 | 5 | 4 (medium) | 5 |
| pentagon-near | 90 | 3 | 5 | 5 (medium) | 5 |
| pentagon-near | 120 | 5 | 5 | 5 (medium) | 5 |

On one setting the loss can be total (pentagon-dock, 14 to 22 s). Over all settings the planner's worst gap was 50 % (pentagon-near, 60 and 70 s).

### Route search (steps 4.5 to 4.7)

`phase4 route`: 600 random layouts (7 to 13 devices, half-widths 150 to 300 m, limits 0.2 to 0.6 of a full tour, seed 2). Each setting's search is compared with the best plan on that setting's own stops.

- 93 layouts lose on some setting: 110 losses, 104 in `local` mode and 6 in `stop_subsets`.
- Mean loss 30 %, worst 71 %.
- The planner's own exact search, with its device cap raised to 30, finds the solver's value on the 10 worst.
- What fixes a loss (checked in this order): the same stops in another order or with other members, 3; one more stop with a new order, 60; one stop replaced by another, 0; two or more stops exchanged, 47.
- The 6 `stop_subsets` losses are the greedy cut of a stop's members, since that mode tries every set of stops.
- Over all settings the planner is below the best on 17 of 600 layouts (mean 0.6 %, worst 43 %).

The exchange trap, wide setting alone (`exchange_scan` in `route_summary.json`):

| m | Planner serves | Best | Gap |
| --- | --- | --- | --- |
| 4 | 2 | 4 | 50 % |
| 10 | 2 | 10 | 80 % |
| 14 | 2 | 14 | 86 % |
| 20 | 2 | 20 | 90 % |
| 22 | 2 | 22 | 91 % |
| 23 | 3 | 23 | 87 % |
| 30 | 10 | 30 | 67 % |

Up to m = 22 the search serves only the two near devices; from 23 it fits a near stop and m − 20 cluster devices. The best is m: the cluster-only plan passes `check_plan`, and the skip rule's bound is below m + 1. With all three settings searched (m = 4 to 14) the planner moved to narrow or medium and served 2 to 4.

No limit on the local search's gap was proved (step 4.7's fallback): the worst gaps found are 91 % on the exchange trap and 71 % on random layouts.

### Tipping point (steps 4.8 and 4.9)

`phase4 tour`: 360 spread layouts (6 to 96 devices, half-widths 100 to 500 m, 10 each), the planner's stops toured from the dock with its 2-opt routine.

- Fitted tour constant β = 1.02 (Beardwood–Halton–Hammersley's 0.7124 is for uniform points; the planner's stops are more than a reach apart, closer to a packing).
- Share of tours within 15 % of β·√(kA): 67 % at 2 to 3 stops, 61 % at 4 to 7, 78 % at 8 to 15, 96 % at 16 to 31, 98 % at 32 to 96.
- Predicted best setting against the measured one (real tour and send times, every device served; 7 data sizes from 0.1 to 10 MB, 2,520 comparisons): the same setting in 85 %, within 10 % of the best time in 96 %.
- The tie in data size, at 1 MB per device: the wide setting beats narrow in every cell but 6 devices on a 100 m field; the tie with medium lies between 0.24 and 1.68 MB (the report's Table 3).

### Skip rule (step 4.10)

On 205 random cases with two or three settings (511 settings), the rule skipped 31 settings and none held the best plan; the bound was never below a setting's best (`test_the_skip_rule_is_sound`). Phase 5 tests it on the experiment grid. The planner is not changed.

## What differs from the study's design

- **Step 4.6, second family.** The plan asked for a layout where the lexicographic ranking takes the first insert that adds any importance, starting from the review's 3 of 600 cases. Not built. Those cases were fixed in the planner before this project: it now runs the weighted scan first, so a setting's result is never below it. The losses found here come from the start route and the missing exchange move.
- **Step 4.6, the swap case.** A single-device swap trap did not hold: with six stops the planner searches every subset, and with more the weighted scan escapes through the empty route. The exchange trap uses two near devices, so leaving needs two drops.
- **Step 4.4** gained a second layout, `pentagon-dock`, where the loss on one setting is total.
- **The tour constant** is 1.02, not about 0.71, and holds within 15 % only from about 16 stops.

## Reproduce

```
py -3.11 -m experiments.planner_optimality.phase4 placement
py -3.11 -m experiments.planner_optimality.phase4 stopcount
py -3.11 -m experiments.planner_optimality.phase4 route
py -3.11 -m experiments.planner_optimality.phase4 tour
py -3.11 -m pytest tests/unit -k planner_optimality
```

Each run writes `<name>.jsonl` and `<name>_summary.json` to `results/planner_optimality/phase4/` (placement 17 s, stopcount a few seconds, route about 1 min, tour 1 s).
