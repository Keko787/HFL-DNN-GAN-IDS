# Phase 5: experiments and parallel test

Planner optimality analysis, steps 5.1 to 5.11, 6 December 2026. The code and tests are commit `212b79d6` (made under the old name `cs8050`); the results and this note follow it. The runs record commit `a7ba08e7+dirty`, its parent: the Phase 5 files were not yet committed then. Every run file also records the hash of the run code (`4456bb5279c83e0e`: sha256 of `experiments/cs8050/*.py` except `phase5_report.py`, line ends normalized), and the files committed in `212b79d6` give the same hash. The rename changed this hash and the grid's; `results/planner_optimality/PROVENANCE.md` gives both. The planner (`hermes/scheduler/plan/`) is unchanged; the new code only imports from it.

## What was built

| Step | File | Output |
| --- | --- | --- |
| 5.1 Freeze the grid | `experiments/planner_optimality/phase5.py` (`GRID`, `phase5 grid`) | `results/planner_optimality/phase5/grid.json` (hash `0467328033ca150f`, frozen under the old name) |
| 5.2 Tight and loose | the same: 0.4 and 0.8 of `harness.full_tour_s` | `grid.json` |
| 5.3 Gap study | `phase5 gap` | `gap.jsonl` |
| 5.4 Bigger cases | the same, bounds only at 24, 48 and 96 devices | `gap.jsonl` |
| 5.5 Parts switched off | `phase5 switched` | `switched.jsonl` |
| 5.6 Planning time | `phase5 timing` (one process, run alone) | `timing.jsonl` |
| 5.7 Tipping point | `phase5 tipping` | `tipping.jsonl` |
| 5.8 Parallel test | `phase5 parallel` | `parallel.jsonl` |
| 5.9 Statistics | `experiments/planner_optimality/phase5_report.py` | `report/*.csv`, `report/report.md` |
| 5.10 Charts | the same | `report/fig_*.png` and `.pdf` |
| 5.11 Freeze the dataset | the same (`write_manifest`) | `report/MANIFEST.json` |

Two existing files changed for speed, with the same results:

- `bounds.py`: the LP is built sparse. When checked, it matched the dense build to within 1.8e-15.
- `harness.py`: equal-rate steps of a send are merged. Send times were unchanged (difference 0.0).

The tests are `tests/unit/test_planner_optimality_phase5.py` (15 tests). The analysis's suite is 144 tests, all passing (`pytest tests/unit -k planner_optimality`, 29 s).

## The exit check

- **One command reruns the whole grid.** `py -3.11 -m experiments.planner_optimality.phase5 all --workers 10` runs every study, then the report. It skips cases already saved, so a stopped run resumes. This run was paused once, at 999 gap cases, and resumed; the code hash was checked equal first.
- **Every chart is rebuilt from the saved tables alone.** `py -3.11 -m experiments.planner_optimality.phase5_report` reads only `grid.json` and the `.jsonl` files and never runs the planner or a solver. A test checks that a rebuild gives byte-identical CSVs.
- **Counts.** All cases ran, none failed, and the solver reached every case it was asked to solve.

| Study | Cases | Grid |
| --- | --- | --- |
| Gap (3,240 exact, 1,080 bounded, 12 tricky) | 4,332 | 4,332 |
| Parts switched off | 17,640 | 17,640 |
| Tipping point | 3,000 | 3,000 |
| Planning time | 240 | 240 |
| Parallel test | 50 | 50 |

The planner's plan passed the checker in all 4,332 gap cases and never beat the best plan of its own family.

## Results

### Gap to the best plan (steps 5.3, 5.4 and 5.9)

The gap is 1 minus the planner's served importance over the best, as a percentage. The gap is measured against three references:

- **Total:** the best plan on the full site list. The solver reaches it up to 16 devices.
- **On its stops:** the best plan of any kind on the planner's own stops, up to 20 devices.
- **At most:** the gap to an upper bound on the full list, for larger cases.

The table gives means over families and fields, 180 cases per entry. The 95% intervals are in `report/gap_by_n.csv`.

| Devices | Total, loose | Total, tight | On its stops, loose | On its stops, tight | At most, loose | At most, tight |
| --- | --- | --- | --- | --- | --- | --- |
| 6 | 14.1 | 24.2 | 0.4 | 1.3 | | |
| 8 | 13.4 | 21.3 | 1.8 | 2.3 | | |
| 10 | 15.3 | 23.6 | 2.6 | 4.0 | | |
| 12 | 13.9 | 26.1 | 2.6 | 5.1 | | |
| 14 | 13.1 | 21.9 | 3.8 | 6.5 | | |
| 16 | 11.7 | 25.3 | 3.0 | 8.3 | | |
| 18 | | | 4.2 | 8.7 | 15.5 | 56.1 |
| 20 | | | 3.5 | 9.2 | 13.4 | 54.5 |
| 24 | | | | | 12.0 | 55.2 |
| 48 | | | | | 7.4 | 53.1 |
| 96 | | | | | 4.2 | 52.9 |

**Placement causes most of the gap.** At 16 devices the gap splits into four parts:

| Part | Loose | Tight |
| --- | --- | --- |
| Search (its family, its setting) | 1.0 | 1.7 |
| Choice of setting | 0.5 | 3.3 |
| Family (any plan, same stops) | 1.5 | 3.3 |
| Placement (full site list) | 9.0 | 18.5 |

Each part is a ratio, so the four add up to the total only roughly. The worst-case chart uses the additive split instead.

On its own stops the planner is within 4.2% under the loose limit and within 9.2% under the tight one, up to 20 devices, and this gap grows with the device count. So the larger loss comes from where the stops are, not from the search over them.

The two families lose in different places (means over the exact cases):

- **Clustered:** the loss is mostly placement, 13.5% loose and 22.1% tight.
- **Spread:** search and the choice of setting cost more, 2.3% loose and 5.8% tight.

**The planner's search.** At 6 devices it searches exactly and its search gap is 0. The `stop_subsets` mode averages at most 0.2% and loses on 12 of its 2,169 cases from 7 to 20 devices. That mode tries every set of stops, so in Phase 4 its losses came from the greedy cut of a stop's members. The `local` mode has a mean search gap of 2% to 6% (the worst case 37.5%). It falls below its own family's best on 42% of its cases at 18 devices and 46% at 20. Over all 3,240 exact cases the search gap is nonzero in 7.2% and averages 1.0%.

**The bound is loose under the tight limit.** Up to 16 devices the knapsack bound can be set beside the known best:

- Under the loose limit it sits 10% above the best at 6 devices, falling to 4.4% at 16.
- Under the tight limit it sits 42% to 46% above.

So the tight "at most" figures (53% to 56%) are mostly the bound's slack: the true gap there is not known. The loose figures are informative: at most 12% at 24 devices, 7.4% at 48 and 4.2% at 96. The gap chart draws the knapsack bound up to 16 devices so the jump at 18 can be read.

**Where the planner flies nothing.** In 25 cases the planner's plan serves nothing though a plan on the full site list serves something:

- All 25 are clustered layouts under the tight limit, at 6 to 12 devices, out of 630 clustered tight cases up to 16 devices.
- In every one the planner had 3 candidate stops and picked the wide setting.
- No plan on its own stops serves anything within the limit, while plans on the full site list serve up to 6 units of importance.

These 25 are the ten worst cases in `report/worst10.csv`. The worst-case chart therefore draws the ten worst where the planner flies something: gaps of 67% to 83%, clustered and tight again, plus the exchange traps.

**Tricky layouts.** With all three settings searched, the exchange trap (m = 10 to 14) serves 3 or 4 where its own stops allow m, a gap of 70% to 75%. For m = 4 to 8 it serves 2 or 3, a gap of 50% to 67%.

The pentagons `-k1` to `-k4` have no gap. The other two lose to placement only:

| Layout | Total gap | Gap on its stops |
| --- | --- | --- |
| `pentagon-near` | 40% | 0 |
| `pentagon-dock` | 20% | 0 |

### Parts switched off (step 5.5)

Loss is 1 minus the variant's served importance over the planner's on the same case. The table pools 7 to 20 devices; `exact_off` runs at 6 devices. By device count: `report/switched_by_n.csv`.

| Variant | Cases | Mean loss | 95% interval | Worse | Better |
| --- | --- | --- | --- | --- | --- |
| `exact_max_devices = 0` (6 devices) | 360 | 0 | 0 to 0 | 0 | 0 |
| `exhaustive_max_stops = 0` (local only) | 2,880 | 3.3% | 3.0 to 3.6 | 508 | 0 |
| `member_admission = whole` | 2,880 | 1.9% | 1.6 to 2.2 | 234 | 11 |
| `coverage_rank = weighted` | 2,880 | 39.1% | 37.3 to 40.9 | 1,262 | 0 |
| `fixed:wide` | 2,880 | 6.1% | 5.6 to 6.5 | 748 | 0 |
| `fixed:medium` | 2,880 | 6.9% | 6.4 to 7.4 | 855 | 0 |
| `fixed:narrow` | 2,880 | 21.1% | 20.3 to 22.0 | 1,875 | 0 |

- **Exact search off.** At 6 devices `stop_subsets` finds the same plans, about 3 times slower.
- **Every stop subset.** Searching every subset of stops is worth 3.3% over local search alone.
- **Searching the settings.** Pinning one setting costs 6% to 21%. Pinning narrow costs more as devices are added, from 14% at 7 devices to 28% at 20.
- **Partial admission.** Admitting part of a stop's members (`subset`, the default) is worth 1.9%. In 11 cases the whole-stop rule did better.
- **Weighted ranking.** Nearly all of the weighted variant's loss is empty plans. It flies nothing in 2% of cases on 200 m fields, 45% on 300 m and 70% on 500 m. When it does fly, its loss is 1.3%. Its score V charges time and energy against T_nom, which the harness fixes at 200 s, so on large fields the empty plan scores best. This is the planner's behaviour at that T_nom, not a fault in the run.

### Planning time (step 5.6)

The timing ran in one process on an idle machine: 20 layouts per size, the planner repeated 3 times. Times are seconds.

| Devices | Planner, median | Planner, 95th pct. | Solver on its stops, median | Solver on its stops, 95th pct. | Solver on the full list, median | Solver on the full list, 95th pct. |
| --- | --- | --- | --- | --- | --- | --- |
| 6 | 0.007 | 0.033 | 0.002 | 0.003 | 0.007 | 0.013 |
| 10 | 0.007 | 0.018 | 0.005 | 0.007 | 0.046 | 0.121 |
| 12 | 0.008 | 0.036 | 0.007 | 0.016 | 0.159 | 0.359 |
| 14 | 0.008 | 0.059 | 0.017 | 0.041 | 1.5 | 4.7 |
| 16 | 0.019 | 0.051 | 0.034 | 0.133 | 1.3 | 34.7 |
| 20 | 0.030 | 0.111 | 2.1 | 5.3 | | |
| 24 | 0.059 | 0.172 | | | | |
| 48 | 0.152 | 0.793 | | | | |
| 96 | 0.567 | 1.683 | | | | |

The planner stays under 2 s at 96 devices. The solver on the full list goes from 0.05 s at 10 devices to 1.5 s at 14, and its 95th percentile reaches 35 s at 16. The LP bound takes 5 to 10 ms at every size.

### Tipping point (step 5.7)

This study has its own grid:

- 6, 12, 24, 48 and 96 devices;
- fields of 200, 300 and 500 m;
- 0.25 to 4 MB of data per device;
- no limit, or the loose one;
- both families, 10 layouts per cell each;
- the tour constant 1.022 from Phase 4.

The formula's predicted setting agrees with the planner's pick in 77.8% of 3,000 cases.

| Data per device | 0.25 MB | 0.5 MB | 1 MB | 2 MB | 4 MB |
| --- | --- | --- | --- | --- | --- |
| Agree | 74.7% | 64.0% | 66.7% | 85.3% | 98.5% |

- Agreement rises with the device count, from 72.5% at 6 devices to 83.8% at 96.
- The time limit hardly matters: 77.5% with the loose limit, 78.1% with none.
- Nearly half the disagreements (316 of 665) are the planner picking medium where the formula predicts wide.

Phase 4's 85% compared the formula with the fastest setting when every device is served. The planner ranks first by importance served, so it can prefer a setting that serves more over one that is faster. The map is `report/fig_setting_map`.

### The skip rule on the grid (step 4.10)

A setting is skipped when its knapsack bound on the full list is below the best plan the planner found on any setting. Of 12,996 settings, 251 were skipped (1.9%), all narrow.

| Devices | Settings skipped |
| --- | --- |
| up to 20 | 0.1% to 0.6% |
| 24 | 1.3% |
| 48 | 5.7% |
| 96 | 13.1% |

Of the 20 skips where the best plan on the full list is known, none held it. The bound was never below the planner's own plan on a setting.

### The settings in separate processes (step 5.8)

Ten layouts per size, 5 repeats, warm workers. Starting three worker processes takes 0.52 s (median).

| Devices | One after another (s) | Parallel (s) | Speedup | Ceiling | Speedup with start-up |
| --- | --- | --- | --- | --- | --- |
| 6 | 0.026 | 0.013 | 2.06 | 2.21 | 0.05 |
| 12 | 0.029 | 0.016 | 1.86 | 1.91 | 0.06 |
| 24 | 0.195 | 0.118 | 1.82 | 1.76 | 0.31 |
| 48 | 0.697 | 0.409 | 1.53 | 1.54 | 0.73 |
| 96 | 2.014 | 1.132 | 1.77 | 1.76 | 1.24 |

- **The speedup reaches its ceiling.** The ceiling is the three settings' summed time over the slowest one's. It is 1.5 to 2.2, not 3, because one setting takes most of the time.
- **Start-up cancels it below about 50 devices.** Counting start-up, the parallel run is slower than one after another up to 48 devices, and only at 96 is it faster (1.24 times).
- All 50 parallel runs gave the same plan as the sequential one.

## What differs from the study's design

- **Step 5.1: two families, not three.** The random spread and clustered families were run (settled 6 December); the tricky layouts run as 12 separate cases at their own budgets. That gives 3,240 exact and 1,080 bounded cases, not 4,860 and 1,620.
- **Step 5.3: the full list is solved up to 16 devices.** The design had exact answers up to 20. At 18 and 20 devices only the planner's stops are solved exactly, so the total gap stops at 16 and the gap on its stops runs to 20.
- **No 60 s solver limit.** The solver has a cap on table size (40 million cells) instead. No case reached it.
- **Step 5.7 runs on its own grid.** The gap grid holds 1 MB per device only, and the tipping point needs the data size to vary.
- **Step 5.10: the worst-case chart.** It draws the ten worst cases where the planner flies something. The ten worst overall are all empty plans of one kind, listed in `report/worst10.csv` and `report/empty_plans.csv`.
- **Step 5.10: the gap chart** also draws the knapsack bound up to 16 devices.
- **Where the charts land.** They are in `results/planner_optimality/phase5/report/`, not `results/planner_optimality/figures/`.

## Reproduce

```
py -3.11 -m experiments.planner_optimality.phase5 all --workers 10
py -3.11 -m experiments.planner_optimality.phase5_report
py -3.11 -m pytest tests/unit -k planner_optimality
```

`all` freezes the grid first if `grid.json` is not there yet, writes the `.jsonl` files and summaries to `results/planner_optimality/phase5/`, then builds the report. On 10 workers (20 logical cores) the run times were:

| Study | Time |
| --- | --- |
| Gap study | about 2 hours (20.4 CPU-hours) |
| Parts switched off | about 3 minutes |
| Tipping point | about 5 minutes |
| Parallel test | about 5 minutes |
| Planning time (alone) | 6 minutes |

The slowest single case was a 20-device clustered case under the loose limit, at 20 minutes. Run the timing on an idle machine; `all` runs it last and alone.
