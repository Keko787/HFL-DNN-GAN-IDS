# CS8050 Phase 5 report (built from the saved files)

Grid hash `0467328033ca150f`, frozen 2026-12-06 01:43:50 at commit `a7ba08e71a49ebde823ed40eca142ef782de98b1+dirty`. Gaps are percentages of served importance; intervals are 95% percentile bootstrap intervals of the mean (2,000 resamples, seed 42).

## Counts

| what | rows | grid |
|---|---|---|
| gap | 4332 | 4332 |
| gap_failed | 0 |  |
| switched | 17640 | 17640 |
| switched_failed | 0 |  |
| tipping | 3000 | 3000 |
| tipping_failed | 0 |  |
| timing | 240 | 240 |
| parallel | 50 |  |
| planner_invalid | 0 |  |
| planner_above_own_family | 0 |  |
| planner_empty_known_better | 25 |  |
| solver_errors |  |  |
| skip_wrong | 0 |  |
| skip_bound_below_own_plan | 0 |  |

## Gap by size (step 5.9)

Pooled over families and fields. *total*: to the best plan on the full site list (solved up to 16 devices); *stops*: to the best plan of any kind on the planner's own stops; *at most*: to the upper bound on the full list (the smaller of the LP and the knapsack bound for each setting, then the largest over settings). *At the best*: share of cases with a gap of 0, against the full list (up to 16 devices) or against the planner's own stops.

| n | limit | cases | search % | setting % | family % | placement % | total % | lo | hi | max | stops % | max | at most % | hi | % at the best, full list | % at the best, its stops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | both | 360 | 0 | 0 | 0.866 | 18.338 | 19.125 | 17.092 | 21.208 | 100 | 0.866 | 50 |  |  | 38.333 | 96.944 |
| 6 | loose | 180 | 0 | 0 | 0.389 | 13.722 | 14.093 | 12.352 | 16.019 | 33.333 | 0.389 | 20 |  |  | 37.222 | 97.778 |
| 6 | tight | 180 | 0 | 0 | 1.343 | 22.954 | 24.157 | 20.925 | 27.732 | 100 | 1.343 | 50 |  |  | 39.444 | 96.111 |
| 7 | both | 360 | 0.046 | 0.139 | 0.604 | 17.972 | 18.695 | 16.854 | 20.597 | 100 | 0.79 | 50 |  |  | 30.556 | 96.667 |
| 7 | loose | 180 | 0.093 | 0.278 | 0.265 | 12.426 | 13.048 | 11.632 | 14.55 | 28.571 | 0.635 | 16.667 |  |  | 31.667 | 96.111 |
| 7 | tight | 180 | 0 | 0 | 0.944 | 23.519 | 24.343 | 21.333 | 27.686 | 100 | 0.944 | 50 |  |  | 29.444 | 97.222 |
| 8 | both | 360 | 0.288 | 0.159 | 1.602 | 15.545 | 17.355 | 15.774 | 19.012 | 100 | 2.048 | 66.667 |  |  | 30.833 | 90.278 |
| 8 | loose | 180 | 0.437 | 0.317 | 1.019 | 11.753 | 13.429 | 11.927 | 14.858 | 37.5 | 1.772 | 28.571 |  |  | 28.333 | 88.889 |
| 8 | tight | 180 | 0.139 | 0 | 2.185 | 19.337 | 21.282 | 18.514 | 24.058 | 100 | 2.324 | 66.667 |  |  | 33.333 | 91.667 |
| 10 | both | 360 | 0.326 | 1.085 | 1.872 | 16.604 | 19.465 | 17.874 | 21.078 | 100 | 3.269 | 50 |  |  | 20.278 | 81.111 |
| 10 | loose | 180 | 0.262 | 0.887 | 1.433 | 12.945 | 15.311 | 13.919 | 16.649 | 33.333 | 2.582 | 22.222 |  |  | 15.556 | 78.889 |
| 10 | tight | 180 | 0.389 | 1.283 | 2.311 | 20.263 | 23.62 | 20.763 | 26.39 | 100 | 3.955 | 50 |  |  | 25 | 83.333 |
| 12 | both | 360 | 0.836 | 1.216 | 1.832 | 16.66 | 20.001 | 18.142 | 21.924 | 100 | 3.878 | 40 |  |  | 14.722 | 76.389 |
| 12 | loose | 180 | 0.676 | 0.586 | 1.359 | 11.557 | 13.927 | 12.566 | 15.229 | 33.333 | 2.609 | 20 |  |  | 13.333 | 77.222 |
| 12 | tight | 180 | 0.996 | 1.845 | 2.305 | 21.763 | 26.076 | 23.104 | 29.207 | 100 | 5.146 | 40 |  |  | 16.111 | 75.556 |
| 14 | both | 360 | 1.109 | 2.075 | 1.994 | 13.025 | 17.504 | 16.256 | 18.841 | 83.333 | 5.148 | 50 |  |  | 16.389 | 66.667 |
| 14 | loose | 180 | 1.277 | 1.049 | 1.463 | 9.66 | 13.124 | 11.954 | 14.359 | 30.769 | 3.757 | 25 |  |  | 12.778 | 66.111 |
| 14 | tight | 180 | 0.941 | 3.101 | 2.524 | 16.39 | 21.884 | 19.697 | 24.236 | 83.333 | 6.54 | 50 |  |  | 20 | 67.222 |
| 16 | both | 360 | 1.358 | 1.908 | 2.427 | 13.749 | 18.519 | 17.112 | 19.927 | 80 | 5.64 | 66.667 |  |  | 12.5 | 63.056 |
| 16 | loose | 180 | 0.984 | 0.528 | 1.505 | 8.967 | 11.722 | 10.59 | 12.905 | 33.333 | 3.003 | 26.667 |  |  | 11.111 | 68.333 |
| 16 | tight | 180 | 1.733 | 3.288 | 3.349 | 18.53 | 25.316 | 23.105 | 27.469 | 80 | 8.276 | 66.667 |  |  | 13.889 | 57.778 |
| 18 | both | 360 | 2.502 | 1.774 | 2.262 |  |  |  |  |  | 6.453 | 40 | 35.774 | 38.158 |  | 56.389 |
| 18 | loose | 180 | 1.953 | 0.318 | 1.963 |  |  |  |  |  | 4.204 | 31.25 | 15.463 | 17.037 |  | 57.778 |
| 18 | tight | 180 | 3.051 | 3.23 | 2.56 |  |  |  |  |  | 8.703 | 40 | 56.085 | 57.79 |  | 55 |
| 20 | both | 360 | 2.515 | 1.778 | 2.141 |  |  |  |  |  | 6.347 | 41.667 | 33.979 | 36.343 |  | 50.833 |
| 20 | loose | 180 | 1.438 | 0.667 | 1.375 |  |  |  |  |  | 3.452 | 26.316 | 13.417 | 14.806 |  | 56.111 |
| 20 | tight | 180 | 3.593 | 2.889 | 2.907 |  |  |  |  |  | 9.242 | 41.667 | 54.541 | 56.434 |  | 45.556 |
| 24 | both | 360 |  |  |  |  |  |  |  |  |  |  | 33.589 | 36.188 |  |  |
| 24 | loose | 180 |  |  |  |  |  |  |  |  |  |  | 11.991 | 13.472 |  |  |
| 24 | tight | 180 |  |  |  |  |  |  |  |  |  |  | 55.188 | 56.93 |  |  |
| 48 | both | 360 |  |  |  |  |  |  |  |  |  |  | 30.245 | 32.752 |  |  |
| 48 | loose | 180 |  |  |  |  |  |  |  |  |  |  | 7.407 | 8.692 |  |  |
| 48 | tight | 180 |  |  |  |  |  |  |  |  |  |  | 53.082 | 54.584 |  |  |
| 96 | both | 360 |  |  |  |  |  |  |  |  |  |  | 28.523 | 31.128 |  |  |
| 96 | loose | 180 |  |  |  |  |  |  |  |  |  |  | 4.184 | 5.133 |  |  |
| 96 | tight | 180 |  |  |  |  |  |  |  |  |  |  | 52.863 | 54.079 |  |  |

Per-cell means with intervals: `gap_cells.csv`.

### How loose the bound is

Where the best plan on the full list is known (up to 16 devices), the knapsack bound alone can be set next to it. *slack*: 1 - best / bound. The *at most* column above 16 devices overstates the gap by about this much (the LP is also used there, so it can be a little tighter).

| n | limit | cases | total % | at most, knapsack only % | slack % |
|---|---|---|---|---|---|
| 6 | both | 360 | 19.125 | 40.643 | 26.694 |
| 6 | loose | 180 | 14.093 | 23.519 | 10 |
| 6 | tight | 180 | 24.157 | 57.767 | 43.387 |
| 7 | both | 360 | 18.695 | 40.66 | 27.921 |
| 7 | loose | 180 | 13.048 | 22.222 | 9.762 |
| 7 | tight | 180 | 24.343 | 59.097 | 46.079 |
| 8 | both | 360 | 17.355 | 38.851 | 26.368 |
| 8 | loose | 180 | 13.429 | 21.181 | 8.472 |
| 8 | tight | 180 | 21.282 | 56.521 | 44.264 |
| 10 | both | 360 | 19.465 | 39.773 | 26.033 |
| 10 | loose | 180 | 15.311 | 21.333 | 6.778 |
| 10 | tight | 180 | 23.62 | 58.212 | 45.287 |
| 12 | both | 360 | 20.001 | 38.734 | 24.992 |
| 12 | loose | 180 | 13.927 | 19.213 | 5.88 |
| 12 | tight | 180 | 26.076 | 58.255 | 44.105 |
| 14 | both | 360 | 17.504 | 36.93 | 24.255 |
| 14 | loose | 180 | 13.124 | 17.302 | 4.802 |
| 14 | tight | 180 | 21.884 | 56.559 | 43.708 |
| 16 | both | 360 | 18.519 | 36.417 | 23.262 |
| 16 | loose | 180 | 11.722 | 15.625 | 4.41 |
| 16 | tight | 180 | 25.316 | 57.209 | 42.114 |

## Which search the planner used

| n | mode | cases | search gap % | max % | worst setting % | max % | below its family's best |
|---|---|---|---|---|---|---|---|
| 6 | exact | 360 | 0 | 0 | 0 | 0 | 0 |
| 7 | local | 8 | 2.083 | 16.667 | 2.083 | 16.667 | 1 |
| 7 | stop_subsets | 352 | 0 | 0 | 1.894 | 50 | 0 |
| 8 | local | 38 | 2.726 | 28.571 | 12.187 | 50 | 5 |
| 8 | stop_subsets | 322 | 0 | 0 | 3.067 | 50 | 0 |
| 10 | local | 50 | 2.344 | 25 | 13.277 | 60 | 7 |
| 10 | stop_subsets | 310 | 0 | 0 | 6.135 | 66.667 | 0 |
| 12 | local | 80 | 3.485 | 33.333 | 12.659 | 50 | 17 |
| 12 | stop_subsets | 280 | 0.079 | 11.111 | 5.911 | 66.667 | 2 |
| 14 | local | 107 | 3.731 | 33.333 | 16.349 | 57.143 | 27 |
| 14 | stop_subsets | 253 | 0 | 0 | 6.981 | 66.667 | 0 |
| 16 | local | 126 | 3.645 | 37.5 | 15.658 | 62.5 | 31 |
| 16 | stop_subsets | 234 | 0.127 | 14.286 | 6.669 | 75 | 3 |
| 18 | local | 151 | 5.781 | 33.333 | 18.026 | 72.727 | 64 |
| 18 | stop_subsets | 209 | 0.133 | 9.091 | 4.498 | 70 | 4 |
| 20 | local | 151 | 5.727 | 30 | 18.073 | 60 | 69 |
| 20 | stop_subsets | 209 | 0.195 | 18.182 | 5.09 | 54.545 | 3 |
| 24 | local | 171 |  |  |  |  | 0 |
| 24 | stop_subsets | 189 |  |  |  |  | 0 |
| 48 | local | 237 |  |  |  |  | 0 |
| 48 | stop_subsets | 123 |  |  |  |  | 0 |
| 96 | local | 314 |  |  |  |  | 0 |
| 96 | stop_subsets | 46 |  |  |  |  | 0 |

## The ten worst cases

| case | gap % | best on | planner | own family | any, its stops | full list | setting | search | search % | setting % | family % | placement % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clustered-n10-f200-27-tight | 100 | full list | 0 | 0 | 0 | 5 | wide | stop_subsets | 0 | 0 | 0 | 100 |
| clustered-n10-f300-12-tight | 100 | full list | 0 | 0 | 0 | 1 | wide | stop_subsets | 0 | 0 | 0 | 100 |
| clustered-n10-f500-20-tight | 100 | full list | 0 | 0 | 0 | 2 | wide | stop_subsets | 0 | 0 | 0 | 100 |
| clustered-n10-f500-23-tight | 100 | full list | 0 | 0 | 0 | 4 | wide | stop_subsets | 0 | 0 | 0 | 100 |
| clustered-n12-f200-10-tight | 100 | full list | 0 | 0 | 0 | 3 | wide | stop_subsets | 0 | 0 | 0 | 100 |
| clustered-n12-f300-16-tight | 100 | full list | 0 | 0 | 0 | 4 | wide | stop_subsets | 0 | 0 | 0 | 100 |
| clustered-n12-f300-6-tight | 100 | full list | 0 | 0 | 0 | 6 | wide | stop_subsets | 0 | 0 | 0 | 100 |
| clustered-n12-f500-14-tight | 100 | full list | 0 | 0 | 0 | 2 | wide | stop_subsets | 0 | 0 | 0 | 100 |
| clustered-n12-f500-18-tight | 100 | full list | 0 | 0 | 0 | 1 | wide | stop_subsets | 0 | 0 | 0 | 100 |
| clustered-n12-f500-29-tight | 100 | full list | 0 | 0 | 0 | 4 | wide | stop_subsets | 0 | 0 | 0 | 100 |

### Where the planner flies nothing

25 cases: the planner's plan serves nothing while a plan solved exactly serves something (*best served*: the most importance such a plan serves in the group).

| family | limit | n | cases | planner's candidate stops | setting | best served |
|---|---|---|---|---|---|---|
| clustered | tight | 6 | 5 | 3 | wide | 4 |
| clustered | tight | 7 | 6 | 3 | wide | 3 |
| clustered | tight | 8 | 3 | 3 | wide | 3 |
| clustered | tight | 10 | 4 | 3 | wide | 5 |
| clustered | tight | 12 | 7 | 3 | wide | 6 |

### The ten worst where the planner flies something

| case | gap % | best on | planner | own family | any, its stops | full list | setting | search | search % | setting % | family % | placement % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clustered-n14-f200-14-tight | 83.333 | full list | 1 | 1 | 1 | 6 | medium | stop_subsets | 0 | 0 | 0 | 83.333 |
| clustered-n16-f500-9-tight | 80 | full list | 1 | 1 | 3 | 5 | wide | stop_subsets | 0 | 0 | 40 | 40 |
| clustered-n12-f500-23-tight | 75 | full list | 1 | 1 | 1 | 4 | wide | stop_subsets | 0 | 0 | 0 | 75 |
| clustered-n12-f500-3-tight | 75 | full list | 1 | 1 | 1 | 4 | medium | stop_subsets | 0 | 0 | 0 | 75 |
| clustered-n6-f200-10-tight | 75 | full list | 1 | 1 | 1 | 4 | wide | exact | 0 | 0 | 0 | 75 |
| clustered-n8-f200-10-tight | 75 | full list | 1 | 1 | 3 | 4 | wide | stop_subsets | 0 | 0 | 50 | 25 |
| tricky-exchange-m12 | 75 | planner's stops | 3 | 12 | 12 |  | narrow | stop_subsets |  |  |  |  |
| tricky-exchange-m14 | 71.429 | planner's stops | 4 | 14 | 14 |  | medium | stop_subsets |  |  |  |  |
| tricky-exchange-m10 | 70 | planner's stops | 3 | 10 | 10 |  | narrow | stop_subsets |  |  |  |  |
| clustered-n10-f200-12-tight | 66.667 | full list | 2 | 2 | 4 | 6 | wide | stop_subsets | 0 | 0 | 33.333 | 33.333 |

## Tricky layouts

| case | n | planner | own family | any, its stops | full list | bound | total % | stops % | at most % | setting | search | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| exchange-m10 | 17 | 3 | 10 | 10 |  | 14 |  | 70 | 78.571 | narrow | stop_subsets | yes |
| exchange-m12 | 19 | 3 | 12 | 12 |  | 16 |  | 75 | 81.25 | narrow | stop_subsets | yes |
| exchange-m14 | 21 | 4 | 14 | 14 |  | 18 |  | 71.429 | 77.778 | medium | stop_subsets | yes |
| exchange-m4 | 11 | 2 | 4 | 4 | 5 |  | 60 | 50 |  | narrow | stop_subsets | yes |
| exchange-m6 | 13 | 2 | 6 | 6 | 6 |  | 66.667 | 66.667 |  | narrow | stop_subsets | yes |
| exchange-m8 | 15 | 3 | 8 | 8 | 8 |  | 62.5 | 62.5 |  | narrow | stop_subsets | yes |
| pentagon-dock | 5 | 4 | 4 | 4 | 5 |  | 20 | 0 |  | medium | exact | yes |
| pentagon-k1 | 5 | 5 | 5 | 5 | 5 |  | 0 | 0 |  | medium | exact | yes |
| pentagon-k2 | 10 | 10 | 10 | 10 | 10 |  | 0 | 0 |  | medium | stop_subsets | yes |
| pentagon-k3 | 15 | 15 | 15 | 15 | 15 |  | 0 | 0 |  | medium | stop_subsets | yes |
| pentagon-k4 | 20 | 20 | 20 | 20 |  | 20 |  | 0 | 0 | medium | stop_subsets | yes |
| pentagon-near | 5 | 3 | 3 | 3 | 5 |  | 40 | 0 |  | medium | exact | yes |

## Parts switched off (step 5.5)

loss = 1 - the variant's served importance over the planner's on the same case; positive means the change served less. Wall-time ratio: variant over planner, median (both measured inside the worker pool, so rough). By size: `switched_by_n.csv`.

| variant | cases | valid | loss % | lo | hi | max | worse | better | time ratio |
|---|---|---|---|---|---|---|---|---|---|
| exact_off | 360 | 360 | 0 | 0 | 0 | 0 | 0 | 0 | 3.29 |
| fixed:medium | 2880 | 2880 | 6.9 | 6.383 | 7.441 | 100 | 855 | 0 | 1.222 |
| fixed:narrow | 2880 | 2880 | 21.145 | 20.311 | 22.009 | 100 | 1875 | 0 | 0.817 |
| fixed:wide | 2880 | 2880 | 6.066 | 5.622 | 6.532 | 100 | 748 | 0 | 1.959 |
| local_only | 2880 | 2880 | 3.328 | 3.044 | 3.639 | 66.667 | 508 | 0 | 3.947 |
| weighted | 2880 | 2880 | 39.089 | 37.349 | 40.852 | 100 | 1262 | 0 | 3.546 |
| whole | 2880 | 2880 | 1.878 | 1.556 | 2.221 | 100 | 234 | 11 | 2.034 |

## Planning time (step 5.6)

| n | cases | planner median s | p95 | solver, its stops | p95 | solver, full | p95 | LP | planner's search |
|---|---|---|---|---|---|---|---|---|---|
| 6 | 20 | 0.007 | 0.033 | 0.002 | 0.003 | 0.007 | 0.013 | 0.005 | exact: 20 |
| 7 | 20 | 0.005 | 0.038 | 0.002 | 0.004 | 0.015 | 0.031 | 0.005 | stop_subsets: 20 |
| 8 | 20 | 0.005 | 0.042 | 0.003 | 0.005 | 0.027 | 0.051 | 0.005 | local: 2; stop_subsets: 18 |
| 10 | 20 | 0.007 | 0.018 | 0.005 | 0.007 | 0.046 | 0.121 | 0.005 | local: 3; stop_subsets: 17 |
| 12 | 20 | 0.008 | 0.036 | 0.007 | 0.016 | 0.159 | 0.359 | 0.005 | local: 5; stop_subsets: 15 |
| 14 | 20 | 0.008 | 0.059 | 0.017 | 0.041 | 1.508 | 4.737 | 0.005 | local: 4; stop_subsets: 16 |
| 16 | 20 | 0.019 | 0.051 | 0.034 | 0.133 | 1.342 | 34.686 | 0.005 | local: 6; stop_subsets: 14 |
| 18 | 20 | 0.018 | 0.07 | 0.214 | 1.044 |  |  | 0.006 | local: 6; stop_subsets: 14 |
| 20 | 20 | 0.03 | 0.111 | 2.093 | 5.28 |  |  | 0.006 | local: 9; stop_subsets: 11 |
| 24 | 20 | 0.059 | 0.172 |  |  |  |  | 0.006 | local: 14; stop_subsets: 6 |
| 48 | 20 | 0.152 | 0.793 |  |  |  |  | 0.008 | local: 18; stop_subsets: 2 |
| 96 | 20 | 0.567 | 1.683 |  |  |  |  | 0.01 | local: 17; stop_subsets: 3 |

## Planner's setting against the formula's (step 5.7)

By all:

| all | cases | agree % | planner | formula | planner->formula |
|---|---|---|---|---|---|
| all | 3000 | 77.833 | medium: 951; narrow: 499; wide: 1550 | medium: 776; narrow: 380; wide: 1844 | medium->narrow: 64; medium->wide: 316; narrow->medium: 113; narrow->wide: 75; wide->medium: 92; wide->narrow: 5 |

By budget:

| budget | cases | agree % | planner | formula | planner->formula |
|---|---|---|---|---|---|
| loose | 1500 | 77.533 | medium: 446; narrow: 241; wide: 813 | medium: 388; narrow: 190; wide: 922 | medium->narrow: 41; medium->wide: 137; narrow->medium: 55; narrow->wide: 38; wide->medium: 65; wide->narrow: 1 |
| none | 1500 | 78.133 | medium: 505; narrow: 258; wide: 737 | medium: 388; narrow: 190; wide: 922 | medium->narrow: 23; medium->wide: 179; narrow->medium: 58; narrow->wide: 37; wide->medium: 27; wide->narrow: 4 |

By n:

| n | cases | agree % | planner | formula | planner->formula |
|---|---|---|---|---|---|
| 6 | 600 | 72.5 | medium: 147; narrow: 200; wide: 253 | medium: 144; narrow: 102; wide: 354 | medium->narrow: 2; medium->wide: 53; narrow->medium: 48; narrow->wide: 55; wide->medium: 4; wide->narrow: 3 |
| 12 | 600 | 76.333 | medium: 172; narrow: 152; wide: 276 | medium: 148; narrow: 108; wide: 344 | medium->narrow: 4; medium->wide: 69; narrow->medium: 32; narrow->wide: 18; wide->medium: 17; wide->narrow: 2 |
| 24 | 600 | 76.167 | medium: 210; narrow: 89; wide: 301 | medium: 166; narrow: 92; wide: 342 | medium->narrow: 24; medium->wide: 69; narrow->medium: 20; narrow->wide: 1; wide->medium: 29 |
| 48 | 600 | 80.333 | medium: 219; narrow: 43; wide: 338 | medium: 160; narrow: 58; wide: 382 | medium->narrow: 27; medium->wide: 61; narrow->medium: 11; narrow->wide: 1; wide->medium: 18 |
| 96 | 600 | 83.833 | medium: 203; narrow: 15; wide: 382 | medium: 158; narrow: 20; wide: 422 | medium->narrow: 7; medium->wide: 64; narrow->medium: 2; wide->medium: 24 |

By field_m:

| field_m | cases | agree % | planner | formula | planner->formula |
|---|---|---|---|---|---|
| 200 | 1000 | 76.6 | medium: 305; narrow: 181; wide: 514 | medium: 252; narrow: 108; wide: 640 | medium->narrow: 1; medium->wide: 135; narrow->medium: 59; narrow->wide: 15; wide->medium: 24 |
| 300 | 1000 | 75.7 | medium: 301; narrow: 173; wide: 526 | medium: 242; narrow: 134; wide: 624 | medium->narrow: 30; medium->wide: 100; narrow->medium: 35; narrow->wide: 38; wide->medium: 36; wide->narrow: 4 |
| 500 | 1000 | 81.2 | medium: 345; narrow: 145; wide: 510 | medium: 282; narrow: 138; wide: 580 | medium->narrow: 33; medium->wide: 81; narrow->medium: 19; narrow->wide: 22; wide->medium: 32; wide->narrow: 1 |

By payload_mb:

| payload_mb | cases | agree % | planner | formula | planner->formula |
|---|---|---|---|---|---|
| 0.25 | 600 | 74.667 | medium: 296; narrow: 278; wide: 26 | medium: 258; narrow: 256; wide: 86 | medium->narrow: 36; medium->wide: 52; narrow->medium: 44; narrow->wide: 14; wide->medium: 6 |
| 0.5 | 600 | 64 | medium: 328; narrow: 164; wide: 108 | medium: 300; narrow: 122; wide: 178 | medium->narrow: 28; medium->wide: 83; narrow->medium: 54; narrow->wide: 19; wide->medium: 29; wide->narrow: 3 |
| 1 | 600 | 66.667 | medium: 232; narrow: 57; wide: 311 | medium: 210; narrow: 2; wide: 388 | medium->wide: 89; narrow->medium: 15; narrow->wide: 42; wide->medium: 52; wide->narrow: 2 |
| 2 | 600 | 85.333 | medium: 86; wide: 514 | medium: 8; wide: 592 | medium->wide: 83; wide->medium: 5 |
| 4 | 600 | 98.5 | medium: 9; wide: 591 | wide: 600 | medium->wide: 9 |

By family:

| family | cases | agree % | planner | formula | planner->formula |
|---|---|---|---|---|---|
| clustered | 1500 | 78.533 | medium: 492; narrow: 122; wide: 886 | medium: 358; narrow: 56; wide: 1086 | medium->wide: 214; narrow->medium: 44; narrow->wide: 25; wide->medium: 36; wide->narrow: 3 |
| spread | 1500 | 77.133 | medium: 459; narrow: 377; wide: 664 | medium: 418; narrow: 324; wide: 758 | medium->narrow: 64; medium->wide: 102; narrow->medium: 69; narrow->wide: 50; wide->medium: 56; wide->narrow: 2 |

## The skip rule on the grid (step 4.10)

A setting is skipped when its knapsack bound on the full list is below the best plan the planner found on any setting. *Wrong*: a skipped setting holds the best plan on the full list (checked where that is solved, up to 16 devices). *Bound below own plan* must be 0.

| n | cases | settings | skipped | skipped % | which | checked | skipped, checked | wrong | bound below own plan |
|---|---|---|---|---|---|---|---|---|---|
| 5 | 3 | 9 | 0 | 0 |  | 9 | 0 | 0 | 0 |
| 6 | 360 | 1080 | 3 | 0.278 | narrow: 3 | 1080 | 3 | 0 | 0 |
| 7 | 360 | 1080 | 2 | 0.185 | narrow: 2 | 1080 | 2 | 0 | 0 |
| 8 | 360 | 1080 | 3 | 0.278 | narrow: 3 | 1080 | 3 | 0 | 0 |
| 10 | 361 | 1083 | 1 | 0.092 | narrow: 1 | 1083 | 1 | 0 | 0 |
| 11 | 1 | 3 | 0 | 0 |  | 3 | 0 | 0 | 0 |
| 12 | 360 | 1080 | 2 | 0.185 | narrow: 2 | 1080 | 2 | 0 | 0 |
| 13 | 1 | 3 | 0 | 0 |  | 3 | 0 | 0 | 0 |
| 14 | 360 | 1080 | 4 | 0.37 | narrow: 4 | 1080 | 4 | 0 | 0 |
| 15 | 2 | 6 | 0 | 0 |  | 6 | 0 | 0 | 0 |
| 16 | 360 | 1080 | 5 | 0.463 | narrow: 5 | 1080 | 5 | 0 | 0 |
| 17 | 1 | 3 | 0 | 0 |  | 0 | 0 | 0 | 0 |
| 18 | 360 | 1080 | 7 | 0.648 | narrow: 7 | 0 | 0 | 0 | 0 |
| 19 | 1 | 3 | 0 | 0 |  | 0 | 0 | 0 | 0 |
| 20 | 361 | 1083 | 6 | 0.554 | narrow: 6 | 0 | 0 | 0 | 0 |
| 21 | 1 | 3 | 0 | 0 |  | 0 | 0 | 0 | 0 |
| 24 | 360 | 1080 | 14 | 1.296 | narrow: 14 | 0 | 0 | 0 | 0 |
| 48 | 360 | 1080 | 62 | 5.741 | narrow: 62 | 0 | 0 | 0 | 0 |
| 96 | 360 | 1080 | 142 | 13.148 | narrow: 142 | 0 | 0 | 0 | 0 |
| all | 4332 | 12996 | 251 | 1.931 | narrow: 251 | 7584 | 20 | 0 | 0 |

## The three settings in separate processes (step 5.8)

Start-up of three worker processes (median): 0.515 s. Speedup = one-after-another over parallel, warm workers; with start-up, the start-up time is added to the parallel run; ceiling = the sum of the three settings' times over the slowest one's.

| n | layouts | sequential s | parallel s | speedup | min | max | ceiling | speedup with start-up | same result |
|---|---|---|---|---|---|---|---|---|---|
| 6 | 10 | 0.026 | 0.013 | 2.057 | 1.646 | 2.309 | 2.205 | 0.049 | 10 |
| 12 | 10 | 0.029 | 0.016 | 1.861 | 1.282 | 2.116 | 1.914 | 0.055 | 10 |
| 24 | 10 | 0.195 | 0.118 | 1.817 | 1.21 | 2.475 | 1.755 | 0.308 | 10 |
| 48 | 10 | 0.697 | 0.409 | 1.534 | 1.303 | 2.076 | 1.544 | 0.727 | 10 |
| 96 | 10 | 2.014 | 1.132 | 1.773 | 1.377 | 2.04 | 1.759 | 1.239 | 10 |

## Charts

`fig_gap_by_n`, `fig_time_by_n`, `fig_setting_map`, `fig_worst_cases` (PNG and PDF; the worst-case chart draws the ten worst where the planner flies something).
