#!/usr/bin/env python3
"""Final accuracy and energy per flight for the paper's Table III approaches (29 Nov 2026).

For each approach in Table III, with one drone at N = 6, under the knee and the stress
budget, over all 40 trials, prints
  - the mean final accuracy after the four flights of each trial (Table III's accuracy
    columns), and
  - the mean propulsion energy per flight in kJ (Section V.B), from the flight model's
    two powers: 143.6 W while flying and 168.5 W while hovering;
  - for the reviewers' concern about tau = 0.71 (not in the paper): the final AUC, and
    the time to the second target, 0.82 (the build plan's, kept as the scorer's second
    tau since 5 Oct 2026), over the trials that reach it, compared on the trials where
    both approaches reach it, with the share of trials that reach it.
Each baseline is then compared with Ferry-Plan the way the paper
compares times: paired by trial, the mean difference with a 95% bootstrap interval
(2,000 resamples), and a Wilcoxon signed-rank test with the Holm correction across
the eight baselines. A difference is marked significant (the table's dagger) when the interval excludes
zero and the corrected p-value is below 0.05. Ferry-Adapt and Ferry-RL are compared
with Ferry-Plan on their own, as in the table.

The trials are read with paper_figures.py's entry(), the same entries the table's
times come from; Ferry-RL comes from its exploratory run (batch2fq), which shares
the 40 seeds. Needs numpy and scipy (pip install scipy).

Usage:
    python3 scripts/exp5/accuracy_energy_stats.py
"""
import importlib.util
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location("paper_figures", Path(__file__).with_name("paper_figures.py"))
pf = importlib.util.module_from_spec(_spec)
sys.modules["paper_figures"] = pf
_spec.loader.exec_module(pf)

from experiments.analysis.stats import holm_bonferroni, paired_wilcoxon_with_cliffs_delta  # noqa: E402

CELLS = ("n6k1_knee", "n6k1_stress")
FERRY = [("Ferry-Plan", pf.S53, "F"), ("Ferry-Adapt", pf.S53, "FX"), ("Ferry-RL", "batch2fq", "FQ-g75")]
BASELINES = [("Deadline-Heuristic", "H1"), ("MAX-AoI", "D1"), ("Oort", "D2"), ("Value-Aware FL", "D3"),
             ("FedEx", "D4"), ("FedEx-Merge", "D4fedex"), ("FedCS", "D5"), ("Model-Aided RL", "E3")]


# (scored column, heading, scale to the printed unit, unit, decimals)
METRICS = [("final_accuracy", "mean final accuracy", 100.0, "pp", 1),
           ("sim_energy_j_mean", "mean propulsion energy per flight", 0.001, "kJ", 2),
           ("final_auc", "mean final AUC", 1.0, "", 4),
           ("sim_s_to_tau0.82", "mean time to 0.82 where reached", 1.0, "s", 1)]


def by_trial(stage: str, cell: str, arm: str, col: str) -> dict:
    out = {}
    for r in pf.entry(stage, "s53x", cell, arm).scored_rows:
        v = pf.SC._num(r.get(col))
        if v is not None:
            out[(r.get("seed"), r.get("trial_index"))] = v
    return out


def boot_ci(d, n=2000, seed=7):
    rng = random.Random(seed)
    ms = sorted(statistics.fmean(rng.choices(d, k=len(d))) for _ in range(n))
    return ms[int(0.025 * n)], ms[int(0.975 * n) - 1]


def compare(ref: dict, other: dict):
    keys = sorted(set(ref) & set(other))
    a, b = [ref[k] for k in keys], [other[k] for k in keys]
    d = [x - y for x, y in zip(a, b)]
    lo, hi = boot_ci(d)
    p = paired_wilcoxon_with_cliffs_delta(a, b).p_value
    return len(keys), statistics.fmean(d), lo, hi, p


def main() -> None:
    for col, heading, k, unit, dp in METRICS:
        for cell in CELLS:
            print(f"== {cell}: {heading}, and Ferry-Plan minus each approach ({unit})")
            plan = {stage: by_trial(stage, cell, "F", col) for stage in (pf.S53, "batch2fq")}
            for label, stage, arm in FERRY:
                v = by_trial(stage, cell, arm, col)
                line = f"  {label:20s} {k * statistics.fmean(v.values()):6.{dp}f}  (n={len(v)})"
                if col == "sim_s_to_tau0.82":
                    line += f"  reach {len(v) / len(by_trial(stage, cell, arm, 'final_accuracy')):.2f}"
                if arm != "F":
                    n, m, lo, hi, p = compare(plan[stage], v)
                    line += f"  diff {k * m:+.{dp + 1}f} [{k * lo:+.{dp + 1}f}, {k * hi:+.{dp + 1}f}] p={p:.3f}"
                print(line)
            rows = []
            for label, arm in BASELINES:
                v = by_trial(pf.S53, cell, arm, col)
                rows.append((label, statistics.fmean(v.values()), len(v)) + compare(plan[pf.S53], v))
            adjusted = holm_bonferroni([r[-1] for r in rows]).adjusted
            for (label, mean, n_v, n, m, lo, hi, p), p_holm in zip(rows, adjusted):
                mark = " significant" if (lo > 0 or hi < 0) and p_holm < 0.05 else ""
                reach = ""
                if col == "sim_s_to_tau0.82":
                    reach = f"  reach {n_v / len(by_trial(pf.S53, cell, dict(BASELINES)[label], 'final_accuracy')):.2f}"
                print(f"  {label:20s} {k * mean:6.{dp}f}  (n={n_v}){reach}  diff {k * m:+.{dp + 1}f} "
                      f"[{k * lo:+.{dp + 1}f}, {k * hi:+.{dp + 1}f}] p={p:.4f} Holm p={p_holm:.4f}{mark}")


if __name__ == "__main__":
    main()
