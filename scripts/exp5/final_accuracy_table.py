#!/usr/bin/env python3
"""Final accuracy for the accuracy columns of the paper's Table III (29 Nov 2026).

For each approach in Table III, prints the mean final accuracy after the four flights
of each trial, with one drone at N = 6, under the knee and the stress budget, over
all 40 trials. Each baseline is then compared with Ferry-Plan the way the paper
compares times: paired by trial, the mean difference with a 95% bootstrap interval
(2,000 resamples), and a Wilcoxon signed-rank test with the Holm correction across
the eight baselines. A difference is marked significant (the table's dagger) when the interval excludes
zero and the corrected p-value is below 0.05. Ferry-Adapt and Ferry-RL are compared
with Ferry-Plan on their own, as in the table.

The trials are read with paper_figures.py's entry(), the same entries the table's
times come from; Ferry-RL comes from its exploratory run (batch2fq), which shares
the 40 seeds. Needs numpy and scipy (pip install scipy).

Usage:
    python3 scripts/exp5/final_accuracy_table.py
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


def by_trial(stage: str, cell: str, arm: str) -> dict:
    out = {}
    for r in pf.entry(stage, "s53x", cell, arm).scored_rows:
        v = pf.SC._num(r.get("final_accuracy"))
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
    for cell in CELLS:
        print(f"== {cell}: mean final accuracy (%), and Ferry-Plan minus each approach (pp)")
        plan = {stage: by_trial(stage, cell, "F") for stage in (pf.S53, "batch2fq")}
        for label, stage, arm in FERRY:
            acc = by_trial(stage, cell, arm)
            line = f"  {label:20s} {100 * statistics.fmean(acc.values()):5.1f}  (n={len(acc)})"
            if arm != "F":
                n, m, lo, hi, p = compare(plan[stage], acc)
                line += f"  diff {100 * m:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}] p={p:.3f}"
            print(line)
        rows = []
        for label, arm in BASELINES:
            acc = by_trial(pf.S53, cell, arm)
            rows.append((label, statistics.fmean(acc.values()), len(acc)) + compare(plan[pf.S53], acc))
        adjusted = holm_bonferroni([r[-1] for r in rows]).adjusted
        for (label, mean, n_acc, n, m, lo, hi, p), p_holm in zip(rows, adjusted):
            mark = " significant" if (lo > 0 or hi < 0) and p_holm < 0.05 else ""
            print(f"  {label:20s} {100 * mean:5.1f}  (n={n_acc})  diff {100 * m:+.2f} "
                  f"[{100 * lo:+.2f}, {100 * hi:+.2f}] p={p:.4f} Holm p={p_holm:.4f}{mark}")


if __name__ == "__main__":
    main()
