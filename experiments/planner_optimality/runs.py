"""Planner optimality analysis, Phase 3 runs: step 3.8 (match the planner) and step 3.9 (solver reach).

``match`` (step 3.8): on layouts of at most 6 devices, where the
planner runs its ``exact`` search, with the extra rules off (harness.py), the
planner's served importance must equal the best over the planner's own set
of plans (``exact.solve_grouped``) on the same stops, and the planner's plan
must pass ``check_plan``. Every difference is listed. It also records the
true best on the planner's stops (``exact.solve``: any device at any stop in
reach, repeat visits) and on the full site list, the two gaps of step 3.6.

``reach`` (step 3.9): the solver's time on the planner's stops, from
6 to 24 devices, 20 layouts each, and the largest size every layout
finishes within 60 s and within the table limit (``exact.MAX_CELLS``).

    python -m experiments.planner_optimality.runs match --out results/planner_optimality/phase3
    python -m experiments.planner_optimality.runs reach --out results/planner_optimality/phase3
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from experiments.planner_optimality import layouts as L
from experiments.planner_optimality.exact import MAX_CELLS, TooLarge, solve, solve_grouped
from experiments.planner_optimality.harness import HarnessConfig, instances, run_planner
from experiments.planner_optimality.problem import check_plan

EPS = 1e-9


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:  # pragma: no cover - outside a checkout
        return "unknown"


def _plan_json(plan) -> Dict[str, Any]:
    return {"setting": plan.setting,
            "stops": [[list(s.site), list(s.devices)] for s in plan.stops]}


def _best(insts, fn, plans: Optional[Dict[str, Any]] = None) -> Dict[str, Optional[float]]:
    """Each setting's best value; the best plan over settings goes in ``plans``."""
    out: Dict[str, Optional[float]] = {}
    top = None
    for c, inst in insts.items():
        try:
            sol = fn(c, inst)
        except TooLarge:
            out[c] = None
            continue
        out[c] = sol.value
        if top is None or sol.value > top.value + EPS:
            top = sol
    if plans is not None and top is not None:
        plans.update(_plan_json(top.plan), value=top.value)
    return out


def match_case(layout: L.Layout, config: HarnessConfig, *, full: bool = True) -> Dict[str, Any]:
    world = run_planner(layout, config)
    run = world.run
    ci = instances(world, full=full)
    verdict = check_plan(ci.planner[run.band], run.plan())
    free_plan: Dict[str, Any] = {}
    full_plan: Dict[str, Any] = {}
    grouped = _best(ci.planner, lambda c, inst: solve_grouped(inst, {c: ci.groups[c]}))
    free = _best(ci.planner, lambda c, inst: solve(inst), free_plan)
    fulls = _best(ci.full, lambda c, inst: solve(inst), full_plan) if full else {}
    g = max(v for v in grouped.values() if v is not None)
    row = {
        "layout": layout.to_json() | {"name": layout.name},
        "planner": run.to_json(),
        "planner_valid": verdict.ok, "planner_rule": verdict.rule,
        "planner_checked_value": verdict.value,
        "grouped": grouped, "grouped_best": g,
        "free": free, "free_best": max((v for v in free.values() if v is not None), default=None),
        "full": fulls,
        "full_best": max((v for v in fulls.values() if v is not None), default=None),
        "best_plan_planner_stops": free_plan, "best_plan_full": full_plan,
        "match": verdict.ok and math.isclose(run.value, g, abs_tol=EPS),
    }
    # The planner's own per-class best against the grouped optimum of that class.
    total = math.fsum(float(w) for w in world.scheduler.last_plan.weights.values())
    row["per_class_match"] = {
        pc["band"]: math.isclose(pc["served_share"] * total, grouped[pc["band"]], abs_tol=1e-6)
        for pc in run.per_class
    }
    return row


def cmd_match(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    cells = [(fam, n, f, lim) for fam in (L.FAMILY_SPREAD, L.FAMILY_CLUSTERED)
             for n in (3, 4, 5, 6) for f in (200.0, 300.0, 500.0)
             for lim in (L.LIMIT_LOOSE, L.LIMIT_TIGHT)]
    per_cell = math.ceil(args.count / len(cells))
    t0 = time.perf_counter()
    with (out / "match.jsonl").open("w", encoding="utf-8") as fh:
        for fam, n, f, lim in cells:
            for k in range(per_cell):
                row = match_case(L.make(fam, n, f, k, limit=lim), HarnessConfig())
                rows.append(row)
                fh.write(json.dumps(row) + "\n")
    diffs = [r for r in rows if not r["match"] or not all(r["per_class_match"].values())]
    modes = sorted({r["planner"]["mode"] for r in rows})
    gap_free = [1 - r["planner"]["value"] / r["free_best"] for r in rows if r["free_best"]]
    gap_full = [1 - r["planner"]["value"] / r["full_best"] for r in rows if r["full_best"]]
    summary = {
        "step": "3.8", "commit": _commit(), "cases": len(rows), "seconds": time.perf_counter() - t0,
        "planner_modes": modes,
        "matches": len(rows) - len(diffs), "differences": [
            {"layout": r["layout"]["name"], "planner": r["planner"]["value"],
             "grouped": r["grouped"], "valid": r["planner_valid"], "rule": r["planner_rule"],
             "per_class_match": r["per_class_match"]} for r in diffs],
        "planner_below_free": sum(g > EPS for g in gap_free),
        "planner_below_full": sum(g > EPS for g in gap_full),
        "mean_gap_free": statistics.fmean(gap_free) if gap_free else None,
        "mean_gap_full": statistics.fmean(gap_full) if gap_full else None,
        "max_gap_full": max(gap_full) if gap_full else None,
    }
    (out / "match_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "differences"}, indent=1))
    print(f"{len(diffs)} differences")
    return 0 if not diffs else 1


def cmd_reach(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sizes = list(range(args.n_min, args.n_max + 1, 2))
    rows = []
    t0 = time.perf_counter()
    largest = None
    with (out / "reach.jsonl").open("w", encoding="utf-8") as fh:
        for n in sizes:
            ok_all = True
            for k in range(args.count):
                lay = L.spread(n, args.field, k)
                world = run_planner(lay, HarnessConfig())
                ci = instances(world, full=False)
                per = {}
                total = 0.0
                too_large = False
                for c, inst in ci.planner.items():
                    try:
                        s = solve(inst, max_cells=args.max_cells)
                        per[c] = {"sites": len(inst.sites), "value": s.value, "seconds": s.seconds,
                                  "states": s.states}
                        total += s.seconds
                    except TooLarge as e:
                        per[c] = {"sites": len(inst.sites), "too_large": str(e)}
                        too_large = True
                row = {"n": n, "layout": lay.name, "planner_mode": world.run.mode,
                       "planner_value": world.run.value, "planner_s": world.run.wall_s,
                       "solve_s": total, "too_large": too_large, "per_class": per}
                rows.append(row)
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                ok_all &= (not too_large) and total <= args.limit_s
                print(f"n={n} {lay.name} solve {total:.2f}s too_large={too_large}", flush=True)
            if ok_all:
                largest = n
            elif args.stop_early:
                break
    by_n = {}
    for n in sizes:
        rs = [r for r in rows if r["n"] == n]
        if not rs:
            continue
        done = [r["solve_s"] for r in rs if not r["too_large"]]
        by_n[n] = {"layouts": len(rs), "finished": len(done),
                   "median_s": statistics.median(done) if done else None,
                   "max_s": max(done) if done else None,
                   "too_large": sum(r["too_large"] for r in rs)}
    summary = {"step": "3.9", "commit": _commit(), "field_m": args.field, "limit_s": args.limit_s,
               "max_cells": args.max_cells, "largest_within_limit": largest, "by_n": by_n,
               "seconds": time.perf_counter() - t0}
    (out / "reach_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("match", help="step 3.8: the planner's exact search against the solver")
    m.add_argument("--out", default="results/planner_optimality/phase3")
    m.add_argument("--count", type=int, default=500)
    m.set_defaults(fn=cmd_match)
    r = sub.add_parser("reach", help="step 3.9: how far the solver goes")
    r.add_argument("--out", default="results/planner_optimality/phase3")
    r.add_argument("--n-min", type=int, default=6)
    r.add_argument("--n-max", type=int, default=24)
    r.add_argument("--count", type=int, default=20)
    r.add_argument("--field", type=float, default=300.0)
    r.add_argument("--limit-s", type=float, default=60.0)
    r.add_argument("--max-cells", type=int, default=MAX_CELLS)
    r.add_argument("--stop-early", action="store_true")
    r.set_defaults(fn=cmd_reach)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
