"""Planner optimality analysis, Phase 4 runs: the placement limit, stop count and importance,
the route search's bad cases, and the tour constant behind the tipping point.

    python -m experiments.planner_optimality.phase4 placement   # steps 4.2, 4.3
    python -m experiments.planner_optimality.phase4 stopcount   # step 4.4
    python -m experiments.planner_optimality.phase4 route       # steps 4.6, 4.7
    python -m experiments.planner_optimality.phase4 tour        # steps 4.8, 4.9

Each writes ``<name>.jsonl`` (one row per case) and ``<name>_summary.json``
under ``--out`` (default ``results/planner_optimality/phase4``), with the git commit.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from experiments.planner_optimality import layouts as L
from experiments.planner_optimality import placement as P
from experiments.planner_optimality import tipping as TP
from experiments.planner_optimality import tricky as TR
from experiments.planner_optimality.exact import solve, solve_grouped
from experiments.planner_optimality.harness import (HarnessConfig, _runtime, _setting, full_tour_s,
                                        instances, run_planner)
from experiments.planner_optimality.problem import Plan, check_plan
from experiments.planner_optimality.runs import _commit

EPS = 1e-9


def _write(out: Path, name: str, rows: List[Dict[str, Any]], summary: Dict[str, Any]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    summary = {"commit": _commit(), **summary}
    (out / f"{name}_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))


def _reaches() -> Dict[str, float]:
    rt = _runtime(L.spread(6, 300, 0), HarnessConfig())
    return {c.name: float(c.radius_m) for c in rt.plan_classes()}


# --------------------------------------------------------------------------- #
# Steps 4.2 and 4.3: the placement limit
# --------------------------------------------------------------------------- #

def cmd_placement(args) -> int:
    reaches = _reaches()
    rows: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    for fam in (L.FAMILY_SPREAD, L.FAMILY_CLUSTERED):
        for n in (6, 12, 24, 48):
            for field in (100.0, 300.0, 500.0):
                for k in range(args.count):
                    lay = L.make(fam, n, field, k)
                    for band, r in reaches.items():
                        groups = P.s3a_groups(lay.positions, r)
                        fewest = P.min_stops(lay.positions, r).count
                        rows.append({"layout": lay.name, "family": fam, "n": n, "field_m": field,
                                     "band": band, "reach_m": r, "stops": len(groups),
                                     "fewest": fewest, "ratio": len(groups) / fewest})
    for name in TR.names():
        if name.startswith("pentagon-k"):
            lay = TR.case(name).layout
            r = reaches["wide"]
            groups = P.s3a_groups(lay.positions, r)
            fewest = P.min_stops(lay.positions, r).count
            rows.append({"layout": lay.name, "family": "tricky", "n": lay.n_devices,
                         "field_m": lay.field_m, "band": "wide", "reach_m": r,
                         "stops": len(groups), "fewest": fewest, "ratio": len(groups) / fewest})
    rand = [r for r in rows if r["family"] != "tricky"]
    summary = {
        "step": "4.2-4.3", "cases": len(rows), "seconds": time.perf_counter() - t0,
        "max_ratio_random": max(r["ratio"] for r in rand),
        "mean_ratio_random": statistics.fmean(r["ratio"] for r in rand),
        "ratio_by_band": {b: {"mean": statistics.fmean(r["ratio"] for r in rand if r["band"] == b),
                              "max": max(r["ratio"] for r in rand if r["band"] == b)}
                          for b in reaches},
        "pentagons": {r["layout"]: [r["stops"], r["fewest"]] for r in rows if r["family"] == "tricky"},
        "over_five": sum(r["ratio"] > 5 + EPS for r in rows),
    }
    _write(Path(args.out), "placement", rows, summary)
    return 0 if summary["over_five"] == 0 else 1


# --------------------------------------------------------------------------- #
# Step 4.4: from stop count to importance
# --------------------------------------------------------------------------- #

def cmd_stopcount(args) -> int:
    """Each pentagon case over a range of limits: the planner (all settings),
    the wide setting searched alone, and each setting's best on its own stops
    and on the full site list."""
    budgets = {"pentagon-near": (60.0, 70.0, 75.0, 80.0, 90.0, 100.0, 120.0),
               "pentagon-dock": (14.0, 16.0, 18.0, 20.0, 22.0, 24.0, 30.0)}
    rows = []
    for name, limits in budgets.items():
        lay = TR.case(name).layout
        for budget in limits:
            w = run_planner(lay, HarnessConfig(budget_s=budget))
            wide = run_planner(lay, HarnessConfig(budget_s=budget, band_class_policy="fixed:wide"))
            ci = instances(w)
            own = {c: solve_grouped(ci.planner[c], {c: ci.groups[c]}).value for c in ci.planner}
            full = {c: solve(ci.full[c]).value for c in ci.full}
            best = max(full.values())
            rows.append({"layout": lay.name, "budget_s": budget, "planner_band": w.run.band,
                         "planner": w.run.value, "wide_alone": wide.run.value,
                         "own_stops": own, "full_list": full,
                         "stops": {c: len(ci.groups[c]) for c in ci.groups}, "best": best,
                         "gap": 1 - w.run.value / best if best > 0 else 0.0,
                         "wide_gap": 1 - own["wide"] / full["wide"] if full["wide"] > 0 else 0.0})
    by_layout = {}
    for name in budgets:
        rs = [r for r in rows if r["layout"] == f"tricky-{name}"]
        by_layout[name] = {"rows": len(rs), "worst_gap": max(r["gap"] for r in rs),
                           "worst_wide_gap": max(r["wide_gap"] for r in rs)}
    summary = {"step": "4.4", "by_layout": by_layout}
    _write(Path(args.out), "stopcount", rows, summary)
    return 0


# --------------------------------------------------------------------------- #
# Steps 4.6 and 4.7: the route search
# --------------------------------------------------------------------------- #

def _class_value(w, band: str) -> float:
    total = math.fsum(float(x) for x in w.scheduler.last_plan.weights.values())
    pc = next(p for p in w.run.per_class if p["band"] == band)
    return pc["served_share"] * total


def _classify(lay: L.Layout, budget: float, band: str) -> Dict[str, Any]:
    """The class searched alone (FB+band) and the move that would fix its loss."""
    w = run_planner(lay, HarnessConfig(budget_s=budget, reference=band,
                                       band_class_policy=f"fixed:{band}"))
    ci = instances(w, full=False)
    inst, groups = ci.planner[band], list(ci.groups[band])
    key = {g.devices: g for g in groups}
    of = {d: g.devices for g in groups for d in g.devices}
    mine = {of[devs[0]] for _, devs in w.run.route}

    def best(stopset) -> float:
        return solve_grouped(inst, {band: [key[k] for k in stopset]}).value

    opt = solve_grouped(inst, {band: groups})
    theirs = {of[s.devices[0]] for s in opt.plan.stops}
    own = w.run.value
    others = [k for k in key if k not in mine]
    if best(mine) > own + EPS:
        kind = "same stops, other order or members"
    elif any(best(mine | {j}) > own + EPS for j in others):
        kind = "one more stop, with a new order"
    elif any(best(mine - {i} | {j}) > own + EPS for i in mine for j in others):
        kind = "one swap"
    else:
        kind = "exchange of two or more"
    return {"own": own, "opt": opt.value, "gap": 1 - own / opt.value if opt.value else 0.0,
            "kind": kind, "planner_stops": len(mine), "opt_stops": len(theirs),
            "shared": len(mine & theirs), "stops": len(groups), "mode": w.run.mode}


def _exchange_scan(ms) -> List[Dict[str, Any]]:
    """The exchange trap over cluster sizes, on the wide setting alone. The
    best is m when the cluster-only plan passes check_plan and the served
    bound of step 4.10 is below m + 1 (every weight is 1), so no solver run
    is needed at sizes where it would be slow."""
    out = []
    for m in ms:
        pts, budget = TR.exchange_trap(m)
        lay = L.Layout(L.FAMILY_TRICKY, len(pts), 300.0, 0, 0, pts,
                       params={"name": f"exchange-m{m}"})
        w = run_planner(lay, HarnessConfig(budget_s=budget, band_class_policy="fixed:wide"))
        inst = instances(w, full=False).planner["wide"]
        groups = instances(w, full=False).groups["wide"]
        cluster = next(g for g in groups if len(g.devices) == m)
        ok = check_plan(inst, Plan("wide", (cluster,)))
        ub = TP.served_upper_bound(inst, inst.settings[0])
        weights = {d.weight for d in inst.devices}
        best = float(m) if ok.ok and ok.value == m and weights == {1.0} and ub < m + 1 else None
        out.append({"m": m, "budget_s": budget, "mode": w.run.mode, "planner": w.run.value,
                    "route": [list(site) for site, _ in w.run.route], "cluster_plan_ok": ok.ok,
                    "upper_bound": ub, "best": best,
                    "gap": (1 - w.run.value / best) if best else None})
    return out


def cmd_route(args) -> int:
    rng = random.Random(args.seed)
    rows: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    for k in range(args.count):
        fam = rng.choice([L.FAMILY_SPREAD, L.FAMILY_CLUSTERED])
        n = rng.randint(7, 13)
        field = rng.choice([150.0, 200.0, 300.0])
        share = rng.choice([0.2, 0.3, 0.4, 0.5, 0.6])
        lay = L.make(fam, n, field, rng.randint(0, 10 ** 6))
        budget = share * full_tour_s(lay)
        w = run_planner(lay, HarnessConfig(budget_s=budget))
        ci = instances(w, full=False)
        classes = []
        for pc in w.run.per_class:
            c = pc["band"]
            g = solve_grouped(ci.planner[c], {c: ci.groups[c]}).value
            classes.append({"band": c, "mode": pc["mode"], "stops": pc["stops"],
                            "own": _class_value(w, c), "grouped": g})
        best = max(r["grouped"] for r in classes)
        row = {"case": k, "layout": lay.name, "family": fam, "n": n, "field_m": field,
               "share": share, "budget_s": budget, "planner_band": w.run.band,
               "planner": w.run.value, "best": best, "classes": classes, "losses": []}
        for r in classes:
            if r["own"] < r["grouped"] - EPS:
                row["losses"].append({"band": r["band"], **_classify(lay, budget, r["band"])})
        rows.append(row)
    traps = []
    for name in TR.names():
        if not name.startswith("exchange-m"):
            continue
        c = TR.case(name)
        fw = run_planner(c.layout, HarnessConfig(budget_s=c.budget_s, band_class_policy="fixed:wide"))
        sw = run_planner(c.layout, HarnessConfig(budget_s=c.budget_s))
        ci = instances(sw, full=False)
        own = {b: solve_grouped(ci.planner[b], {b: ci.groups[b]}).value for b in ci.planner}
        exact = run_planner(c.layout, HarnessConfig(budget_s=c.budget_s, band_class_policy="fixed:wide",
                                                    search={"exact_max_devices": 30})).run
        traps.append({"case": name, "n": c.layout.n_devices, "budget_s": c.budget_s,
                      "wide_mode": fw.run.mode, "wide_value": fw.run.value,
                      "wide_best": own["wide"], "wide_exact_search": exact.value,
                      "planner_band": sw.run.band, "planner": sw.run.value,
                      "best": max(own.values()), "own_by_band": own})
    scan = _exchange_scan(range(4, 31))
    holds = [r["m"] for r in scan if r["planner"] == 2.0 and r["best"] == r["m"]]
    losses = [(row, l) for row in rows for l in row["losses"]]
    kinds: Dict[str, int] = {}
    for _, l in losses:
        kinds[l["kind"]] = kinds.get(l["kind"], 0) + 1
    overall = [1 - r["planner"] / r["best"] for r in rows if r["best"] > 0]
    worst = sorted(losses, key=lambda rl: -rl[1]["gap"])[:args.confirm]
    confirmed = []
    for row, l in worst:
        lay = L.make(row["family"], row["n"], row["field_m"], int(row["layout"].rsplit("-", 1)[1]))
        ex = run_planner(lay, HarnessConfig(budget_s=row["budget_s"], reference=l["band"],
                                            band_class_policy=f"fixed:{l['band']}",
                                            search={"exact_max_devices": 30})).run
        confirmed.append({"layout": row["layout"], "band": l["band"], "local": l["own"],
                          "grouped": l["opt"], "planner_exact_search": ex.value})
    summary = {
        "step": "4.6-4.7", "cases": len(rows), "seconds": time.perf_counter() - t0,
        "layouts_with_a_class_loss": sum(bool(r["losses"]) for r in rows),
        "class_losses": len(losses), "by_mode": {m: sum(l["mode"] == m for _, l in losses)
                                                for m in sorted({l["mode"] for _, l in losses})},
        "by_kind": kinds,
        "mean_class_gap": statistics.fmean(l["gap"] for _, l in losses) if losses else 0.0,
        "worst_class_gap": max((l["gap"] for _, l in losses), default=0.0),
        "planner_below_best_overall": sum(g > EPS for g in overall),
        "mean_overall_gap": statistics.fmean(overall), "worst_overall_gap": max(overall),
        "confirmed_by_planner_exact_search": confirmed,
        "exchange_traps": traps,
        "exchange_scan": scan,
        "exchange_trap_holds_for_m": [min(holds), max(holds)] if holds else None,
    }
    _write(Path(args.out), "route", rows, summary)
    return 0


# --------------------------------------------------------------------------- #
# Steps 4.8 and 4.9: the tour constant and the predicted setting
# --------------------------------------------------------------------------- #

SIZES_MB = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 10.0)


def cmd_tour(args) -> int:
    from hermes.scheduler.routing.two_opt import best_order

    rt = _runtime(L.spread(6, 300, 0), HarnessConfig())
    classes = rt.plan_classes()
    speed = float(classes[0].model.cruise_speed_m_s)
    upload = float(classes[0].model.ferry.upload_s())
    session = 2.0e6  # 1 MB payload: 2 MB a Pass-1 session
    settings = {c.name: _setting(rt, c, session, [i * 0.5 for i in range(int(c.radius_m * 2) + 1)])
                for c in classes}
    rows = []
    t0 = time.perf_counter()
    for n in (6, 8, 12, 16, 24, 32, 48, 64, 96):
        for field in (100.0, 200.0, 300.0, 500.0):
            for k in range(args.count):
                lay = L.spread(n, field, k)
                area = (2.0 * field) ** 2
                row = {"layout": lay.name, "n": n, "field_m": field, "area_m2": area, "bands": {}}
                for c in classes:
                    s = settings[c.name]
                    groups = P.s3a_groups(lay.positions, float(c.radius_m))
                    sites = [g.site for g in groups]
                    order = best_order(sites, (0.0, 0.0), closed=True)
                    path = [(0.0, 0.0)] + [sites[i] for i in order] + [(0.0, 0.0)]
                    length = math.fsum(math.dist(a, b) for a, b in zip(path, path[1:]))
                    inv = math.fsum(1.0 / s.rate_at(math.dist(g.site, lay.positions[m]))
                                    for g in groups for m in g.members)
                    row["bands"][c.name] = {"stops": len(groups), "tour_m": length,
                                            "inv_rate_sum": inv}
                rows.append(row)
    samples = [(b["stops"], r["area_m2"], b["tour_m"]) for r in rows
               for name, b in r["bands"].items() if b["stops"] >= 2]
    beta = TP.fit_beta(samples)
    by_k: Dict[str, Any] = {}
    for lo, hi in ((2, 3), (4, 7), (8, 15), (16, 31), (32, 63), (64, 96)):
        rs = [l / math.sqrt(k * a) for k, a, l in samples if lo <= k <= hi]
        if rs:
            by_k[f"{lo}-{hi}"] = {"count": len(rs), "median": statistics.median(rs),
                                  "within_15pct": sum(abs(x / beta - 1) <= 0.15 for x in rs) / len(rs)}
    agree = total = 0
    near = 0
    for r in rows:
        for mb in SIZES_MB:
            size = 2.0 * mb * 1e6
            meas = {name: b["tour_m"] / speed + size * b["inv_rate_sum"] + upload
                    for name, b in r["bands"].items()}
            preds = [TP.predict(settings[name], r["n"], r["area_m2"], size, stops=b["stops"],
                                speed_m_s=speed, upload_s=upload, beta=beta)
                     for name, b in r["bands"].items()]
            pick = TP.best_setting(preds)
            truth = min(meas, key=meas.get)
            agree += pick == truth
            near += meas[pick] <= 1.10 * meas[truth]
            total += 1
    summary = {"step": "4.8-4.9", "layouts": len(rows), "seconds": time.perf_counter() - t0,
               "beta": beta, "beta_by_stops": by_k, "sizes_mb": list(SIZES_MB),
               "predicted_setting_agrees": agree / total,
               "predicted_setting_within_10pct": near / total, "comparisons": total,
               "speed_m_s": speed, "upload_s": upload}
    _write(Path(args.out), "tour", rows, summary)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn, extra in (("placement", cmd_placement, {"count": 10}),
                            ("stopcount", cmd_stopcount, {}),
                            ("route", cmd_route, {"count": 600, "seed": 2, "confirm": 10}),
                            ("tour", cmd_tour, {"count": 10})):
        s = sub.add_parser(name)
        s.add_argument("--out", default="results/planner_optimality/phase4")
        for k, v in extra.items():
            s.add_argument(f"--{k}", type=int, default=v)
        s.set_defaults(fn=fn)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
