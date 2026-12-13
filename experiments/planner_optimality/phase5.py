"""Planner optimality analysis, Phase 5 runs: the gap study, the parts switched off, planning
time, the tipping point and the parallel test.

The grid is frozen first (step 5.1) and every run reads it::

    python -m experiments.planner_optimality.phase5 grid        # 5.1, 5.2: write grid.json once
    python -m experiments.planner_optimality.phase5 gap         # 5.3, 5.4 (worker processes)
    python -m experiments.planner_optimality.phase5 switched    # 5.5
    python -m experiments.planner_optimality.phase5 tipping     # 5.7
    python -m experiments.planner_optimality.phase5 parallel    # 5.8
    python -m experiments.planner_optimality.phase5 timing      # 5.6 (one process; run it alone)
    python -m experiments.planner_optimality.phase5 all         # all of the above, then the report

``experiments.planner_optimality.phase5_report`` builds the tables and charts (steps 5.9 and
5.10) from the saved files alone. Each run appends one JSON row per case to
``<name>.jsonl`` under ``--out`` (default ``results/planner_optimality/phase5``) and skips
cases already there, so a stopped run resumes; ``--fresh`` starts over.

What each gap row holds (step 5.3). The planner runs unchanged (harness.py,
its extra rules off). On the planner's own stops: the best plan of the
planner's own family (``solve_grouped``: each stop at most once, a subset of
its members) and the best plan of any kind (``solve``: any device at any stop
in reach); on the full site list (stops, device positions, circle crossings)
the best plan where the solver reaches (16 devices). Upper bounds: the LP of
step 3.10 on both lists (on the full list above 16 devices) and the knapsack
bound of step 4.10 on the full list; the bound on a list is the smaller of
those computed. So the gap splits into the search's loss (planner against its
own family), the family's (its family against any plan on its stops) and the
placement's (its stops against the full list). Bounded cases (step 5.4) have
the bounds only. The knapsack bound is kept at every size for each setting:
it is the skip rule's test on the grid (step 4.10), against the plan the
planner found on each setting.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence  # noqa: E402

from experiments.planner_optimality import layouts as L  # noqa: E402

GRID_FILE = "grid.json"
DEFAULT_OUT = "results/planner_optimality/phase5"
EPS = 1e-9

#: The frozen grid (steps 5.1 and 5.2), as settled on 6 Dec 2026:
#: the study's cells with the two random families, 30 layouts a cell, tight
#: and loose at 0.4 and 0.8 of a full tour.
GRID: Dict[str, Any] = {
    "version": 1,
    "settled": "2026-12-06",
    "exact_sizes": [6, 7, 8, 10, 12, 14, 16, 18, 20],
    "bounded_sizes": [24, 48, 96],
    "fields_m": [200.0, 300.0, 500.0],
    "field_meaning": "half-width: devices uniform on [-F, F]^2 around the dock",
    "families": [L.FAMILY_SPREAD, L.FAMILY_CLUSTERED],
    "limits": {L.LIMIT_LOOSE: L.LIMIT_SHARES[L.LIMIT_LOOSE], L.LIMIT_TIGHT: L.LIMIT_SHARES[L.LIMIT_TIGHT]},
    "limit_meaning": "the mission budget as a share of harness.full_tour_s (a tour of every device on the wide setting, its sends and the upload)",
    "per_cell": 30,
    "payload_bytes": L.DEFAULT_SIZE_BYTES,
    "seed_rule": "layouts.layout_seed(n, family, field, index); index 0..per_cell-1",
    "full_list_max_devices": 16,
    "lp_full_max_devices": 96,
    "tricky": "every case in experiments/planner_optimality/tricky.py at its own budget",
    "switched": {
        "6": ["exact_off"],
        "7-20": ["local_only", "whole", "weighted", "fixed:wide", "fixed:medium", "fixed:narrow"],
    },
    "timing": {"per_size": 20, "planner_repeats": 3},
    "tipping": {"sizes": [6, 12, 24, 48, 96], "fields_m": [200.0, 300.0, 500.0],
                "payload_mb": [0.25, 0.5, 1.0, 2.0, 4.0], "per_cell": 10,
                "limits": ["none", L.LIMIT_LOOSE], "beta": 1.022257230140748,
                "beta_source": "results/planner_optimality/phase4/tour_summary.json"},
    "parallel": {"sizes": [6, 12, 24, 48, 96], "per_size": 10, "repeats": 5, "startup_repeats": 3},
}

SWITCHED: Dict[str, Dict[str, Any]] = {
    "exact_off": {"search": {"exact_max_devices": 0}},
    "local_only": {"search": {"exhaustive_max_stops": 0}},
    "whole": {"member_admission": "whole"},
    "weighted": {"coverage_rank": "weighted"},
    "fixed:wide": {"band_class_policy": "fixed:wide", "reference": "wide"},
    "fixed:medium": {"band_class_policy": "fixed:medium", "reference": "medium"},
    "fixed:narrow": {"band_class_policy": "fixed:narrow", "reference": "narrow"},
}


def _commit() -> str:
    """HEAD, with ``+dirty`` when the study's code differs from it (see :func:`code_hash`)."""
    import subprocess

    from experiments.planner_optimality.runs import _commit as c

    head = c()
    try:
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "experiments/planner_optimality"],
                               capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001 - outside a checkout
        dirty = ""
    return head + ("+dirty" if dirty else "")


def code_hash() -> str:
    """A hash of the study's code (``experiments/planner_optimality/*.py`` but the report), line
    endings normalized, so a later commit can be matched to the code that ran."""
    h = hashlib.sha256()
    for path in sorted(Path(__file__).resolve().parent.glob("*.py")):
        if path.name == "phase5_report.py":
            continue
        h.update(path.name.encode())
        h.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def grid_hash(grid: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(grid, sort_keys=True).encode()).hexdigest()[:16]


def load_grid(out: Path) -> Dict[str, Any]:
    path = out / GRID_FILE
    if not path.exists():
        raise SystemExit(f"no frozen grid at {path}: run `phase5 grid` first (step 5.1)")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["hash"] != grid_hash(data["grid"]):
        raise SystemExit(f"{path} was edited after it was frozen")
    return data["grid"]


# --------------------------------------------------------------------------- #
# Cases
# --------------------------------------------------------------------------- #

def case_key(spec: Mapping[str, Any]) -> str:
    if spec["family"] == L.FAMILY_TRICKY:
        return f"tricky-{spec['name']}"
    return f"{spec['family']}-n{spec['n']}-f{spec['field']:g}-{spec['index']}-{spec['limit']}"


def gap_cases(grid: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Every case of the gap study: the exact cells, the bounded cells, the tricky layouts."""
    out = []
    for kind, sizes in (("exact", grid["exact_sizes"]), ("bounded", grid["bounded_sizes"])):
        for n in sizes:
            for fam in grid["families"]:
                for field in grid["fields_m"]:
                    for lim in grid["limits"]:
                        for k in range(grid["per_cell"]):
                            out.append({"kind": kind, "family": fam, "n": n, "field": field,
                                        "limit": lim, "index": k})
    from experiments.planner_optimality import tricky as TR

    for name in TR.names():
        out.append({"kind": "tricky", "family": L.FAMILY_TRICKY, "name": name,
                    "n": TR.case(name).layout.n_devices})
    for spec in out:
        spec["key"] = case_key(spec)
    return out


def layout_of(spec: Mapping[str, Any], payload_bytes: Optional[float] = None) -> L.Layout:
    kw = {} if payload_bytes is None else {"size_bytes": float(payload_bytes)}
    if spec["family"] == L.FAMILY_TRICKY:
        from experiments.planner_optimality import tricky as TR

        lay = TR.case(spec["name"]).layout
        if payload_bytes is not None:
            lay = L.Layout(**{**lay.__dict__, "size_bytes": float(payload_bytes)})
        return lay
    return L.make(spec["family"], spec["n"], spec["field"], spec["index"], limit=spec["limit"], **kw)


def config_of(spec: Mapping[str, Any], **changes: Any):
    from experiments.planner_optimality.harness import HarnessConfig

    if spec["family"] == L.FAMILY_TRICKY:
        from experiments.planner_optimality import tricky as TR

        changes.setdefault("budget_s", TR.case(spec["name"]).budget_s)
    return HarnessConfig(**changes)


# --------------------------------------------------------------------------- #
# Step 5.3 and 5.4: one gap case
# --------------------------------------------------------------------------- #

def _timed(fn: Callable[[], Any]) -> Any:
    t = time.perf_counter()
    try:
        out = fn()
    except Exception as e:  # noqa: BLE001 - TooLarge and the like are recorded
        return {"error": f"{type(e).__name__}: {e}", "seconds": time.perf_counter() - t}
    return out, time.perf_counter() - t


def _plan_json(plan) -> Dict[str, Any]:
    return {"setting": plan.setting, "stops": [[list(s.site), list(s.devices)] for s in plan.stops]}


def gap_case(spec: Mapping[str, Any], grid: Mapping[str, Any]) -> Dict[str, Any]:
    """The planner and every best and bound for one case (module docstring)."""
    from experiments.planner_optimality.bounds import lp_bound
    from experiments.planner_optimality.exact import solve, solve_grouped
    from experiments.planner_optimality.harness import instances, run_planner
    from experiments.planner_optimality.problem import check_plan
    from experiments.planner_optimality.tipping import served_upper_bound

    lay = layout_of(spec)
    n = lay.n_devices
    t0 = time.perf_counter()
    world = run_planner(lay, config_of(spec))
    run = world.run
    full_on = True  # the full list is used at every size: exact, LP or knapsack
    ci = instances(world, full=full_on)
    verdict = check_plan(ci.planner[run.band], run.plan())
    exact = spec["kind"] != "bounded"
    row: Dict[str, Any] = {
        "key": spec["key"], "kind": spec["kind"], "family": spec["family"], "n": n,
        "field_m": lay.field_m, "limit": spec.get("limit"), "index": spec.get("index"),
        "layout": lay.to_json() | {"name": lay.name},
        "planner": run.to_json(), "planner_valid": verdict.ok, "planner_rule": verdict.rule,
        "planner_checked_value": verdict.value,
        "total_weight": math.fsum(d.weight for d in next(iter(ci.planner.values())).devices),
        "sites": {"planner": {c: len(i.sites) for c, i in ci.planner.items()},
                  "full": {c: len(i.sites) for c, i in ci.full.items()}},
        "settings": {},
    }
    best_free = best_full = None
    for c in ci.planner:
        cell: Dict[str, Any] = {}
        if exact:
            got = _timed(lambda: solve_grouped(ci.planner[c], {c: ci.groups[c]}))
            if isinstance(got, dict):
                cell["grouped_error"] = got["error"]
            else:
                cell["grouped"], cell["grouped_s"] = got[0].value, got[1]
            got = _timed(lambda: solve(ci.planner[c]))
            if isinstance(got, dict):
                cell["free_error"] = got["error"]
            else:
                cell["free"], cell["free_s"] = got[0].value, got[1]
                if best_free is None or got[0].value > best_free.value + EPS:
                    best_free = got[0]
            if n <= grid["full_list_max_devices"]:
                got = _timed(lambda: solve(ci.full[c]))
                if isinstance(got, dict):
                    cell["full_error"] = got["error"]
                else:
                    cell["full"], cell["full_s"] = got[0].value, got[1]
                    if best_full is None or got[0].value > best_full.value + EPS:
                        best_full = got[0]
        got = _timed(lambda: lp_bound(ci.planner[c]))
        cell["lp_planner"], cell["lp_planner_s"] = got[0].value, got[1]
        if grid["full_list_max_devices"] < n <= grid["lp_full_max_devices"]:
            got = _timed(lambda: lp_bound(ci.full[c]))
            cell["lp_full"], cell["lp_full_s"] = got[0].value, got[1]
        # At every size: the bound above, and the skip rule's test (step 4.10).
        got = _timed(lambda: served_upper_bound(ci.full[c], ci.full[c].settings[0]))
        cell["knap_full"], cell["knap_full_s"] = got[0], got[1]
        row["settings"][c] = cell
    sets = row["settings"].values()

    def top(key: str) -> Optional[float]:
        vals = [s[key] for s in sets if key in s]
        return max(vals) if vals and len(vals) == len(row["settings"]) else None

    row["grouped_best"] = top("grouped")
    row["free_best"] = top("free")
    row["full_best"] = top("full")
    row["bound_planner"] = top("lp_planner")
    if n > grid["full_list_max_devices"]:  # below it the full list is solved exactly
        fulls = [min(v for v in (s.get("lp_full"), s.get("knap_full")) if v is not None)
                 for s in sets if s.get("lp_full") is not None or s.get("knap_full") is not None]
        row["bound_full"] = max(fulls) if len(fulls) == len(row["settings"]) else None
    else:
        row["bound_full"] = None
    row["best_plan_planner_stops"] = _plan_json(best_free.plan) if best_free else None
    row["best_plan_full"] = _plan_json(best_full.plan) if best_full else None
    row["seconds"] = time.perf_counter() - t0
    return row


# --------------------------------------------------------------------------- #
# Step 5.5: the parts switched off
# --------------------------------------------------------------------------- #

def switched_variants(n: int) -> List[str]:
    if n == 6:
        return ["exact_off"]
    if 7 <= n <= 20:
        return ["local_only", "whole", "weighted", "fixed:wide", "fixed:medium", "fixed:narrow"]
    return []


def switched_cases(grid: Mapping[str, Any]) -> List[Dict[str, Any]]:
    out = []
    for spec in gap_cases(grid):
        if spec["kind"] != "exact":
            continue
        for v in switched_variants(spec["n"]):
            s = dict(spec, variant=v)
            s["key"] = f"{spec['key']}|{v}"
            out.append(s)
    return out


def switched_case(spec: Mapping[str, Any], grid: Mapping[str, Any]) -> Dict[str, Any]:
    from experiments.planner_optimality.harness import instances, run_planner
    from experiments.planner_optimality.problem import check_plan

    lay = layout_of(spec)
    world = run_planner(lay, config_of(spec, **SWITCHED[spec["variant"]]))
    run = world.run
    ci = instances(world, full=False)
    verdict = check_plan(ci.planner[run.band], run.plan())
    return {"key": spec["key"], "case": case_key(spec), "variant": spec["variant"], "n": lay.n_devices,
            "family": spec["family"], "field_m": lay.field_m, "limit": spec["limit"],
            "value": run.value, "band": run.band, "mode": run.mode, "wall_s": run.wall_s,
            "valid": verdict.ok, "per_class": [dict(pc) for pc in run.per_class]}


# --------------------------------------------------------------------------- #
# Step 5.7: the tipping point
# --------------------------------------------------------------------------- #

def tipping_cases(grid: Mapping[str, Any]) -> List[Dict[str, Any]]:
    g = grid["tipping"]
    out = []
    for n in g["sizes"]:
        for field in g["fields_m"]:
            for mb in g["payload_mb"]:
                for fam in grid["families"]:
                    for lim in g["limits"]:
                        for k in range(g["per_cell"]):
                            s = {"family": fam, "n": n, "field": field, "index": k,
                                 "limit": L.LIMIT_LOOSE, "payload_mb": mb, "budget": lim}
                            s["key"] = f"{case_key(s)}|{mb:g}MB|{lim}"
                            out.append(s)
    return out


def predict_setting(lay: L.Layout, rt, beta: float) -> Dict[str, Any]:
    """The formula's pick (T4): each setting's time with its own stop count."""
    from hermes.types import MissionPass

    from experiments.planner_optimality import placement as P
    from experiments.planner_optimality import tipping as TP
    from experiments.planner_optimality.harness import _setting

    session = float(rt.session_bytes(MissionPass.COLLECT))
    classes = rt.plan_classes()
    speed = float(classes[0].model.cruise_speed_m_s)
    upload = float(classes[0].model.ferry.upload_s())
    area = (2.0 * lay.field_m) ** 2
    preds = []
    for c in classes:
        s = _setting(rt, c, session, [i * 0.5 for i in range(int(float(c.radius_m) * 2) + 1)])
        k = len(P.s3a_groups(lay.positions, float(c.radius_m)))
        preds.append(TP.predict(s, lay.n_devices, area, session, stops=k, speed_m_s=speed,
                                upload_s=upload, beta=beta))
    return {"pick": TP.best_setting(preds), "session_bytes": session,
            "predicted_s": {p.setting: p.total_s for p in preds},
            "stops": {p.setting: p.stops for p in preds}}


def tipping_case(spec: Mapping[str, Any], grid: Mapping[str, Any]) -> Dict[str, Any]:
    from experiments.planner_optimality.harness import HarnessConfig, _runtime, run_planner

    lay = layout_of(spec, payload_bytes=spec["payload_mb"] * 1e6)
    cfg = HarnessConfig(budget_s=1e7) if spec["budget"] == "none" else HarnessConfig()
    world = run_planner(lay, cfg)
    pred = predict_setting(lay, _runtime(lay, cfg), grid["tipping"]["beta"])
    return {"key": spec["key"], "n": lay.n_devices, "field_m": lay.field_m, "family": spec["family"],
            "index": spec["index"], "payload_mb": spec["payload_mb"], "budget": spec["budget"],
            "planner_band": world.run.band, "planner_value": world.run.value,
            "planner_mode": world.run.mode, "per_class": [dict(pc) for pc in world.run.per_class],
            "formula": pred["pick"], "predicted_s": pred["predicted_s"], "stops": pred["stops"],
            "session_bytes": pred["session_bytes"], "agree": world.run.band == pred["pick"]}


# --------------------------------------------------------------------------- #
# Running many cases
# --------------------------------------------------------------------------- #

_WORKER_GRID: Dict[str, Any] = {}


def _init_worker(grid: Mapping[str, Any]) -> None:
    _WORKER_GRID.clear()
    _WORKER_GRID.update(grid)


def _call(fn_name: str, spec: Mapping[str, Any]) -> Dict[str, Any]:
    fn = {"gap": gap_case, "switched": switched_case, "tipping": tipping_case}[fn_name]
    try:
        return fn(spec, _WORKER_GRID)
    except Exception as e:  # noqa: BLE001 - one bad case must not stop the grid
        import traceback

        return {"key": spec["key"], "failed": f"{type(e).__name__}: {e}",
                "traceback": traceback.format_exc()[-2000:]}


def _done_keys(path: Path) -> set:
    if not path.exists():
        return set()
    keys = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if "failed" not in row:
                keys.add(row["key"])
    return keys


def _cost(spec: Mapping[str, Any]) -> float:
    """A rough cost so the slowest cases start first."""
    n = spec["n"]
    return n ** 3 * (4.0 if spec.get("limit") == L.LIMIT_LOOSE else 1.0)


def run_many(name: str, specs: Sequence[Mapping[str, Any]], grid: Mapping[str, Any], out: Path, *,
             workers: int, fresh: bool = False) -> int:
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.jsonl"
    if fresh and path.exists():
        path.unlink()
    if path.exists():  # keep finished rows only, so a failed case reruns
        good = [l for l in path.read_text(encoding="utf-8").splitlines()
                if l.strip() and "failed" not in json.loads(l)]
        path.write_text("".join(l + "\n" for l in good), encoding="utf-8")
    done = _done_keys(path)
    todo = sorted((s for s in specs if s["key"] not in done), key=_cost, reverse=True)
    print(f"{name}: {len(specs)} cases, {len(done)} done, {len(todo)} to run, {workers} workers",
          flush=True)
    t0 = time.perf_counter()
    failed = 0
    with path.open("a", encoding="utf-8") as fh:
        if workers <= 1:
            _init_worker(grid)
            results: Iterable[Dict[str, Any]] = (_call(name, s) for s in todo)
            for i, row in enumerate(results, 1):
                failed += "failed" in row
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                if i % 50 == 0:
                    print(f"  {i}/{len(todo)} {time.perf_counter() - t0:.0f}s", flush=True)
        else:
            with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                     initargs=(dict(grid),)) as pool:
                it = iter(todo)
                pending = {pool.submit(_call, name, s) for s in _take(it, workers * 2)}
                i = 0
                while pending:
                    ready, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for f in ready:
                        row = f.result()
                        i += 1
                        failed += "failed" in row
                        fh.write(json.dumps(row) + "\n")
                        fh.flush()
                        if i % 50 == 0:
                            print(f"  {i}/{len(todo)} {time.perf_counter() - t0:.0f}s", flush=True)
                    pending |= {pool.submit(_call, name, s) for s in _take(it, len(ready))}
    print(f"{name}: ran {len(todo)} in {time.perf_counter() - t0:.0f}s, {failed} failed", flush=True)
    return failed


def _take(it: Iterator, k: int) -> List:
    out = []
    for _ in range(k):
        try:
            out.append(next(it))
        except StopIteration:
            break
    return out


# --------------------------------------------------------------------------- #
# Step 5.6: planning time, in one process on an idle machine
# --------------------------------------------------------------------------- #

def timing_cases(grid: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """For each size, ``per_size`` cases drawn evenly (seeded) from its cells."""
    out = []
    by_n: Dict[int, List[Dict[str, Any]]] = {}
    for spec in gap_cases(grid):
        if spec["kind"] in ("exact", "bounded"):
            by_n.setdefault(spec["n"], []).append(spec)
    for n, specs in sorted(by_n.items()):
        pick = random.Random(8050 + n).sample(specs, min(grid["timing"]["per_size"], len(specs)))
        out.extend(sorted(pick, key=lambda s: s["key"]))
    return out


def timing_case(spec: Mapping[str, Any], grid: Mapping[str, Any]) -> Dict[str, Any]:
    from experiments.planner_optimality.bounds import lp_bound
    from experiments.planner_optimality.exact import solve
    from experiments.planner_optimality.harness import instances, run_planner

    lay = layout_of(spec)
    walls = []
    world = None
    for _ in range(grid["timing"]["planner_repeats"]):
        world = run_planner(lay, config_of(spec))
        walls.append(world.run.wall_s)
    n = lay.n_devices
    ci = instances(world, full=n <= grid["full_list_max_devices"])
    row = {"key": spec["key"], "n": n, "kind": spec["kind"], "planner_s": statistics.median(walls),
           "planner_runs_s": walls, "mode": world.run.mode}
    if spec["kind"] == "exact":
        t = time.perf_counter()
        for inst in ci.planner.values():
            solve(inst)
        row["solver_planner_stops_s"] = time.perf_counter() - t
        if n <= grid["full_list_max_devices"]:
            t = time.perf_counter()
            for inst in ci.full.values():
                solve(inst)
            row["solver_full_s"] = time.perf_counter() - t
    t = time.perf_counter()
    for inst in ci.planner.values():
        lp_bound(inst)
    row["lp_planner_s"] = time.perf_counter() - t
    return row


# --------------------------------------------------------------------------- #
# Step 5.8: the three settings in separate processes
# --------------------------------------------------------------------------- #

_PAR: Dict[str, Any] = {}


def _capture(lay: L.Layout, config) -> Dict[str, Any]:
    """Run the planner once and keep the inputs it gave plan_search."""
    import hermes.scheduler.plan.plan_search as PS

    from experiments.planner_optimality.harness import run_planner

    got: Dict[str, Any] = {}
    orig = PS.plan_search

    def spy(setup, entries, **kw):
        got["setup"], got["entries"], got["kw"] = setup, tuple(entries), kw
        return orig(setup, entries, **kw)

    PS.plan_search = spy
    try:
        run_planner(lay, config)
    finally:
        PS.plan_search = orig
    return got


def _summary(result) -> Dict[str, Any]:
    best = result.best
    return {"band": best.band, "served": sorted(str(d) for wp in best.fold.route for d in wp.devices)}


def _par_prepare(layout_json: Mapping[str, Any]) -> bool:
    from experiments.planner_optimality.harness import HarnessConfig

    _PAR.clear()
    _PAR.update(_capture(L.Layout.from_json(layout_json), HarnessConfig()))
    return True


def _par_search(index: int) -> Dict[str, Any]:
    from hermes.scheduler.plan.plan_search import search_class

    t = time.perf_counter()
    res = search_class(_PAR["setup"], _PAR["entries"][index], **_PAR["kw"])
    return {"seconds": time.perf_counter() - t, **_summary(res)}


def _par_noop() -> float:
    import hermes.scheduler.plan.plan_search  # noqa: F401 - the import is the start-up cost

    return time.perf_counter()


def parallel_rows(grid: Mapping[str, Any]) -> Iterator[Dict[str, Any]]:
    from hermes.scheduler.plan.plan_search import search_class

    g = grid["parallel"]
    # Start-up: three fresh processes, each importing the planner, until all answer.
    startups = []
    for _ in range(g["startup_repeats"]):
        t = time.perf_counter()
        pools = [ProcessPoolExecutor(max_workers=1) for _ in range(3)]
        for f in [p.submit(_par_noop) for p in pools]:
            f.result()
        startups.append(time.perf_counter() - t)
        for p in pools:
            p.shutdown()
    yield {"key": "startup", "startup_s": startups}
    pools = [ProcessPoolExecutor(max_workers=1) for _ in range(3)]
    try:
        for f in [p.submit(_par_noop) for p in pools]:
            f.result()
        for n in g["sizes"]:
            for k in range(g["per_size"]):
                from experiments.planner_optimality.harness import HarnessConfig

                lay = L.spread(n, 300.0, k)
                cap = _capture(lay, HarnessConfig())
                setup, entries, kw = cap["setup"], cap["entries"], cap["kw"]
                seq, per_class, seq_out = [], [], None
                for _ in range(g["repeats"]):
                    t = time.perf_counter()
                    outs = []
                    times = []
                    for e in entries:
                        t1 = time.perf_counter()
                        outs.append(_summary(search_class(setup, e, **kw)))
                        times.append(time.perf_counter() - t1)
                    seq.append(time.perf_counter() - t)
                    per_class.append(times)
                    seq_out = outs
                for f in [p.submit(_par_prepare, lay.to_json()) for p in pools]:
                    f.result()
                par, par_out, worker_s = [], None, []
                for _ in range(g["repeats"]):
                    t = time.perf_counter()
                    got = [f.result() for f in [p.submit(_par_search, i) for i, p in enumerate(pools)]]
                    par.append(time.perf_counter() - t)
                    worker_s.append([r["seconds"] for r in got])
                    par_out = [{"band": r["band"], "served": r["served"]} for r in got]
                yield {"key": f"{lay.name}", "n": n, "classes": [e.cls.name for e in entries],
                       "sequential_s": seq, "per_class_s": per_class, "parallel_s": par,
                       "worker_s": worker_s, "same_result": seq_out == par_out}
    finally:
        for p in pools:
            p.shutdown()


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #

def cmd_grid(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / GRID_FILE
    if path.exists() and not args.force:
        print(f"{path} is already frozen (hash {json.loads(path.read_text())['hash']}); --force to rewrite")
        return 0
    cases = gap_cases(GRID)
    data = {"grid": GRID, "hash": grid_hash(GRID), "commit": _commit(), "code": code_hash(),
            "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "counts": {"exact": sum(c["kind"] == "exact" for c in cases),
                       "bounded": sum(c["kind"] == "bounded" for c in cases),
                       "tricky": sum(c["kind"] == "tricky" for c in cases),
                       "switched": len(switched_cases(GRID)), "tipping": len(tipping_cases(GRID)),
                       "timing": len(timing_cases(GRID))}}
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(data["counts"]), "hash", data["hash"])
    return 0


def _summary_file(out: Path, name: str, summary: Dict[str, Any]) -> None:
    summary = {"commit": _commit(), "code": code_hash(), **summary}
    (out / f"{name}_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")


def cmd_gap(args) -> int:
    out = Path(args.out)
    grid = load_grid(out)
    specs = gap_cases(grid)
    if args.only:
        specs = [s for s in specs if s["kind"] == args.only]
    failed = run_many("gap", specs, grid, out, workers=args.workers, fresh=args.fresh)
    _summary_file(out, "gap", {"grid": grid_hash(grid), "cases": len(specs), "failed": failed})
    return 1 if failed else 0


def cmd_switched(args) -> int:
    out = Path(args.out)
    grid = load_grid(out)
    failed = run_many("switched", switched_cases(grid), grid, out, workers=args.workers, fresh=args.fresh)
    _summary_file(out, "switched", {"grid": grid_hash(grid), "failed": failed})
    return 1 if failed else 0


def cmd_tipping(args) -> int:
    out = Path(args.out)
    grid = load_grid(out)
    failed = run_many("tipping", tipping_cases(grid), grid, out, workers=args.workers, fresh=args.fresh)
    _summary_file(out, "tipping", {"grid": grid_hash(grid), "failed": failed})
    return 1 if failed else 0


def cmd_timing(args) -> int:
    out = Path(args.out)
    grid = load_grid(out)
    path = out / "timing.jsonl"
    specs = timing_cases(grid)
    t0 = time.perf_counter()
    with path.open("w", encoding="utf-8") as fh:
        for i, spec in enumerate(specs, 1):
            row = timing_case(spec, grid)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            if i % 20 == 0:
                print(f"  timing {i}/{len(specs)} {time.perf_counter() - t0:.0f}s", flush=True)
    _summary_file(out, "timing", {"grid": grid_hash(grid), "cases": len(specs),
                                  "seconds": time.perf_counter() - t0, "cpu_count": os.cpu_count(),
                                  "note": "one process, nothing else of the study running"})
    return 0


def cmd_parallel(args) -> int:
    out = Path(args.out)
    grid = load_grid(out)
    t0 = time.perf_counter()
    with (out / "parallel.jsonl").open("w", encoding="utf-8") as fh:
        for row in parallel_rows(grid):
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(f"  parallel {row['key']}", flush=True)
    _summary_file(out, "parallel", {"grid": grid_hash(grid), "seconds": time.perf_counter() - t0,
                                    "cpu_count": os.cpu_count()})
    return 0


def cmd_all(args) -> int:
    rc = cmd_grid(argparse.Namespace(out=args.out, force=False))
    for fn in (cmd_gap, cmd_switched, cmd_tipping):
        rc |= fn(argparse.Namespace(out=args.out, workers=args.workers, fresh=args.fresh, only=None))
    rc |= cmd_parallel(args)
    rc |= cmd_timing(args)
    from experiments.planner_optimality import phase5_report

    rc |= phase5_report.main(["--out", args.out])
    return rc


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name: str, fn, help_: str, workers: bool = False) -> argparse.ArgumentParser:
        a = sub.add_parser(name, help=help_)
        a.add_argument("--out", default=DEFAULT_OUT)
        if workers:
            a.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2)))
            a.add_argument("--fresh", action="store_true", help="start over instead of resuming")
        a.set_defaults(fn=fn)
        return a

    add("grid", cmd_grid, "5.1, 5.2: freeze the grid").add_argument("--force", action="store_true")
    add("gap", cmd_gap, "5.3, 5.4: the gap study", True).add_argument(
        "--only", choices=["exact", "bounded", "tricky"])
    add("switched", cmd_switched, "5.5: parts switched off", True)
    add("tipping", cmd_tipping, "5.7: planner's setting against the formula's", True)
    add("parallel", cmd_parallel, "5.8: settings in separate processes")
    add("timing", cmd_timing, "5.6: planning time, one process")
    add("all", cmd_all, "everything, then the report", True)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
