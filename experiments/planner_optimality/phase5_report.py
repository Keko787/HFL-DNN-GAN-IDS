"""Planner optimality analysis, Phase 5 report: statistics, tables and charts (steps 5.9 to
5.11), built from the saved run files alone::

    python -m experiments.planner_optimality.phase5_report [--out results/planner_optimality/phase5]

It reads ``grid.json`` and the ``*.jsonl`` files ``experiments.planner_optimality.phase5``
wrote and never runs the planner or a solver. Under ``<out>/report`` it writes
the CSV tables, ``report.md``, four charts (PNG and PDF) and ``MANIFEST.json``:
the sha256 of every saved file, the commit and the grid's hash.

The gaps are shares of served importance; 0 means as good as the best.

* search: 1 - planner / the best plan of the planner's own family on its stops,
  on the setting it chose
* setting: 1 - that / the best of its family on its stops over every setting
  (the loss from the choice of setting)
* family: 1 - that / the best plan of any kind on the planner's stops
* placement: 1 - that / the best plan on the full site list
* total: 1 - planner / the best plan on the full site list (up to 16 devices)
* stops: 1 - planner / the best plan of any kind on the planner's stops (up to
  20 devices), which is at most the total gap
* at most: 1 - planner / the upper bound on the full list (above 16 devices)
* at_most_knap: 1 - planner / the knapsack bound alone (every size); up to 16
  devices it sits next to the total gap and shows how loose the bound is
* search_any: the search gap on the worst setting, the planner's plan on each
  setting (``per_class``) against its family's best there, whether or not
  the planner chose that setting

Split by value instead of by ratio, (grouped on its setting - planner) +
(grouped - grouped on its setting) + (free - grouped) + (full - free), each
over full, adds up to the total gap; the worst-case chart draws that split.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from experiments.analysis.stats import bootstrap_ci

EPS = 1e-9
BANDS = ("wide", "medium", "narrow")
GAPS = ("search", "setting", "family", "placement", "total", "stops", "at_most", "at_most_knap",
        "search_any")
GAP_LABEL = {
    "search": "search (own family, its setting)",
    "setting": "choice of setting",
    "search_any": "search, worst setting",
    "family": "family (any plan, same stops)",
    "placement": "placement (full site list)",
    "total": "total (full list, exact)",
    "stops": "on its stops (exact)",
    "at_most": "at most (upper bound)",
    "at_most_knap": "at most, knapsack bound (where the best is known)",
}


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #

def read_jsonl(path: Path) -> Tuple[List[Dict[str, Any]], int]:
    """The finished rows of a run file and the number of failed ones."""
    if not path.exists():
        return [], 0
    rows, failed = [], 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "failed" in row:
            failed += 1
        else:
            rows.append(row)
    # A resumed run can hold a key twice (an earlier failure, then a success): keep the last.
    last = {r.get("key"): r for r in rows}
    return list(last.values()), failed


def _ratio_gap(num: Optional[float], den: Optional[float]) -> Optional[float]:
    if num is None or den is None:
        return None
    if den <= EPS:
        return 0.0 if num <= EPS else None
    return 1.0 - num / den


def gaps(row: Mapping[str, Any]) -> Dict[str, Optional[float]]:
    """Every gap of one gap row (module docstring), None where it was not computed."""
    p = row["planner"]["value"]
    g, f, full = row.get("grouped_best"), row.get("free_best"), row.get("full_best")
    settings = row.get("settings") or {}
    gb = (settings.get(row["planner"]["band"]) or {}).get("grouped")
    tw = row.get("total_weight")
    own = {pc["band"]: float(pc.get("served_share") or 0.0) * tw
           for pc in row["planner"].get("per_class", []) if "band" in pc} if tw is not None else {}
    per_setting = [_ratio_gap(own[c], cell.get("grouped")) for c, cell in settings.items() if c in own]
    per_setting = [v for v in per_setting if v is not None]
    knap = [cell["knap_full"] for cell in settings.values() if cell.get("knap_full") is not None]
    out = {
        "search": _ratio_gap(p, gb),
        "setting": _ratio_gap(gb, g),
        "search_any": max(per_setting) if per_setting and len(per_setting) == len(settings) else None,
        "family": _ratio_gap(g, f),
        "placement": _ratio_gap(f, full),
        "total": _ratio_gap(p, full),
        "stops": _ratio_gap(p, f),
        "at_most": _ratio_gap(p, row.get("bound_full")) if full is None else None,
        "at_most_stops": _ratio_gap(p, row.get("bound_planner")),
        "at_most_knap": _ratio_gap(p, max(knap)) if knap and len(knap) == len(settings) else None,
        "knap_slack": _ratio_gap(full, max(knap)) if knap and len(knap) == len(settings) else None,
    }
    if full is not None and full > EPS and None not in (g, f, gb):
        out["split_search"] = (gb - p) / full
        out["split_setting"] = (g - gb) / full
        out["split_family"] = (f - g) / full
        out["split_placement"] = (full - f) / full
    return out


def known_gap(row: Mapping[str, Any]) -> Tuple[Optional[float], str]:
    """The gap to the best plan solved exactly: on the full list, else on the planner's stops."""
    g = gaps(row)
    if g["total"] is not None:
        return g["total"], "full list"
    if g["stops"] is not None:
        return g["stops"], "planner's stops"
    return None, ""


# --------------------------------------------------------------------------- #
# Statistics (step 5.9)
# --------------------------------------------------------------------------- #

def ci(values: Sequence[float]) -> Dict[str, Any]:
    """Mean with a 95% percentile bootstrap interval (stats.bootstrap_ci, its fixed seed)."""
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return {"n": 0, "mean": None, "lo": None, "hi": None, "max": None}
    mean, lo, hi = bootstrap_ci(vals, np.mean)
    return {"n": len(vals), "mean": mean, "lo": lo, "hi": hi, "max": max(vals)}


def gap_cells(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Mean gap with its interval for every cell of the grid (kind, family, n, field, limit)."""
    cells: Dict[Tuple, List[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        if r["kind"] in ("exact", "bounded"):
            cells[(r["kind"], r["family"], r["n"], r["field_m"], r["limit"])].append(r)
    out = []
    for (kind, fam, n, field, lim), rs in sorted(cells.items(), key=lambda kv: (kv[0][2], kv[0][1], kv[0][3], kv[0][4])):
        gs = [gaps(r) for r in rs]
        rec: Dict[str, Any] = {"kind": kind, "family": fam, "n": n, "field_m": field, "limit": lim,
                               "cases": len(rs), "planner_invalid": sum(not r["planner_valid"] for r in rs)}
        for k in GAPS:
            c = ci([g[k] for g in gs if g[k] is not None])
            for part in ("mean", "lo", "hi", "max"):
                rec[f"{k}_{part}"] = c[part]
        out.append(rec)
    return out


def gap_by_n(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """The gaps pooled over families and fields, for each size and time limit."""
    groups: Dict[Tuple, List[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        if r["kind"] in ("exact", "bounded"):
            groups[(r["n"], r["limit"])].append(r)
            groups[(r["n"], "both")].append(r)
    out = []
    for (n, lim), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        gs = [gaps(r) for r in rs]
        rec: Dict[str, Any] = {"n": n, "limit": lim, "cases": len(rs)}
        for k in GAPS:
            c = ci([g[k] for g in gs if g[k] is not None])
            rec[f"{k}_n"] = c["n"]
            for part in ("mean", "lo", "hi", "max"):
                rec[f"{k}_{part}"] = c[part]
        for ref in ("total", "stops"):
            known = [g[ref] for g in gs if g[ref] is not None]
            rec[f"share_best_{ref}"] = (statistics.fmean([1.0 if v <= EPS else 0.0 for v in known])
                                        if known else None)
        slack = [g["knap_slack"] for g in gs if g["knap_slack"] is not None]
        rec["knap_slack_mean"] = statistics.fmean(slack) if slack else None
        out.append(rec)
    return out


def by_mode(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Which search the planner used, by size, with its mean search gap."""
    groups: Dict[Tuple, List[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        if r["kind"] in ("exact", "bounded"):
            groups[(r["n"], r["planner"]["mode"])].append(r)
    out = []
    for (n, mode), rs in sorted(groups.items()):
        s = [gaps(r)["search"] for r in rs]
        s = [v for v in s if v is not None]
        a = [gaps(r)["search_any"] for r in rs]
        a = [v for v in a if v is not None]
        out.append({"n": n, "mode": mode, "cases": len(rs),
                    "search_gap_mean": statistics.fmean(s) if s else None,
                    "search_gap_max": max(s) if s else None,
                    "search_any_mean": statistics.fmean(a) if a else None,
                    "search_any_max": max(a) if a else None,
                    "below_own_family": sum(v > EPS for v in s)})
    return out


def worst(rows: Sequence[Mapping[str, Any]], k: int = 10, flown_only: bool = False) -> List[Dict[str, Any]]:
    """The k cases furthest from the best plan solved exactly (ties: by key); with
    ``flown_only``, only those where the planner's plan serves something."""
    scored = []
    for r in rows:
        if r["kind"] == "bounded" or (flown_only and r["planner"]["value"] <= EPS):
            continue
        gap, ref = known_gap(r)
        if gap is not None:
            scored.append((gap, r["key"], r, ref))
    scored.sort(key=lambda t: (-t[0], t[1]))
    out = []
    for gap, key, r, ref in scored[:k]:
        g = gaps(r)
        out.append({"key": key, "n": r["n"], "family": r["family"], "field_m": r["field_m"],
                    "limit": r["limit"], "gap": gap, "reference": ref,
                    "planner": r["planner"]["value"], "grouped": r.get("grouped_best"),
                    "free": r.get("free_best"), "full": r.get("full_best"),
                    "band": r["planner"]["band"], "mode": r["planner"]["mode"],
                    "split_search": g.get("split_search"), "split_setting": g.get("split_setting"),
                    "split_family": g.get("split_family"), "split_placement": g.get("split_placement")})
    return out


def empty_plans(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Cases where the planner flies nothing though a plan solved exactly serves something."""
    groups: Dict[Tuple, List[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        best = max(v for v in (r.get("full_best"), r.get("free_best"), 0.0) if v is not None)
        if r["planner"]["value"] <= EPS and best > EPS:
            groups[(r["family"], r["limit"], r["n"])].append(r)
    return [{"family": fam, "limit": lim, "n": n, "cases": len(rs),
             "candidates": ", ".join(sorted({str(r["planner"].get("n_candidates")) for r in rs})),
             "setting": ", ".join(sorted({r["planner"]["band"] for r in rs})),
             "best_served_max": max(max(v for v in (r.get("full_best"), r.get("free_best"), 0.0)
                                        if v is not None) for r in rs)}
            for (fam, lim, n), rs in sorted(groups.items())]


def tricky_table(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for r in sorted((r for r in rows if r["kind"] == "tricky"), key=lambda r: r["key"]):
        g = gaps(r)
        out.append({"case": r["key"].removeprefix("tricky-"), "n": r["n"],
                    "planner": r["planner"]["value"], "band": r["planner"]["band"],
                    "mode": r["planner"]["mode"], "grouped": r.get("grouped_best"),
                    "free": r.get("free_best"), "full": r.get("full_best"),
                    "bound_full": r.get("bound_full"), "total": g["total"], "stops": g["stops"],
                    "at_most": g["at_most"], "valid": r["planner_valid"]})
    return out


def skip_rows(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """The skip rule (T4 Prop. 10, step 4.10) on the grid, one row per case and setting.

    A setting is skipped when its knapsack bound on the full list is below the
    best plan the planner found on any setting (``per_class``: served share
    times the total weight). It is wrong when the skipped setting holds the
    best plan on the full list, known up to 16 devices.
    """
    out = []
    for r in rows:
        settings, tw = r.get("settings") or {}, r.get("total_weight")
        if not settings or tw is None or any("knap_full" not in c for c in settings.values()):
            continue
        known = {pc["band"]: float(pc.get("served_share") or 0.0) * tw
                 for pc in r["planner"].get("per_class", []) if "band" in pc}
        if set(known) != set(settings):
            continue
        top = max(known.values())
        fulls = {c: cell.get("full") for c, cell in settings.items()}
        best_full = None if None in fulls.values() else max(fulls.values())
        for c, cell in settings.items():
            skipped = cell["knap_full"] < top - 1e-9
            holds = None if best_full is None else fulls[c] >= best_full - 1e-9
            out.append({"key": r["key"], "kind": r["kind"], "n": r["n"], "limit": r["limit"],
                        "setting": c, "bound": cell["knap_full"], "own_plan": known[c],
                        "top_plan": top, "skipped": skipped, "holds_best": holds,
                        "wrong": bool(skipped and holds),
                        "bound_below_own_plan": cell["knap_full"] < known[c] - 1e-6})
    return out


def skip_table(srows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """The skip rule by size: how often it skips, and whether it was ever wrong."""
    groups: Dict[Any, List[Mapping[str, Any]]] = defaultdict(list)
    for r in srows:
        groups[r["n"]].append(r)
        groups["all"].append(r)
    out = []
    for n, rs in sorted(groups.items(), key=lambda kv: (isinstance(kv[0], str), kv[0] if not isinstance(kv[0], str) else 0)):
        checked = [r for r in rs if r["holds_best"] is not None]
        out.append({"n": n, "settings": len(rs), "cases": len({r["key"] for r in rs}),
                    "skipped": sum(r["skipped"] for r in rs),
                    "skipped_share": statistics.fmean(1.0 if r["skipped"] else 0.0 for r in rs),
                    "by_setting": dict(sorted(Counter(r["setting"] for r in rs if r["skipped"]).items())),
                    "checked": len(checked), "skipped_checked": sum(r["skipped"] for r in checked),
                    "wrong": sum(r["wrong"] for r in rs),
                    "bound_below_own_plan": sum(r["bound_below_own_plan"] for r in rs)})
    return out


def switched_table(rows: Sequence[Mapping[str, Any]], gap_rows: Sequence[Mapping[str, Any]]
                   ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Each part switched off against the planner as it is, overall and by size.

    loss = 1 - variant / planner (positive: the change served less).
    """
    base = {r["key"]: r for r in gap_rows}
    groups: Dict[Tuple, List[Tuple[float, float, bool, float, float]]] = defaultdict(list)
    for r in rows:
        b = base.get(r["case"])
        if b is None:
            continue
        bv, vv = b["planner"]["value"], r["value"]
        loss = _ratio_gap(vv, bv)
        if loss is None:
            continue
        item = (loss, vv - bv, r["valid"], r["wall_s"], b["planner"]["wall_s"])
        groups[(r["variant"], "all")].append(item)
        groups[(r["variant"], r["n"])].append(item)
    overall, by_size = [], []
    for (variant, n), items in sorted(groups.items(), key=lambda kv: (kv[0][0], str(kv[0][1]).zfill(4))):
        c = ci([i[0] for i in items])
        rec = {"variant": variant, "n": n, "cases": len(items), "valid": sum(i[2] for i in items),
               "loss_mean": c["mean"], "loss_lo": c["lo"], "loss_hi": c["hi"], "loss_max": c["max"],
               "worse": sum(i[1] < -EPS for i in items), "better": sum(i[1] > EPS for i in items),
               "wall_ratio_median": statistics.median(i[3] / i[4] for i in items if i[4] > 0)
               if any(i[4] > 0 for i in items) else None}
        (overall if n == "all" else by_size).append(rec)
    return overall, by_size


def timing_table(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Median and 95th percentile of each time, by size (step 5.6)."""
    fields = ("planner_s", "solver_planner_stops_s", "solver_full_s", "lp_planner_s")
    by_n: Dict[int, List[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        by_n[r["n"]].append(r)
    out = []
    for n, rs in sorted(by_n.items()):
        rec: Dict[str, Any] = {"n": n, "cases": len(rs)}
        for f in fields:
            vals = [r[f] for r in rs if f in r]
            rec[f"{f}_median"] = float(np.median(vals)) if vals else None
            rec[f"{f}_p95"] = float(np.percentile(vals, 95)) if vals else None
        rec["modes"] = dict(sorted(Counter(r["mode"] for r in rs).items()))
        out.append(rec)
    return out


def tipping_tables(rows: Sequence[Mapping[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """How often the planner's setting is the formula's (step 5.7), overall and by each factor."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    for factor in ("all", "budget", "n", "field_m", "payload_mb", "family"):
        groups: Dict[Any, List[Mapping[str, Any]]] = defaultdict(list)
        for r in rows:
            groups["all" if factor == "all" else r[factor]].append(r)
        recs = []
        for key, rs in sorted(groups.items(), key=lambda kv: str(kv[0]) if factor in ("all", "budget", "family") else kv[0]):
            c = Counter((r["planner_band"], r["formula"]) for r in rs)
            recs.append({factor: key, "cases": len(rs), "agree": sum(r["agree"] for r in rs),
                         "agree_share": statistics.fmean(1.0 if r["agree"] else 0.0 for r in rs),
                         "planner_picks": dict(sorted(Counter(r["planner_band"] for r in rs).items())),
                         "formula_picks": dict(sorted(Counter(r["formula"] for r in rs).items())),
                         "disagreements": {f"{a}->{b}": k for (a, b), k in sorted(c.items()) if a != b}})
        out[factor] = recs
    return out


def parallel_table(rows: Sequence[Mapping[str, Any]]) -> Tuple[List[Dict[str, Any]], Optional[float]]:
    """Speedup of the three settings in separate processes, by size (step 5.8)."""
    startup = [r for r in rows if r.get("key") == "startup"]
    start_s = statistics.median(startup[0]["startup_s"]) if startup else None
    by_n: Dict[int, List[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        if r.get("key") != "startup":
            by_n[r["n"]].append(r)
    out = []
    for n, rs in sorted(by_n.items()):
        seq = [statistics.median(r["sequential_s"]) for r in rs]
        par = [statistics.median(r["parallel_s"]) for r in rs]
        ceiling = [statistics.median(sum(t) / max(t) for t in r["per_class_s"] if max(t) > 0) for r in rs]
        speed = [s / p for s, p in zip(seq, par) if p > 0]
        rec = {"n": n, "layouts": len(rs), "sequential_s_median": statistics.median(seq),
               "parallel_s_median": statistics.median(par), "speedup_median": statistics.median(speed),
               "speedup_min": min(speed), "speedup_max": max(speed),
               "ceiling_median": statistics.median(ceiling),
               "same_result": sum(r["same_result"] for r in rs)}
        if start_s is not None:
            rec["startup_s"] = start_s
            rec["speedup_with_startup_median"] = statistics.median(
                s / (p + start_s) for s, p in zip(seq, par))
            rec["saved_s_median"] = statistics.median(s - p for s, p in zip(seq, par))
        out.append(rec)
    return out, start_s


# --------------------------------------------------------------------------- #
# Writing tables
# --------------------------------------------------------------------------- #

def _fmt(v: Any, digits: int = 4) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        if math.isnan(v):
            return ""
        return f"{v:.{digits}g}" if abs(v) >= 1e4 or (v != 0 and abs(v) < 1e-3) else f"{v:.{digits}f}".rstrip("0").rstrip(".") or "0"
    if isinstance(v, dict):
        return "; ".join(f"{k}: {x}" for k, x in v.items())
    return str(v)


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    cols: List[str] = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            w.writerow([json.dumps(r[c]) if isinstance(r.get(c), (dict, list)) else
                        ("" if r.get(c) is None else r.get(c)) for c in cols])


def md_table(rows: Sequence[Mapping[str, Any]], cols: Sequence[Tuple[str, str]], digits: int = 4) -> str:
    if not rows:
        return "_No rows._\n"
    head = "| " + " | ".join(h for _, h in cols) + " |"
    rule = "|" + "|".join("---" for _ in cols) + "|"
    body = ["| " + " | ".join(_fmt(r.get(c), digits) for c, _ in cols) + " |" for r in rows]
    return "\n".join([head, rule, *body]) + "\n"


def _pct(rows: Iterable[Dict[str, Any]], keys: Sequence[str]) -> List[Dict[str, Any]]:
    """Copies with the given share columns as percentages."""
    out = []
    for r in rows:
        r = dict(r)
        for k in keys:
            if r.get(k) is not None:
                r[k] = 100.0 * r[k]
        out.append(r)
    return out


# --------------------------------------------------------------------------- #
# Charts (step 5.10)
# --------------------------------------------------------------------------- #

LINE = {  # greyscale and marker-coded, as in the paper's figures (figstyle.py)
    "total": dict(color="black", marker="o", ls="-"),
    "stops": dict(color="0.35", marker="s", ls="--"),
    "at_most": dict(color="0.55", marker="^", ls=":", mfc="white"),
    "at_most_knap": dict(color="0.55", marker="v", ls=":", mfc="white"),
}
BAND_SHADE = {"wide": "0.88", "medium": "0.62", "narrow": "0.30"}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.hashsalt": "8050", "pdf.fonttype": 42})
    return plt


def _save(fig, base: Path) -> List[Path]:
    paths = [base.with_suffix(".png"), base.with_suffix(".pdf")]
    fig.savefig(paths[0], dpi=150, bbox_inches="tight", metadata={"Software": None})
    fig.savefig(paths[1], bbox_inches="tight", metadata={"CreationDate": None, "Producer": None,
                                                         "Creator": None})
    return paths


SIZE_LABELS = (6, 8, 12, 16, 24, 48, 96)


def _size_axis(ax, sizes: Sequence[int]) -> None:
    ax.set_xscale("log")
    ax.set_xticks(list(sizes))
    ax.set_xticklabels([str(s) if s in SIZE_LABELS or len(sizes) <= 6 else "" for s in sizes])
    ax.minorticks_off()
    ax.set_xlabel("devices")


def chart_gap_by_n(by_n: Sequence[Mapping[str, Any]], base: Path) -> List[Path]:
    plt = _plt()
    limits = [l for l in ("loose", "tight") if any(r["limit"] == l for r in by_n)]
    fig, axes = plt.subplots(1, max(1, len(limits)), figsize=(7.2, 3.0), sharey=True, squeeze=False)
    sizes = sorted({r["n"] for r in by_n})
    top = 0.0
    for ax, lim in zip(axes[0], limits):
        rs = [r for r in by_n if r["limit"] == lim]
        for k in ("total", "stops", "at_most", "at_most_knap"):
            pts = [(r["n"], 100 * r[f"{k}_mean"], 100 * r[f"{k}_lo"], 100 * r[f"{k}_hi"])
                   for r in rs if r[f"{k}_mean"] is not None
                   and (k != "at_most_knap" or r.get("total_mean") is not None)]
            if not pts:
                continue
            x, m, lo, hi = map(np.array, zip(*pts))
            yerr = np.maximum(np.vstack([m - lo, hi - m]), 0.0)
            ax.errorbar(x, m, yerr=yerr, capsize=2.5, lw=1.2, ms=4.5,
                        label=GAP_LABEL[k], **LINE[k])
            top = max(top, float(hi.max()))
        _size_axis(ax, sizes)
        ax.set_title(f"{lim} time limit")
        ax.grid(axis="y", color="0.9", lw=0.6)
    axes[0][0].set_ylabel("gap to the best (% of importance)")
    axes[0][0].set_ylim(0, max(1.0, top * 1.1))
    handles, labels = axes[0][0].get_legend_handles_labels()
    for ax in axes[0][1:]:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    fig.legend(handles, labels, frameon=False, fontsize=7.5, loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, -0.02))
    fig.text(0.5, -0.17, "Mean over families and fields; whiskers: 95% bootstrap interval.\n"
             "Above 16 devices only the bound is known; up to 16 the knapsack bound's line "
             "shows how far it sits above the true gap.", ha="center", va="top", fontsize=7)
    paths = _save(fig, base)
    plt.close(fig)
    return paths


def chart_time_by_n(timing: Sequence[Mapping[str, Any]], base: Path) -> List[Path]:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    series = (("planner_s", "planner", "black", "o"),
              ("solver_planner_stops_s", "solver, planner's stops", "0.35", "s"),
              ("solver_full_s", "solver, full site list", "0.55", "D"),
              ("lp_planner_s", "LP bound, planner's stops", "0.55", "^"))
    sizes = [r["n"] for r in timing]
    for key, label, color, marker in series:
        pts = [(r["n"], r[f"{key}_median"], r[f"{key}_p95"]) for r in timing if r.get(f"{key}_median")]
        if not pts:
            continue
        x, med, p95 = map(np.array, zip(*pts))
        ax.plot(x, med, color=color, marker=marker, lw=1.2, ms=4, label=f"{label} (median)")
        ax.plot(x, p95, color=color, marker=marker, lw=0.8, ms=3, ls=":", mfc="white")
    ax.set_yscale("log")
    _size_axis(ax, sizes)
    ax.set_ylabel("seconds (dotted: 95th percentile)")
    ax.grid(axis="y", color="0.9", lw=0.6, which="major")
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    paths = _save(fig, base)
    plt.close(fig)
    return paths


def _majority(values: Sequence[str]) -> str:
    c = Counter(values)
    return sorted(c.items(), key=lambda kv: (-kv[1], BANDS.index(kv[0]) if kv[0] in BANDS else 9))[0][0]


def chart_setting_map(rows: Sequence[Mapping[str, Any]], base: Path) -> List[Path]:
    """Shade: the planner's usual setting. Letter: the formula's usual one. Number: % agreeing."""
    plt = _plt()
    budgets = [b for b in ("none", "loose") if any(r["budget"] == b for r in rows)]
    fields = sorted({r["field_m"] for r in rows})
    sizes = sorted({r["n"] for r in rows})
    payloads = sorted({r["payload_mb"] for r in rows})
    fig, axes = plt.subplots(len(budgets), len(fields), figsize=(2.4 * len(fields) + 0.6, 2.2 * len(budgets) + 0.4),
                             squeeze=False)
    for bi, budget in enumerate(budgets):
        for fi, field in enumerate(fields):
            ax = axes[bi][fi]
            for yi, n in enumerate(sizes):
                for xi, mb in enumerate(payloads):
                    cell = [r for r in rows if r["budget"] == budget and r["field_m"] == field
                            and r["n"] == n and r["payload_mb"] == mb]
                    if not cell:
                        continue
                    pb = _majority([r["planner_band"] for r in cell])
                    fb = _majority([r["formula"] for r in cell])
                    agree = 100.0 * statistics.fmean(1.0 if r["agree"] else 0.0 for r in cell)
                    shade = BAND_SHADE.get(pb, "1.0")
                    ax.add_patch(plt.Rectangle((xi, yi), 1, 1, facecolor=shade, edgecolor="white", lw=1.2))
                    tc = "white" if pb == "narrow" else "black"
                    ax.text(xi + 0.5, yi + 0.5, f"{fb[0].upper()}\n{agree:.0f}", ha="center", va="center",
                            fontsize=6.5, color=tc, fontweight="bold" if pb != fb else "normal")
            ax.set_xlim(0, len(payloads))
            ax.set_ylim(0, len(sizes))
            ax.set_xticks([i + 0.5 for i in range(len(payloads))])
            ax.set_xticklabels([f"{p:g}" for p in payloads], fontsize=7)
            ax.set_yticks([i + 0.5 for i in range(len(sizes))])
            ax.set_yticklabels([str(s) for s in sizes], fontsize=7)
            ax.tick_params(length=0)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(f"{field:g} m, {'no time limit' if budget == 'none' else budget + ' limit'}", fontsize=8)
            if bi == len(budgets) - 1:
                ax.set_xlabel("data per device (MB)", fontsize=7.5)
            if fi == 0:
                ax.set_ylabel("devices", fontsize=7.5)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=BAND_SHADE[b], edgecolor="0.5", lw=0.5) for b in BANDS]
    fig.legend(handles, [f"planner picks {b}" for b in BANDS], loc="lower center", ncol=3, frameon=False,
               fontsize=7.5, bbox_to_anchor=(0.5, -0.06))
    fig.text(0.5, -0.11, "Letter: the formula's pick (bold where it differs); number: % of layouts "
             "where the two agree.", ha="center", fontsize=7)
    fig.tight_layout()
    paths = _save(fig, base)
    plt.close(fig)
    return paths


def chart_worst(worst_rows: Sequence[Mapping[str, Any]], base: Path, note: str = "") -> List[Path]:
    plt = _plt()
    rows = list(reversed(worst_rows))
    fig, ax = plt.subplots(figsize=(6.4, 0.32 * max(3, len(rows)) + 0.9))
    parts = (("split_search", "search", "black"), ("split_setting", "setting", "0.35"),
             ("split_family", "family", "0.6"), ("split_placement", "placement", "0.85"))
    for i, r in enumerate(rows):
        left = 0.0
        if r.get("split_search") is None:  # no full-list best: only the gap on its stops
            ax.barh(i, 100 * r["gap"], color="white", edgecolor="black", hatch="///", lw=0.6)
            continue
        for key, _, color in parts:
            w = 100 * (r[key] or 0.0)
            ax.barh(i, w, left=left, color=color, edgecolor="black", lw=0.6)
            left += w
    for key, label, color in parts:
        ax.barh([0], [0], color=color, edgecolor="black", lw=0.6, label=label)
    if any(r.get("split_search") is None for r in rows):
        ax.barh([0], [0], color="white", edgecolor="black", hatch="///", lw=0.6,
                label="on its stops only (no full-list best)")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{r['key']} ({r['band']}, {r['mode']})" for r in rows], fontsize=6.5)
    ax.set_xlabel("gap to the best (% of importance), split by where it is lost")
    ax.grid(axis="x", color="0.9", lw=0.6)
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=5)
    if note:
        fig.text(0.5, -0.085, note, ha="center", va="top", fontsize=7)
    paths = _save(fig, base)
    plt.close(fig)
    return paths


# --------------------------------------------------------------------------- #
# Manifest (step 5.11)
# --------------------------------------------------------------------------- #

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:  # noqa: BLE001 - outside a checkout
        return "unknown"


def write_manifest(out: Path, report: Path, grid: Mapping[str, Any]) -> Path:
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "MANIFEST.json")
    run_commits = {}
    for p in sorted(out.glob("*_summary.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        run_commits[p.name] = {"commit": d.get("commit"), "code": d.get("code")}
    data = {"report_commit": _git_commit(), "grid_hash": grid.get("hash"),
            "grid_commit": grid.get("commit"), "grid_code": grid.get("code"), "run_commits": run_commits,
            "seed_rule": grid.get("grid", {}).get("seed_rule"),
            "files": {p.relative_to(out).as_posix(): {"sha256": _sha256(p), "bytes": p.stat().st_size}
                      for p in files}}
    path = report / "MANIFEST.json"
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# The report
# --------------------------------------------------------------------------- #

def build(out: Path) -> Dict[str, Any]:
    grid_data = json.loads((out / "grid.json").read_text(encoding="utf-8"))
    report = out / "report"
    report.mkdir(parents=True, exist_ok=True)
    gap_rows, gap_failed = read_jsonl(out / "gap.jsonl")
    sw_rows, sw_failed = read_jsonl(out / "switched.jsonl")
    tip_rows, tip_failed = read_jsonl(out / "tipping.jsonl")
    time_rows, _ = read_jsonl(out / "timing.jsonl")
    par_rows, _ = read_jsonl(out / "parallel.jsonl")

    cells = gap_cells(gap_rows)
    pooled = gap_by_n(gap_rows)
    modes = by_mode(gap_rows)
    worst10 = worst(gap_rows)
    worst10_flown = worst(gap_rows, flown_only=True)
    empties = empty_plans(gap_rows)
    tricky = tricky_table(gap_rows)
    sw_all, sw_n = switched_table(sw_rows, gap_rows)
    timing = timing_table(time_rows)
    tipping = tipping_tables(tip_rows)
    parallel, startup = parallel_table(par_rows)
    skips = skip_table(skip_rows(gap_rows))

    tables = {"gap_cells": cells, "gap_by_n": pooled, "search_modes": modes, "worst10": worst10,
              "worst10_flown": worst10_flown, "empty_plans": empties,
              "tricky": tricky, "switched": sw_all, "switched_by_n": sw_n, "timing": timing,
              "parallel": parallel, "skip_rule": skips,
              **{f"tipping_by_{k}": v for k, v in tipping.items()}}
    for name, rows in tables.items():
        write_csv(report / f"{name}.csv", rows)

    charts: List[Path] = []
    if pooled:
        charts += chart_gap_by_n(pooled, report / "fig_gap_by_n")
    if timing:
        charts += chart_time_by_n(timing, report / "fig_time_by_n")
    if tip_rows:
        charts += chart_setting_map(tip_rows, report / "fig_setting_map")
    n_empty = sum(r["cases"] for r in empties)
    if worst10_flown:
        charts += chart_worst(worst10_flown, report / "fig_worst_cases",
                              note=(f"Only cases where the planner flies something; the {n_empty} where it "
                                    "flies nothing are in empty_plans.csv." if n_empty else ""))

    counts = {"gap": len(gap_rows), "gap_failed": gap_failed, "switched": len(sw_rows),
              "switched_failed": sw_failed, "tipping": len(tip_rows), "tipping_failed": tip_failed,
              "timing": len(time_rows), "parallel": len([r for r in par_rows if r.get("key") != "startup"]),
              "planner_invalid": sum(not r["planner_valid"] for r in gap_rows),
              "planner_above_own_family": sum((gaps(r)["search"] or 0.0) < -1e-6 for r in gap_rows),
              "planner_empty_known_better": sum(r["cases"] for r in empties),
              "solver_errors": dict(Counter(k for r in gap_rows for s in r["settings"].values()
                                            for k in s if k.endswith("_error"))),
              "skip_wrong": sum(r["wrong"] for r in skips if r["n"] == "all"),
              "skip_bound_below_own_plan": sum(r["bound_below_own_plan"] for r in skips if r["n"] == "all")}
    expected = dict(grid_data.get("counts", {}))
    if "gap" not in expected and {"exact", "bounded", "tricky"} <= set(expected):
        expected["gap"] = expected["exact"] + expected["bounded"] + expected["tricky"]
    md = _markdown(grid_data, counts, expected, pooled, modes, worst10, tricky, sw_all, timing,
                   tipping, parallel, startup, skips, worst10_flown, empties)
    (report / "report.md").write_text(md, encoding="utf-8")
    summary = {"counts": counts, "expected": expected, "charts": [p.name for p in charts],
               "tables": sorted(f"{n}.csv" for n in tables)}
    (report / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    write_manifest(out, report, grid_data)
    return summary


def _markdown(grid_data, counts, expected, pooled, modes, worst10, tricky, sw_all, timing, tipping,
              parallel, startup, skips, worst10_flown=(), empties=()) -> str:
    g = grid_data["grid"]
    lines = [
        "# Planner optimality: Phase 5 report (built from the saved files)",
        "",
        f"Grid hash `{grid_data['hash']}`, frozen {grid_data.get('frozen_at')} at commit "
        f"`{grid_data.get('commit')}`. Gaps are percentages of served importance; "
        "intervals are 95% percentile bootstrap intervals of the mean (2,000 resamples, seed 42).",
        "",
        "## Counts",
        "",
        md_table([{"what": k, "rows": v, "expected": expected.get(k.removesuffix("_failed"), "")
                   if not k.endswith("_failed") else ""} for k, v in counts.items()],
                 [("what", "what"), ("rows", "rows"), ("expected", "grid")]),
        "## Gap by size (step 5.9)",
        "",
        "Pooled over families and fields. *total*: to the best plan on the full site list "
        f"(solved up to {g['full_list_max_devices']} devices); *stops*: to the best plan of any kind "
        "on the planner's own stops; *at most*: to the upper bound on the full list (the smaller "
        "of the LP and the knapsack bound for each setting, then the largest over settings). "
        "*At the best*: share of cases with a gap of 0, against the full list (up to "
        f"{g['full_list_max_devices']} devices) or against the planner's own stops.",
        "",
        md_table(_pct(pooled, [f"{k}_{p}" for k in GAPS for p in ("mean", "lo", "hi", "max")]
                      + ["share_best_total", "share_best_stops"]),
                 [("n", "n"), ("limit", "limit"), ("cases", "cases"),
                  ("search_mean", "search %"), ("setting_mean", "setting %"),
                  ("family_mean", "family %"),
                  ("placement_mean", "placement %"), ("total_mean", "total %"),
                  ("total_lo", "lo"), ("total_hi", "hi"), ("total_max", "max"),
                  ("stops_mean", "stops %"), ("stops_max", "max"),
                  ("at_most_mean", "at most %"), ("at_most_hi", "hi"),
                  ("share_best_total", "% at the best, full list"),
                  ("share_best_stops", "% at the best, its stops")], digits=3),
        "Per-cell means with intervals: `gap_cells.csv`.",
        "",
        "### How loose the bound is",
        "",
        "Where the best plan on the full list is known (up to "
        f"{g['full_list_max_devices']} devices), the knapsack bound alone can be set next to it. "
        "*slack*: 1 - best / bound. The *at most* column above 16 devices overstates the gap by "
        "about this much (the LP is also used there, so it can be a little tighter).",
        "",
        md_table(_pct([r for r in pooled if r.get("knap_slack_mean") is not None and r.get("total_mean") is not None],
                      ["total_mean", "at_most_knap_mean", "knap_slack_mean"]),
                 [("n", "n"), ("limit", "limit"), ("cases", "cases"), ("total_mean", "total %"),
                  ("at_most_knap_mean", "at most, knapsack only %"),
                  ("knap_slack_mean", "slack %")], digits=3),
        "## Which search the planner used",
        "",
        md_table(_pct(modes, ["search_gap_mean", "search_gap_max", "search_any_mean", "search_any_max"]),
                 [("n", "n"), ("mode", "mode"), ("cases", "cases"),
                  ("search_gap_mean", "search gap %"), ("search_gap_max", "max %"),
                  ("search_any_mean", "worst setting %"), ("search_any_max", "max %"),
                  ("below_own_family", "below its family's best")], digits=3),
        "## The ten worst cases",
        "",
        md_table(_pct(worst10, ["gap", "split_search", "split_setting", "split_family", "split_placement"]),
                 [("key", "case"), ("gap", "gap %"), ("reference", "best on"),
                  ("planner", "planner"), ("grouped", "own family"), ("free", "any, its stops"),
                  ("full", "full list"), ("band", "setting"), ("mode", "search"),
                  ("split_search", "search %"), ("split_setting", "setting %"),
                  ("split_family", "family %"), ("split_placement", "placement %")], digits=3),
        "### Where the planner flies nothing",
        "",
        f"{sum(r['cases'] for r in empties)} cases: the planner's plan serves nothing while a plan "
        "solved exactly serves something (*best served*: the most importance such a plan "
        "serves in the group).",
        "",
        md_table(list(empties), [("family", "family"), ("limit", "limit"), ("n", "n"), ("cases", "cases"),
                                 ("candidates", "planner's candidate stops"), ("setting", "setting"),
                                 ("best_served_max", "best served")], digits=3),
        "### The ten worst where the planner flies something",
        "",
        md_table(_pct(list(worst10_flown), ["gap", "split_search", "split_setting", "split_family",
                                            "split_placement"]),
                 [("key", "case"), ("gap", "gap %"), ("reference", "best on"),
                  ("planner", "planner"), ("grouped", "own family"), ("free", "any, its stops"),
                  ("full", "full list"), ("band", "setting"), ("mode", "search"),
                  ("split_search", "search %"), ("split_setting", "setting %"),
                  ("split_family", "family %"), ("split_placement", "placement %")], digits=3),
        "## Tricky layouts",
        "",
        md_table(_pct(tricky, ["total", "stops", "at_most"]),
                 [("case", "case"), ("n", "n"), ("planner", "planner"), ("grouped", "own family"),
                  ("free", "any, its stops"), ("full", "full list"), ("bound_full", "bound"),
                  ("total", "total %"), ("stops", "stops %"), ("at_most", "at most %"),
                  ("band", "setting"), ("mode", "search"), ("valid", "valid")], digits=3),
        "## Parts switched off (step 5.5)",
        "",
        "loss = 1 - the variant's served importance over the planner's on the same case; "
        "positive means the change served less. Wall-time ratio: variant over planner, median "
        "(both measured inside the worker pool, so rough). By size: `switched_by_n.csv`.",
        "",
        md_table(_pct(sw_all, ["loss_mean", "loss_lo", "loss_hi", "loss_max"]),
                 [("variant", "variant"), ("cases", "cases"), ("valid", "valid"),
                  ("loss_mean", "loss %"), ("loss_lo", "lo"), ("loss_hi", "hi"), ("loss_max", "max"),
                  ("worse", "worse"), ("better", "better"), ("wall_ratio_median", "time ratio")], digits=3),
        "## Planning time (step 5.6)",
        "",
        md_table(timing, [("n", "n"), ("cases", "cases"), ("planner_s_median", "planner median s"),
                          ("planner_s_p95", "p95"), ("solver_planner_stops_s_median", "solver, its stops"),
                          ("solver_planner_stops_s_p95", "p95"), ("solver_full_s_median", "solver, full"),
                          ("solver_full_s_p95", "p95"), ("lp_planner_s_median", "LP"),
                          ("modes", "planner's search")], digits=3),
        "## Planner's setting against the formula's (step 5.7)",
        "",
    ]
    for factor in ("all", "budget", "n", "field_m", "payload_mb", "family"):
        lines += [f"By {factor}:", "",
                  md_table(_pct(tipping.get(factor, []), ["agree_share"]),
                           [(factor, factor), ("cases", "cases"), ("agree_share", "agree %"),
                            ("planner_picks", "planner"), ("formula_picks", "formula"),
                            ("disagreements", "planner->formula")], digits=3)]
    lines += [
        "## The skip rule on the grid (step 4.10)",
        "",
        "A setting is skipped when its knapsack bound on the full list is below the best plan "
        "the planner found on any setting. *Wrong*: a skipped setting holds the best plan on the "
        "full list (checked where that is solved, up to 16 devices). *Bound below own plan* "
        "must be 0.",
        "",
        md_table(_pct(skips, ["skipped_share"]),
                 [("n", "n"), ("cases", "cases"), ("settings", "settings"), ("skipped", "skipped"),
                  ("skipped_share", "skipped %"), ("by_setting", "which"), ("checked", "checked"),
                  ("skipped_checked", "skipped, checked"), ("wrong", "wrong"),
                  ("bound_below_own_plan", "bound below own plan")], digits=3),
        "## The three settings in separate processes (step 5.8)",
        "",
        f"Start-up of three worker processes (median): {_fmt(startup, 3)} s. Speedup = "
        "one-after-another over parallel, warm workers; with start-up, the start-up time is added to the parallel run; ceiling = the sum of the three settings' "
        "times over the slowest one's.",
        "",
        md_table(parallel, [("n", "n"), ("layouts", "layouts"), ("sequential_s_median", "sequential s"),
                            ("parallel_s_median", "parallel s"), ("speedup_median", "speedup"),
                            ("speedup_min", "min"), ("speedup_max", "max"), ("ceiling_median", "ceiling"),
                            ("speedup_with_startup_median", "speedup with start-up"),
                            ("same_result", "same result")], digits=3),
        "## Charts",
        "",
        "`fig_gap_by_n`, `fig_time_by_n`, `fig_setting_map`, `fig_worst_cases` (PNG and PDF; "
        "the worst-case chart draws the ten worst where the planner flies something).",
        "",
    ]
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", default="results/planner_optimality/phase5")
    args = p.parse_args(argv)
    summary = build(Path(args.out))
    print(json.dumps(summary["counts"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
