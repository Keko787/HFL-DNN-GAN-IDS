"""Planner optimality analysis, Phase 5: the frozen grid, one case of each run, and the report.

The grid has the counts settled on 6 Dec 2026; a gap row keeps the chain
planner <= own family <= any plan on its stops <= any plan on the full list,
with each LP bound above the best it bounds; every part switched off still
gives a valid plan; and the report builds its tables, charts and manifest from
saved rows alone.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments.planner_optimality import layouts as L
from experiments.planner_optimality import phase5 as P5
from experiments.planner_optimality import phase5_report as R
from experiments.planner_optimality import tricky as TR

TOL = 1e-6


def _spec(family=L.FAMILY_SPREAD, n=6, field=200.0, limit=L.LIMIT_LOOSE, index=0, kind="exact"):
    s = {"kind": kind, "family": family, "n": n, "field": field, "limit": limit, "index": index}
    s["key"] = P5.case_key(s)
    return s


def test_the_grid_counts_and_keys():
    cases = P5.gap_cases(P5.GRID)
    kinds = {k: sum(c["kind"] == k for c in cases) for k in ("exact", "bounded", "tricky")}
    assert kinds == {"exact": 9 * 2 * 3 * 2 * 30, "bounded": 3 * 2 * 3 * 2 * 30, "tricky": len(TR.names())}
    assert kinds["exact"] == 3240 and kinds["bounded"] == 1080
    assert len({c["key"] for c in cases}) == len(cases)
    sw = P5.switched_cases(P5.GRID)
    assert len(sw) == 360 * 1 + 8 * 360 * 6 and len({c["key"] for c in sw}) == len(sw)
    assert {c["variant"] for c in sw if c["n"] == 6} == {"exact_off"}
    tip = P5.tipping_cases(P5.GRID)
    assert len(tip) == 5 * 3 * 5 * 2 * 2 * 10 and len({c["key"] for c in tip}) == len(tip)
    tim = P5.timing_cases(P5.GRID)
    assert len(tim) == 12 * 20 and tim == P5.timing_cases(P5.GRID)
    assert P5.grid_hash(P5.GRID) == P5.grid_hash(json.loads(json.dumps(P5.GRID)))


def test_the_grid_is_frozen_once(tmp_path):
    assert P5.main(["grid", "--out", str(tmp_path)]) == 0
    first = (tmp_path / P5.GRID_FILE).read_text(encoding="utf-8")
    assert P5.main(["grid", "--out", str(tmp_path)]) == 0
    assert (tmp_path / P5.GRID_FILE).read_text(encoding="utf-8") == first
    assert P5.load_grid(tmp_path) == json.loads(first)["grid"]
    data = json.loads(first)
    data["grid"]["per_cell"] = 31
    (tmp_path / P5.GRID_FILE).write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SystemExit):
        P5.load_grid(tmp_path)


@pytest.mark.parametrize("limit", [L.LIMIT_LOOSE, L.LIMIT_TIGHT])
def test_a_gap_row_keeps_the_chain(limit):
    row = P5.gap_case(_spec(n=7, limit=limit), P5.GRID)
    assert row["planner_valid"]
    p = row["planner"]["value"]
    assert p <= row["grouped_best"] + TOL <= row["free_best"] + 2 * TOL <= row["full_best"] + 3 * TOL
    for c, cell in row["settings"].items():
        assert cell["lp_planner"] >= cell["free"] - TOL, c
        assert cell["full"] >= cell["free"] - TOL, c
        assert "lp_full" not in cell  # the full list is solved exactly at this size
        assert cell["knap_full"] >= cell["full"] - TOL, c  # the skip rule's bound holds
    assert row["bound_planner"] >= row["free_best"] - TOL
    assert row["best_plan_full"] is not None and row["bound_full"] is None
    g = R.gaps(row)
    assert g["total"] >= -TOL and g["at_most"] is None
    split = g["split_search"] + g["split_setting"] + g["split_family"] + g["split_placement"]
    assert abs(split - g["total"]) < 1e-9
    assert g["search"] >= -TOL and g["setting"] >= -TOL and g["search_any"] >= g["search"] - TOL
    # The skip rule reads each setting's plan from per_class; the chosen one is the planner's value.
    srows = R.skip_rows([row])
    assert len(srows) == len(row["settings"])
    own = {r["setting"]: r["own_plan"] for r in srows}
    assert own[row["planner"]["band"]] == pytest.approx(p)
    assert not any(r["wrong"] or r["bound_below_own_plan"] for r in srows)


def test_a_bounded_row_has_the_bounds_only():
    row = P5.gap_case(_spec(n=24, field=300.0, kind="bounded"), P5.GRID)
    assert row["grouped_best"] is None and row["free_best"] is None and row["full_best"] is None
    assert row["bound_full"] >= row["planner"]["value"] - TOL
    assert row["bound_planner"] >= row["planner"]["value"] - TOL
    for cell in row["settings"].values():
        assert {"lp_planner", "lp_full", "knap_full"} <= set(cell)
    assert R.gaps(row)["at_most"] >= -TOL


def test_a_tricky_row_uses_its_own_budget():
    row = P5.gap_case({"kind": "tricky", "family": L.FAMILY_TRICKY, "name": "pentagon-dock",
                       "n": 5, "key": "tricky-pentagon-dock"}, P5.GRID)
    assert row["planner"]["budget_s"] == pytest.approx(TR.case("pentagon-dock").budget_s)
    assert row["planner_valid"]


@pytest.mark.parametrize("variant", sorted(P5.SWITCHED))
def test_every_part_switched_off_gives_a_valid_plan(variant):
    n = 6 if variant == "exact_off" else 8
    spec = dict(_spec(n=n, limit=L.LIMIT_TIGHT), variant=variant)
    spec["key"] = f"{spec['key']}|{variant}"
    row = P5.switched_case(spec, P5.GRID)
    assert row["valid"] and row["case"] == P5.case_key(spec)
    if variant.startswith("fixed:"):
        assert row["band"] == variant.split(":")[1]
    if variant == "exact_off":
        assert row["mode"] != "exact"


def test_the_formula_names_a_setting():
    spec = {"family": L.FAMILY_SPREAD, "n": 12, "field": 300.0, "index": 0, "limit": L.LIMIT_LOOSE,
            "payload_mb": 2.0, "budget": "none"}
    spec["key"] = "t"
    row = P5.tipping_case(spec, P5.GRID)
    assert row["formula"] in row["predicted_s"] and row["planner_band"] in row["predicted_s"]
    assert row["session_bytes"] > 0 and row["agree"] == (row["formula"] == row["planner_band"])


# --------------------------------------------------------------------------- #
# The report, from synthetic rows
# --------------------------------------------------------------------------- #

def _gap_row(key, n, limit, planner, grouped, free, full, kind="exact", bound=None, mode="exact"):
    return {"key": key, "kind": kind, "family": "spread", "n": n, "field_m": 200.0, "limit": limit,
            "index": 0, "planner": {"value": planner, "band": "medium", "mode": mode, "wall_s": 0.01},
            "planner_valid": True, "grouped_best": grouped, "free_best": free, "full_best": full,
            "bound_planner": free if free is not None else bound, "bound_full": bound,
            "settings": {"wide": {"grouped": grouped} if grouped is not None else {},
                         "medium": {"grouped_error": "TooLarge: x"} if grouped is None else {"grouped": grouped}}}


def _write(path: Path, rows) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_the_report_builds_from_saved_rows(tmp_path):
    (tmp_path / "grid.json").write_text(json.dumps(
        {"grid": {"full_list_max_devices": 16, "seed_rule": "x"}, "hash": "h", "commit": "c",
         "counts": {"gap": 6}}), encoding="utf-8")
    gap = [_gap_row("a", 6, "loose", 4.0, 4.0, 4.0, 5.0), _gap_row("b", 6, "tight", 2.0, 3.0, 3.5, 4.0),
           _gap_row("c", 18, "loose", 9.0, 9.5, 10.0, None, bound=12.0, mode="local"),
           _gap_row("d", 24, "loose", 20.0, None, None, None, kind="bounded", bound=22.0, mode="local"),
           _gap_row("tricky-x", 5, None, 2.0, 2.0, 2.0, 5.0, kind="tricky")]
    _write(tmp_path / "gap.jsonl", gap + [{"key": "e", "failed": "boom"}])
    _write(tmp_path / "switched.jsonl", [
        {"key": "a|whole", "case": "a", "variant": "whole", "n": 6, "value": 3.0, "valid": True, "wall_s": 0.02},
        {"key": "b|whole", "case": "b", "variant": "whole", "n": 6, "value": 2.0, "valid": True, "wall_s": 0.01}])
    _write(tmp_path / "tipping.jsonl", [
        {"key": f"t{i}", "n": n, "field_m": 200.0, "family": "spread", "index": 0, "payload_mb": mb,
         "budget": b, "planner_band": pb, "formula": fb, "agree": pb == fb}
        for i, (n, mb, b, pb, fb) in enumerate([(6, 1.0, "none", "wide", "wide"), (6, 2.0, "none", "medium", "wide"),
                                                (12, 1.0, "loose", "narrow", "narrow")])])
    _write(tmp_path / "timing.jsonl", [
        {"key": "a", "n": 6, "kind": "exact", "planner_s": 0.01, "solver_planner_stops_s": 0.02,
         "solver_full_s": 0.5, "lp_planner_s": 0.01, "mode": "exact"},
        {"key": "d", "n": 24, "kind": "bounded", "planner_s": 0.2, "lp_planner_s": 0.05, "mode": "local"}])
    _write(tmp_path / "parallel.jsonl", [
        {"key": "startup", "startup_s": [0.5, 0.6, 0.7]},
        {"key": "p", "n": 6, "classes": ["wide", "medium", "narrow"], "sequential_s": [0.3, 0.3],
         "per_class_s": [[0.1, 0.1, 0.1]], "parallel_s": [0.15, 0.15], "worker_s": [[0.1] * 3],
         "same_result": True}])
    assert R.main(["--out", str(tmp_path)]) == 0
    rep = tmp_path / "report"
    summary = json.loads((rep / "summary.json").read_text(encoding="utf-8"))
    assert summary["counts"]["gap"] == 5 and summary["counts"]["gap_failed"] == 1
    for name in ("fig_gap_by_n", "fig_time_by_n", "fig_setting_map", "fig_worst_cases"):
        assert (rep / f"{name}.png").stat().st_size > 0 and (rep / f"{name}.pdf").exists()
    worst = list(R.worst(gap))
    assert worst[0]["key"] == "tricky-x" and worst[0]["gap"] == pytest.approx(0.6)
    assert [w["key"] for w in worst] == ["tricky-x", "b", "a", "c"]  # bounded rows are left out
    assert worst[-1]["reference"] == "planner's stops" and worst[-1]["gap"] == pytest.approx(0.1)
    sw, _ = R.switched_table([json.loads(l) for l in (tmp_path / "switched.jsonl").read_text().splitlines()], gap)
    assert sw[0]["loss_mean"] == pytest.approx(0.125) and sw[0]["worse"] == 1
    par, start = R.parallel_table([json.loads(l) for l in (tmp_path / "parallel.jsonl").read_text().splitlines()])
    assert start == pytest.approx(0.6) and par[0]["speedup_median"] == pytest.approx(2.0)
    assert par[0]["ceiling_median"] == pytest.approx(3.0)
    manifest = json.loads((rep / "MANIFEST.json").read_text(encoding="utf-8"))
    assert "gap.jsonl" in manifest["files"] and "report/report.md" in manifest["files"]
    md = (rep / "report.md").read_text(encoding="utf-8")
    assert "ten worst" in md and "tricky-x" in md
    # Rebuilding from the same files gives the same tables.
    before = {p.name: p.read_bytes() for p in rep.glob("*.csv")}
    R.main(["--out", str(tmp_path)])
    assert before == {p.name: p.read_bytes() for p in rep.glob("*.csv")}
