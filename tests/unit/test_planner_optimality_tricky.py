"""Planner optimality analysis, Phase 4, steps 4.3 to 4.6: the hand-built bad cases.

The physics the traps are built on matches the runtime; the pentagons make
5 stops each on the wide setting; and the exchange trap holds on the real
planner: its wide local search serves the two near devices where the whole
cluster fits, which the planner's own exact search and the exact solver find.
"""

from __future__ import annotations

import math

import pytest

from experiments.planner_optimality import layouts as L
from experiments.planner_optimality import placement as P
from experiments.planner_optimality import tricky as TR
from experiments.planner_optimality.exact import solve_grouped
from experiments.planner_optimality.harness import HarnessConfig, _runtime, _setting, instances, run_planner


@pytest.fixture(scope="module")
def wide():
    rt = _runtime(L.spread(6, 300, 0), HarnessConfig())
    cls = next(c for c in rt.plan_classes() if c.name == "wide")
    return rt, cls


def test_the_trap_physics_matches_the_runtime(wide):
    rt, cls = wide
    from hermes.types import MissionPass

    size = float(rt.session_bytes(MissionPass.COLLECT))
    s = _setting(rt, cls, size, [i * 0.5 for i in range(121)])
    assert math.isclose(float(cls.radius_m), TR.WIDE_REACH_M)
    assert math.isclose(s.send_s(size, 5.0), TR.WIDE_SEND_S, abs_tol=1e-3)
    assert math.isclose(float(cls.model.cruise_speed_m_s), TR.SPEED_M_S)
    assert abs(float(cls.model.ferry.upload_s()) - TR.UPLOAD_S) < 0.01


def test_every_case_is_registered_as_a_tricky_layout():
    for name in TR.names():
        lay = L.tricky(name)
        assert lay.positions == TR.case(name).layout.positions


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_the_pentagon_cases_make_five_stops_each(k):
    pts = TR.case(f"pentagon-k{k}").layout.positions
    assert len(P.s3a_groups(pts, TR.WIDE_REACH_M)) == 5 * k
    assert P.min_stops(pts, TR.WIDE_REACH_M).count == k


def test_the_exchange_trap_budget_fits_the_cluster_with_half_a_second():
    for m in (4, 9):
        pts, budget = TR.exchange_trap(m)
        assert len(pts) == m + 7
        assert math.isclose(budget, 2 * 150 / 5.0 + m * TR.WIDE_SEND_S + TR.UPLOAD_S + 0.5)
    with pytest.raises(ValueError):
        TR.exchange_trap(0)


def test_the_dock_pentagon_serves_nothing_on_the_wide_stops():
    """Step 4.4: at 20 s the wide setting's own stops serve none, the full
    site list all 5 (T3, Proposition "No bound on importance")."""
    c = TR.case("pentagon-dock")
    w = run_planner(c.layout, HarnessConfig(budget_s=c.budget_s, band_class_policy="fixed:wide"))
    ci = instances(w)
    assert solve_grouped(ci.planner["wide"], {"wide": ci.groups["wide"]}).value == 0.0
    from experiments.planner_optimality.exact import solve

    assert solve(ci.full["wide"]).value == 5.0


@pytest.mark.parametrize("m,served", [(21, 2.0), (23, 3.0)])
def test_the_exchange_trap_range(m, served):
    """The trap holds to m = 21 by the hand argument (and 22 by the run); from
    23 a near stop and m - 20 cluster devices fit. The cluster alone is valid."""
    from experiments.planner_optimality.problem import Plan, check_plan

    pts, budget = TR.exchange_trap(m)
    lay = L.Layout(L.FAMILY_TRICKY, len(pts), 300.0, 0, 0, pts, params={"name": f"x{m}"})
    w = run_planner(lay, HarnessConfig(budget_s=budget, band_class_policy="fixed:wide"))
    assert w.run.mode == "local" and w.run.value == served
    ci = instances(w, full=False)
    cluster = next(g for g in ci.groups["wide"] if len(g.devices) == m)
    v = check_plan(ci.planner["wide"], Plan("wide", (cluster,)))
    assert v.ok and v.value == m


@pytest.mark.parametrize("m", [4, 8])
def test_the_exchange_trap_holds_on_the_planner(m):
    c = TR.case(f"exchange-m{m}")
    local = run_planner(c.layout, HarnessConfig(budget_s=c.budget_s, band_class_policy="fixed:wide"))
    assert local.run.mode == "local"
    assert local.run.value == 2.0
    best = solve_grouped(*(lambda ci: (ci.planner["wide"], {"wide": ci.groups["wide"]}))(
        instances(local, full=False))).value
    assert best == float(m)
    exact = run_planner(c.layout, HarnessConfig(budget_s=c.budget_s, band_class_policy="fixed:wide",
                                                search={"exact_max_devices": 30}))
    assert exact.run.value == float(m)
