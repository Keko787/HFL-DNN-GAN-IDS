"""Planner optimality analysis, Phase 3: the upper bound (step 3.10) and the harness (steps 3.5, 3.6, 3.8).

The bound is never below the exact best, on random cases and on the
planner's own instances. The harness runs the unchanged planner, whose plan
passes check_plan on the simplified instance built from its inputs; with the
extra rules off its served importance equals the best over its own set of
plans (step 3.8; the 500-layout run is ``experiments.planner_optimality.runs match``);
and the true best on its stops, and on the full site list, is never below it.
"""

from __future__ import annotations

import math
import random

import pytest

from experiments.planner_optimality import layouts as L
from experiments.planner_optimality.bounds import lp_bound
from experiments.planner_optimality.exact import solve, solve_grouped
from experiments.planner_optimality.harness import HarnessConfig, circle_crossings, instances, run_planner
from experiments.planner_optimality.problem import check_plan
from tests.unit._planner_optimality_brute import random_instance


def test_bound_is_never_below_the_exact_best_on_random_cases():
    rng = random.Random(3100)
    for k in range(300):
        inst = random_instance(rng, rng.randint(1, 7), quantum=rng.choice([None, None, 2.5]))
        b, s = lp_bound(inst), solve(inst)
        assert b.value >= s.value - 1e-7, (k, b.value, s.value)
        assert b.value <= math.fsum(d.weight for d in inst.devices) + 1e-6


def test_circle_crossings():
    pts = [(0.0, 0.0), (6.0, 0.0), (100.0, 0.0)]
    got = circle_crossings(pts, 5.0)
    assert len(got) == 2
    for p in got:
        assert math.isclose(math.dist(p, pts[0]), 5.0) and math.isclose(math.dist(p, pts[1]), 5.0)
    assert circle_crossings([(0.0, 0.0), (10.0, 0.0)], 5.0) == [(5.0, 0.0)]


CASES = [
    L.spread(5, 200, 0),
    L.spread(6, 300, 1, limit=L.LIMIT_TIGHT),
    L.clustered(6, 200, 0, limit=L.LIMIT_TIGHT),
]


@pytest.mark.parametrize("layout", CASES, ids=lambda lay: f"{lay.name}-{lay.limit}")
def test_the_harness_matches_the_planners_exact_search(layout):
    world = run_planner(layout, HarnessConfig())
    run = world.run
    assert run.mode == "exact"
    ci = instances(world)
    v = check_plan(ci.planner[run.band], run.plan())
    assert v.ok and math.isclose(v.value, run.value)
    grouped = max(solve_grouped(ci.planner[c], {c: ci.groups[c]}).value for c in ci.planner)
    free = max(solve(ci.planner[c]).value for c in ci.planner)
    full = max(solve(ci.full[c]).value for c in ci.full)
    bound = max(lp_bound(ci.full[c]).value for c in ci.full)
    assert math.isclose(run.value, grouped)
    assert grouped <= free + 1e-9 <= full + 2e-9 <= bound + 3e-9


def test_the_harness_records_the_planners_search():
    world = run_planner(L.spread(12, 300, 0), HarnessConfig())
    run = world.run
    assert run.mode == "local" and run.n_candidates > 0 and run.wall_s > 0
    assert {pc["band"] for pc in run.per_class} == {"wide", "medium", "narrow"}
    assert set(run.served) <= set(L.spread(12, 300, 0).device_ids())
