"""Planner optimality analysis, Phase 4, steps 4.1 to 4.3: the planner's stop placement and its limit.

The placement is the planner's own ``cluster_by_rf_range``; its anchors are
pairwise more than one reach apart; the fewest stops are exact (the set cover
over the device positions and circle crossings, checked by brute force); the
planner makes at most 5 times the fewest (T3 Theorem 2); and pentagons make
exactly 5 times, in any anchor order.
"""

from __future__ import annotations

import itertools
import math
import random

import pytest

from experiments.planner_optimality import layouts as L
from experiments.planner_optimality import placement as P
from experiments.planner_optimality.harness import HarnessConfig, instances, run_planner

REACHES = (60.0, 119.47, 232.16)


def test_the_placement_is_the_planners_own():
    """On a planner run the offered stops (S3a through the scheduler, no age
    cap so no hover stops) are what s3a_groups gives, setting by setting."""
    lay = L.spread(10, 200, 3)
    world = run_planner(lay, HarnessConfig())
    ci = instances(world, full=False)
    ids = lay.device_ids()
    for band, offered in ci.groups.items():
        r = next(c.radius_m for c in world.runtime.plan_classes() if c.name == band)
        mine = {(tuple(round(v, 9) for v in g.site), frozenset(ids[m] for m in g.members))
                for g in P.s3a_groups(lay.positions, r)}
        theirs = {(tuple(round(v, 9) for v in s.site), frozenset(s.devices)) for s in offered}
        assert mine == theirs, band


@pytest.mark.parametrize("family", [L.FAMILY_SPREAD, L.FAMILY_CLUSTERED])
def test_anchors_are_more_than_a_reach_apart_and_every_device_is_reached(family):
    for k in range(6):
        lay = L.make(family, 20, 300.0, k)
        for r in REACHES:
            groups = P.s3a_groups(lay.positions, r)
            assert sorted(m for g in groups for m in g.members) == list(range(20))
            for g in groups:
                assert all(math.dist(g.site, lay.positions[m]) <= r + 1e-9 for m in g.members)
            pts = [lay.positions[a] for a in P.anchors(groups)]
            assert all(math.dist(a, b) > r for a, b in itertools.combinations(pts, 2))


def test_a_disc_holds_five_points_more_than_its_radius_apart_but_not_six():
    assert P.max_spread_points(1.0, 5) > 1.0
    assert math.isclose(P.max_spread_points(1.0, 6), 1.0)


def _brute_min(points, r):
    cands = P.candidate_centres(points, r)
    for size in range(1, len(points) + 1):
        for pick in itertools.combinations(cands, size):
            if all(any(math.dist(c, p) <= r + 1e-9 * r for c in pick) for p in points):
                return size
    raise AssertionError("no cover")


def test_the_fewest_stops_are_exact():
    """min_stops equals the brute force over the candidate centres, its
    centres cover every point, and it never needs more than the planner."""
    rng = random.Random(4200)
    for _ in range(40):
        n = rng.randint(1, 6)
        pts = [(rng.uniform(0, 150), rng.uniform(0, 150)) for _ in range(n)]
        r = rng.choice([20.0, 40.0, 60.0])
        got = P.min_stops(pts, r)
        assert got.count == _brute_min(pts, r)
        assert len(got.centres) == got.count
        assert all(any(math.dist(c, p) <= r + 1e-7 for c in got.centres) for p in pts)
        assert got.count <= len(P.s3a_groups(pts, r))


def test_no_centre_off_the_candidate_list_does_better():
    """Where the candidates need two stops or more, no point of a fine grid
    reaches every device (the shifting argument behind the candidate list)."""
    rng = random.Random(4201)
    grid = [(x * 2.5, y * 2.5) for x in range(-24, 85) for y in range(-24, 85)]
    checked = 0
    for _ in range(60):
        pts = [(rng.uniform(0, 150), rng.uniform(0, 150)) for _ in range(rng.randint(2, 5))]
        r = rng.choice([40.0, 60.0, 80.0])
        if P.min_stops(pts, r).count < 2:
            continue
        checked += 1
        assert not any(all(math.dist(c, p) <= r for p in pts) for c in grid)
    assert checked >= 10


@pytest.mark.parametrize("family", [L.FAMILY_SPREAD, L.FAMILY_CLUSTERED])
def test_the_planner_makes_at_most_five_times_the_fewest_stops(family):
    for n in (8, 24):
        for k in range(5):
            lay = L.make(family, n, 300.0, k)
            for r in REACHES:
                assert len(P.s3a_groups(lay.positions, r)) <= 5 * P.min_stops(lay.positions, r).count


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_pentagons_make_exactly_five_times_in_any_anchor_order(k):
    pts = P.pentagons(k, 60.0)
    assert P.min_stops(pts, 60.0).count == k
    rng = random.Random(k)
    for _ in range(5):
        order = list(range(len(pts)))
        rng.shuffle(order)
        groups = P.s3a_groups(pts, 60.0, order)
        assert len(groups) == 5 * k and all(len(g.members) == 1 for g in groups)


def test_a_pentagons_full_site_list_holds_a_one_stop_cover():
    """The full list of step 1.5 (device positions and circle crossings)
    reaches all five devices from one site, where the planner offers five."""
    pts = P.pentagon((0.0, 0.0), 60.0)
    assert any(all(math.dist(c, p) <= 60.0 + 1e-7 for p in pts)
               for c in P.candidate_centres(pts, 60.0))


def test_the_pentagon_keeps_its_sides_above_the_reach():
    with pytest.raises(ValueError):
        P.pentagon((0.0, 0.0), 60.0, delta=0.2)
    pts = P.pentagon((0.0, 0.0), 60.0)
    assert min(math.dist(a, b) for a, b in itertools.combinations(pts, 2)) > 60.0
