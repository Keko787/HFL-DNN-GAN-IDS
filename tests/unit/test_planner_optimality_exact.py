"""Planner optimality analysis, Phase 3: the exact solver and the one-stop methods (steps 3.2 to 3.4).

Step 3.4's check: the solver equals plain enumeration on 500 random cases of
at most 7 devices, and every plan it returns passes check_plan with the value
it reports. The one-device-per-stop family the solver searches loses nothing
against every plan (stops of any size) on 150 cases of at most 4 devices.
Step 3.3: T1's one-stop and one-site methods equal the solver where they
apply.
"""

from __future__ import annotations

import math
import random

import pytest

from experiments.planner_optimality.exact import (
    TooLarge,
    best_one_site,
    best_one_stop,
    solve,
    solve_grouped,
)
from experiments.planner_optimality.problem import Device, Instance, Plan, Setting, Stop, check_plan
from tests.unit._planner_optimality_brute import (
    brute_general,
    brute_grouped,
    brute_singleton,
    random_instance,
)

SEED = 8050


def _valid_with_value(inst, sol):
    v = check_plan(inst, sol.plan)
    assert v.ok, (v.rule, v.stop, v.detail)
    assert math.isclose(v.value, sol.value, abs_tol=1e-9)


def _cases(count, n_max, seed, **kw):
    rng = random.Random(seed)
    for k in range(count):
        n = rng.randint(1, n_max)
        quantum = rng.choice([None, None, None, 1.0, 2.5])
        yield k, random_instance(rng, n, quantum=quantum, **kw)


# --------------------------------------------------------------------------- #
# Step 3.4: the solver against enumeration
# --------------------------------------------------------------------------- #

def test_solver_equals_enumeration_on_500_cases():
    worse = []
    for k, inst in _cases(500, 7, SEED):
        sol = solve(inst)
        ref, _ = brute_singleton(inst)
        if not math.isclose(sol.value, ref, abs_tol=1e-9):
            worse.append((k, sol.value, ref))
        _valid_with_value(inst, sol)
    assert not worse


def test_one_device_stops_lose_nothing_on_150_cases():
    for k, inst in _cases(150, 4, SEED + 1):
        assert math.isclose(brute_general(inst), solve(inst).value, abs_tol=1e-9), k


def test_the_solver_splits_a_late_stop_into_two_valid_ones():
    # tests/unit/test_planner_optimality_problem.py's instance: a at (100, 0) by 13 s, b at
    # (100, 30) with no deadline, c at (-100, 0) by 40 s. There, serving a and b
    # as one stop at (100, 0) finishes at 14 s, late for a. As two stops at the
    # same site, a first (done at 12 s) and then b (14 s), it is valid; then c
    # (arrive 34 s, done 36 s) and home at 51 s: worth 6, the best.
    inst = Instance(
        devices=(Device("a", (100, 0), 3, 13, 20_000), Device("b", (100, 30), 2, size_bytes=20_000),
                 Device("c", (-100, 0), 1, 40, 20_000)),
        settings=(Setting.constant("wide", 50, 10_000), Setting.constant("narrow", 150, 2_000)),
        dock=(0, 0), speed_m_s=10, time_limit_s=60, upload_s=5,
        sites=((100, 0), (-100, 0), (0, 0)),
    )
    sol = solve(inst)
    _valid_with_value(inst, sol)
    assert sol.value == 6.0
    wide = Plan("wide", (Stop((100, 0), ("a",)), Stop((100, 0), ("b",)), Stop((-100, 0), ("c",))))
    v = check_plan(inst, wide)
    assert v.ok and v.value == 6.0 and v.end_s == 51.0
    merged = Plan("wide", (Stop((100, 0), ("a", "b")), Stop((-100, 0), ("c",))))
    assert not check_plan(inst, merged).ok


def test_empty_and_unreachable_cases():
    dev = Device("a", (500, 0), 1)
    inst = Instance(devices=(dev,), settings=(Setting.constant("w", 10, 1),), sites=((0, 0),))
    sol = solve(inst)
    assert sol.value == 0.0 and sol.plan.stops == ()
    with pytest.raises(ValueError):
        solve(Instance(devices=(dev,), settings=(Setting.constant("w", 10, 1),)))


def test_the_table_limit_is_enforced():
    rng = random.Random(1)
    inst = random_instance(rng, 7)
    with pytest.raises(TooLarge):
        solve(inst, max_cells=100)


# --------------------------------------------------------------------------- #
# Step 3.3: T1's one-stop and one-site methods
# --------------------------------------------------------------------------- #

def test_one_site_method_equals_the_solver():
    for k, inst in _cases(200, 7, SEED + 2, one_site=True):
        a, b = best_one_site(inst), solve(inst)
        assert math.isclose(a.value, b.value, abs_tol=1e-9), k
        _valid_with_value(inst, a)


def test_one_stop_method_equals_the_solver_on_one_site_without_deadlines():
    for k, inst in _cases(200, 7, SEED + 3, one_site=True, deadlines=False):
        a, b = best_one_stop(inst), solve(inst)
        assert math.isclose(a.value, b.value, abs_tol=1e-9), k
        assert len(a.plan.stops) <= 1
        _valid_with_value(inst, a)


def test_one_stop_method_is_the_best_single_stop():
    # Against enumeration of every single stop, on general instances.
    from itertools import combinations
    for k, inst in _cases(200, 6, SEED + 4):
        a = best_one_stop(inst)
        _valid_with_value(inst, a)
        assert a.value <= solve(inst).value + 1e-9
        ref = 0.0
        for setting in inst.settings:
            for p in set(inst.sites):
                inreach = [d.id for d in inst.devices
                           if math.dist(p, d.position) <= setting.reach_m + 1e-9]
                for size in range(1, len(inreach) + 1):
                    for sub in combinations(inreach, size):
                        v = check_plan(inst, Plan(setting.name, (Stop(p, sub),)))
                        if v.ok:
                            ref = max(ref, v.value)
        assert math.isclose(a.value, ref, abs_tol=1e-9), k


# --------------------------------------------------------------------------- #
# Step 3.8's solver: the planner's own set of plans
# --------------------------------------------------------------------------- #

def _random_groups(rng, inst):
    """Groups as S3a forms them in spirit: each device once, stop at a member's position."""
    out = {}
    for setting in inst.settings:
        left = [d for d in inst.devices]
        rng.shuffle(left)
        stops = []
        while left:
            anchor = left.pop()
            members = [anchor.id] + [d.id for d in left
                                     if math.dist(anchor.position, d.position) <= setting.reach_m]
            left = [d for d in left if d.id not in members]
            stops.append(Stop(anchor.position, tuple(members)))
        out[setting.name] = stops
    return out


def test_grouped_solver_equals_its_enumeration_and_never_beats_the_solver():
    rng = random.Random(SEED + 5)
    for k in range(200):
        inst = random_instance(rng, rng.randint(1, 6))
        groups = _random_groups(rng, inst)
        # The grouped plans stop at the anchors' positions: give the solver them too.
        sites = tuple(dict.fromkeys(tuple(inst.sites) + tuple(g.site for gs in groups.values() for g in gs)))
        inst = Instance(devices=inst.devices, settings=inst.settings, dock=inst.dock,
                        speed_m_s=inst.speed_m_s, time_limit_s=inst.time_limit_s,
                        upload_s=inst.upload_s, sites=sites, travel_quantum_s=inst.travel_quantum_s)
        g = solve_grouped(inst, groups)
        _valid_with_value(inst, g)
        assert math.isclose(g.value, brute_grouped(inst, groups), abs_tol=1e-9), k
        assert g.value <= solve(inst).value + 1e-9
