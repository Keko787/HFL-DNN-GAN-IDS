"""Planner optimality analysis, Phase 4, steps 4.8 to 4.10: the tipping formula and the skip rule.

The tour term, the mean send rate over a stop's disc, the tie in data size
(the time is linear in it), the closed form for the device count where the
wide setting starts to win, the fit of the tour constant, and the skip rule's
soundness against the exact solver.
"""

from __future__ import annotations

import math
import random

import pytest

from experiments.planner_optimality import tipping as TP
from experiments.planner_optimality.exact import solve
from experiments.planner_optimality.problem import Setting
from tests.unit._planner_optimality_brute import random_instance

WIDE = Setting.constant("wide", 60.0, 2.5e6)
NARROW = Setting.constant("narrow", 230.0, 0.5e6)
STEPPED = Setting("stepped", 100.0, ((10.0, 4.0e6), (50.0, 2.0e6), (100.0, 1.0e6)))


def test_the_tour_term():
    assert TP.tour_s(0, 1e4, 5.0) == 0.0 and TP.tour_s(1, 1e4, 5.0) == 0.0
    assert math.isclose(TP.tour_s(4, 1e4, 5.0, beta=1.0), 2 * 100 / 5)
    assert math.isclose(TP.tour_s(16, 1e4, 5.0) / TP.tour_s(4, 1e4, 5.0), 2.0)
    with pytest.raises(ValueError):
        TP.tour_s(3, 1e4, 0.0)


def test_the_mean_inverse_rate_over_a_disc():
    assert math.isclose(TP.mean_inverse_rate(WIDE, 30.0), 1 / 2.5e6)
    assert math.isclose(TP.mean_inverse_rate(STEPPED, 0.0), 1 / 4.0e6)
    # Area shares on a disc of 50 m: 4% within 10 m, 96% from 10 to 50 m.
    assert math.isclose(TP.mean_inverse_rate(STEPPED, 50.0), 0.04 / 4.0e6 + 0.96 / 2.0e6)
    # The radius is capped at the reach.
    assert math.isclose(TP.mean_inverse_rate(STEPPED, 500.0), TP.mean_inverse_rate(STEPPED, 100.0))
    gs = [TP.mean_inverse_rate(STEPPED, r) for r in (5, 20, 40, 60, 80, 100)]
    assert gs == sorted(gs)


def _pred(setting, size, *, n=20, area=4e4, stops):
    return TP.predict(setting, n, area, size, stops=stops, speed_m_s=5.0, upload_s=0.18)


def test_the_two_settings_tie_at_the_tipping_size_and_swap_either_side():
    a, b = _pred(WIDE, 2e6, stops=12), _pred(NARROW, 2e6, stops=1)
    s_star = TP.tipping_size(a, b, 2e6)
    assert s_star is not None and s_star > 0
    at = (_pred(WIDE, s_star, stops=12), _pred(NARROW, s_star, stops=1))
    assert math.isclose(at[0].total_s, at[1].total_s, rel_tol=1e-9)
    above = [_pred(WIDE, 1.2 * s_star, stops=12), _pred(NARROW, 1.2 * s_star, stops=1)]
    below = [_pred(WIDE, 0.8 * s_star, stops=12), _pred(NARROW, 0.8 * s_star, stops=1)]
    assert TP.best_setting(above) == "wide" and TP.best_setting(below) == "narrow"
    # The tie is the same whichever size the two predictions were made at.
    assert math.isclose(TP.tipping_size(_pred(WIDE, 7e5, stops=12), _pred(NARROW, 7e5, stops=1), 7e5),
                        s_star, rel_tol=1e-9)
    assert TP.tipping_size(_pred(WIDE, 2e6, stops=3), _pred(WIDE, 2e6, stops=5), 2e6) is None


def test_the_device_count_closed_form():
    """Constant rates keep g fixed, so with one wide stop a device and one
    narrow stop near the dock, the bisection meets n* = beta^2 A / (v S dg)^2."""
    area, size, v, beta = 9e4, 2e6, 5.0, 0.9
    dg = 1 / NARROW.rate_steps[0][1] - 1 / WIDE.rate_steps[0][1]

    def diff(n):
        w = TP.predict(WIDE, n, area, size, stops=max(2, round(n)), speed_m_s=v, upload_s=0.18, beta=beta)
        w = TP.Prediction("wide", 0, w.rho_m, beta * math.sqrt(n * area) / v, w.send_s, w.upload_s)
        s = TP.predict(NARROW, n, area, size, stops=1, speed_m_s=v, upload_s=0.18, beta=beta)
        return s.total_s - w.total_s  # > 0 once the wide setting is faster

    n_star = beta ** 2 * area / (v * size * dg) ** 2
    got = TP.tipping_count(lambda n: -diff(n), lo=0.5, hi=1e5)
    assert got is not None and math.isclose(got, n_star, rel_tol=1e-6)
    assert diff(1.5 * n_star) > 0 > diff(0.5 * n_star)


def test_the_field_tipping_point():
    n, size, v, beta = 30, 2e6, 5.0, 0.9
    dg = 1 / NARROW.rate_steps[0][1] - 1 / WIDE.rate_steps[0][1]

    def diff(field):  # wide minus narrow on a field of half-width F
        return beta * math.sqrt(n) * 2 * field / v - n * size * dg

    f_star = n * size * dg * v / (2 * beta * math.sqrt(n))
    assert math.isclose(TP.tipping_field(diff, 1.0, 1e5), f_star, rel_tol=1e-9)
    assert TP.tipping_field(lambda f: 1.0 + f, 1.0, 10.0) is None


def test_the_tour_constant_fit_recovers_a_known_beta_and_skips_one_stop():
    rng = random.Random(9)
    samples = [(k, a, 0.83 * math.sqrt(k * a)) for k, a in
               ((rng.randint(2, 40), rng.uniform(1e4, 1e6)) for _ in range(50))]
    samples.append((1, 1e6, 12345.0))
    assert math.isclose(TP.fit_beta(samples), 0.83, rel_tol=1e-12)
    with pytest.raises(ValueError):
        TP.fit_beta([(1, 1e4, 10.0), (0, 1e4, 0.0)])


def test_the_skip_rule_is_sound():
    """The bound is at least each setting's own best, and a skipped setting
    never holds the best plan (random cases of at most 7 devices)."""
    rng = random.Random(4100)
    multi = skipped = 0
    for _ in range(300):
        inst = random_instance(rng, rng.randint(1, 7), quantum=rng.choice([None, 2.5]))
        if len(inst.settings) < 2:
            continue
        multi += 1
        sol = solve(inst)
        for s in inst.settings:
            assert TP.served_upper_bound(inst, s) >= sol.per_setting[s.name] - 1e-7
        for name, flag in TP.skip(inst).items():
            if flag:
                skipped += 1
                assert sol.per_setting[name] < sol.value - 1e-9
    assert multi >= 100 and skipped >= 10


def test_a_far_setting_is_skipped_when_the_dock_setting_serves_everyone():
    """Every device sits next to the dock: the narrow setting serves all from
    one stop, and a setting that reaches no one within the limit is skipped."""
    from experiments.planner_optimality.problem import Device, Instance

    devs = tuple(Device(f"d{i}", (3.0 * i, 0.0), 1.0, 1e3, 1e6) for i in range(4))
    tiny = Setting.constant("tiny", 1.0, 1e3)  # 1000 s a device: nothing fits
    inst = Instance(devices=devs, settings=(NARROW, tiny), dock=(0.0, 0.0), speed_m_s=5.0,
                    time_limit_s=60.0, upload_s=0.18, sites=tuple(d.position for d in devs))
    assert TP.served_upper_bound(inst, tiny) == 0.0
    assert TP.skip(inst) == {"narrow": False, "tiny": True}
