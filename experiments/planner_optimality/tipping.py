"""Planner optimality analysis, Phase 4 steps 4.8 to 4.10: when the long-reach setting wins (T4).

**The model (step 4.8).** Serving all n devices of a square field of area A
on setting c takes about

    T_c = tour_c / v + n * S * g_c + u,    tour_c = beta * sqrt(k_c * A),

where k_c is the setting's stop count (two or more stops; one stop near the
dock flies about nothing), v the speed, S a device's session bytes, u the
upload, and g_c the mean of 1/rate over a member's distance from its stop,
taken as uniform on a disc of radius rho_c = min(r_c, sqrt(A / (pi k_c))):
the area each stop serves, at most the reach. The tour is the
Beardwood-Halton-Hammersley form [10], fitted on the planner's own stops
(step 4.9), since the theorem is for many points and the planner has few
stops.

The time is linear in S, so two settings tie at one data size,

    S* = (tour_a/v - tour_b/v) / (n * (g_b - g_a)),

and the faster-sending setting a wins above it. In the device count, with one
stop each for the wide setting's devices (k = n, a sparse field) and the
narrow setting serving the field from one stop near the dock, the wide setting
wins once n > n* = beta^2 A / (v S (g_n - g_w))^2: its flying grows like
sqrt(n), the narrow setting's extra sending like n. :func:`tipping_size`
solves for S, :func:`tipping_count` and :func:`tipping_field` bisect for n and
the field.

**The skip rule (step 4.10).** :func:`skip` says which settings cannot hold
the best plan of a simplified instance, by comparing an upper bound on what
each setting can serve within the limit (:func:`served_upper_bound`) with a
plan another setting has (the best one-stop plan, T1 Proposition 2). It is
sound: a skipped setting's best is below the overall best. The planner is not
changed; Phase 5 tests the rule offline.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from experiments.planner_optimality.problem import Instance, Setting

__all__ = [
    "BETA_BHH", "Prediction", "tour_s", "mean_inverse_rate", "predict", "best_setting",
    "tipping_size", "tipping_count", "tipping_field", "fit_beta",
    "served_upper_bound", "skip",
]

#: A starting value for the tour constant: about 0.71 for many uniform points
#: in a square. Step 4.9 fits the planner's own (``fit_beta``).
BETA_BHH = 0.7124


def tour_s(k: int, area_m2: float, speed_m_s: float, beta: float = BETA_BHH) -> float:
    """The tour through ``k`` stops spread over ``area_m2``, in seconds: beta*sqrt(kA)/v.

    One stop or none flies nothing in this model (a stop near the dock)."""
    if k < 0 or area_m2 < 0 or speed_m_s <= 0:
        raise ValueError("k and the area must be >= 0, the speed > 0")
    if k <= 1:
        return 0.0
    return beta * math.sqrt(k * area_m2) / speed_m_s


def mean_inverse_rate(setting: Setting, radius_m: float) -> float:
    """The mean of 1/rate (s per byte) over a member uniform on a disc of
    radius ``radius_m`` (at most the reach) around its stop."""
    rho = min(float(radius_m), setting.reach_m)
    if rho <= 0:
        return 1.0 / setting.rate_steps[0][1]
    total, lo = 0.0, 0.0
    for up_to, rate in setting.rate_steps:
        hi = min(up_to, rho)
        if hi > lo:
            total += (hi * hi - lo * lo) / (rho * rho) / rate
            lo = hi
        if up_to >= rho:
            break
    return total


@dataclass(frozen=True)
class Prediction:
    setting: str
    stops: int
    rho_m: float
    travel_s: float
    send_s: float
    upload_s: float

    @property
    def total_s(self) -> float:
        return self.travel_s + self.send_s + self.upload_s


def predict(setting: Setting, n: int, area_m2: float, size_bytes: float, *, stops: int,
            speed_m_s: float, upload_s: float, beta: float = BETA_BHH) -> Prediction:
    """T_c for ``n`` devices on ``area_m2`` served from ``stops`` stops."""
    if n < 0 or stops < 0:
        raise ValueError("n and stops must be >= 0")
    k = max(1, int(stops))
    rho = min(setting.reach_m, math.sqrt(area_m2 / (math.pi * k)))
    g = mean_inverse_rate(setting, rho)
    return Prediction(setting.name, int(stops), rho, tour_s(int(stops), area_m2, speed_m_s, beta),
                      n * size_bytes * g, upload_s)


def best_setting(predictions: Sequence[Prediction]) -> str:
    """The setting with the smallest predicted time (ties: the first given)."""
    return min(predictions, key=lambda p: p.total_s).setting


def tipping_size(a: Prediction, b: Prediction, size_bytes: float) -> Optional[float]:
    """The data size at which ``a`` and ``b`` tie, from two predictions made at
    ``size_bytes`` (the send time is linear in the size); None if they never tie
    (equal mean rates)."""
    if size_bytes <= 0:
        raise ValueError("size_bytes must be > 0")
    ga, gb = a.send_s / size_bytes, b.send_s / size_bytes
    if math.isclose(ga, gb, rel_tol=1e-12, abs_tol=0.0):
        return None
    return ((a.travel_s + a.upload_s) - (b.travel_s + b.upload_s)) / (gb - ga)


def _bisect(f: Callable[[float], float], lo: float, hi: float, iters: int = 200) -> Optional[float]:
    flo, fhi = f(lo), f(hi)
    if flo == 0:
        return lo
    if (flo > 0) == (fhi > 0):
        return None
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if (fm > 0) == (flo > 0):
            lo, flo = mid, fm
        else:
            hi = mid
    return 0.5 * (lo + hi)


def tipping_count(diff: Callable[[float], float], lo: float = 1.0, hi: float = 1e4) -> Optional[float]:
    """The device count where ``diff(n)`` (one setting's time less another's) changes sign."""
    return _bisect(diff, lo, hi)


def tipping_field(diff: Callable[[float], float], lo: float = 1.0, hi: float = 1e4) -> Optional[float]:
    """The field half-width where ``diff(F)`` changes sign."""
    return _bisect(diff, lo, hi)


def fit_beta(samples: Sequence[Tuple[int, float, float]]) -> float:
    """Least squares beta for tours: ``samples`` are (stops, area m^2, tour length m)
    with two or more stops; tour = beta * sqrt(stops * area)."""
    num = den = 0.0
    for k, area, length in samples:
        if k < 2:
            continue
        x = math.sqrt(k * area)
        num += x * length
        den += x * x
    if den == 0:
        raise ValueError("no sample with two or more stops")
    return num / den


# --------------------------------------------------------------------------- #
# The skip rule
# --------------------------------------------------------------------------- #

def served_upper_bound(instance: Instance, setting: Setting) -> float:
    """An upper bound on the importance any plan on ``setting`` serves.

    A plan that serves device j stops at a site that reaches it, so it flies
    at least a_j out and a_j back (a_j: the travel to the nearest such site)
    and sends for at least c_j (the shortest send there). For each R, the
    devices with a_j <= R that can each be served on their own fit in
    T - u - 2R of sending in all; the fractional knapsack over them bounds
    the weight, and the bound is the largest over R.
    """
    from experiments.planner_optimality.exact import _sites

    T, u = instance.time_limit_s, instance.upload_s
    sites = _sites(instance)
    cand = []
    for dev in instance.devices:
        reaching = [p for p in sites if setting.reaches(math.dist(p, dev.position))]
        if not reaching:
            continue
        # Each is a lower bound on its own term, whichever site serves j.
        a_min = min(instance.travel_s(instance.dock, p) for p in reaching)
        c_min = min(setting.send_s(dev.size_bytes, math.dist(p, dev.position)) for p in reaching)
        if a_min + c_min > dev.deadline_s + 1e-9 or 2 * a_min + c_min + u > T + 1e-9:
            continue
        cand.append((a_min, c_min, dev.weight))
    if not cand:
        return 0.0
    out = 0.0
    for R in sorted({a for a, _, _ in cand}):
        room = T - u - 2 * R
        if room < 0:
            break
        items = sorted(((w, c) for a, c, w in cand if a <= R),
                       key=lambda wc: (-(wc[0] / wc[1]) if wc[1] > 0 else -math.inf))
        val, left = 0.0, room
        for w, c in items:
            if c <= left:
                val, left = val + w, left - c
            else:
                val += w * left / c
                break
        out = max(out, val)
    return out


def skip(instance: Instance, lower: Optional[Mapping[str, float]] = None) -> Dict[str, bool]:
    """For each setting, True when it cannot hold the best plan: its
    :func:`served_upper_bound` is below a plan another setting has.

    ``lower`` gives each setting's known plan value (default: its best
    one-stop plan, T1 Proposition 2)."""
    from experiments.planner_optimality.exact import best_one_stop

    if lower is None:
        lower = {}
        for s in instance.settings:
            one = Instance(devices=instance.devices, settings=(s,), dock=instance.dock,
                           speed_m_s=instance.speed_m_s, time_limit_s=instance.time_limit_s,
                           upload_s=instance.upload_s, sites=instance.sites,
                           travel_quantum_s=instance.travel_quantum_s)
            lower[s.name] = best_one_stop(one).value
    top = max(lower.values(), default=0.0)
    return {s.name: served_upper_bound(instance, s) < top - 1e-9 for s in instance.settings}
