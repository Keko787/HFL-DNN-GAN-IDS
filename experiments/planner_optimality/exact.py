"""Planner optimality analysis, Phase 3 steps 3.2 and 3.3: the exact solver and the one-stop methods.

:func:`solve` is the true best plan of the simplified problem
(``problem.py``) over the instance's site list. It rests on one fact from T1
(the proof of Proposition 4): splitting a stop into one-device stops at the
same site, in any order, keeps a plan valid, since each device is then checked
at its own finish, which is no later than the old stop's, and the last finish
is unchanged. So some best plan serves one device per stop, and a plan is a
sequence of (device, site) pairs. The dynamic program runs over the states
(set of devices served, site the drone is at), keeping the earliest time the
drone can be there. Earlier is never worse, because every rule is an upper
bound on a time that only grows along the route. It runs once per radio
setting and keeps the best. A state is kept only if the drone can still fly
home and upload within the time limit; by the triangle inequality nothing
after it can then make the trip shorter, so this drops no plan. States grow
like 2^n times the number of sites, which bounds the sizes it reaches (step
3.9).

:func:`solve_grouped` is the best plan over the planner's own, smaller set of
plans (step 3.8): one fixed stop per group, each group visited at most once,
serving a non-empty subset of its members as one stop, whose finish every
member's deadline must meet.

:func:`best_one_stop` is T1's Proposition 2: the best plan with at most one
stop, by a knapsack over the devices in order of decreasing room.
:func:`best_one_site` is Proposition 4: the best plan when the instance has
one site and the drone may stop there many times, by Lawler and Moore's
dynamic program in order of the latest finish. Both keep a Pareto front of
(send time, importance) rather than a table over integer times, so they are
exact on float send times.

Every method returns a :class:`Solution` whose plan passes
:func:`~experiments.planner_optimality.problem.check_plan` with the reported value (the
tests check this).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from experiments.planner_optimality.problem import TOL, Instance, Plan, Setting, Stop

__all__ = [
    "Solution", "TooLarge", "MAX_CELLS",
    "solve", "solve_grouped", "best_one_stop", "best_one_site",
]

#: The largest DP table :func:`solve` builds, in cells (states x sites): about
#: 11 bytes each, so 40 million is about 440 MB.
MAX_CELLS = 40_000_000

Point = Tuple[float, float]


class TooLarge(Exception):
    """The instance's DP table would exceed the cell limit."""


@dataclass(frozen=True)
class Solution:
    """A best plan and how it was found.

    ``value`` is its served importance, ``plan`` the plan, ``method`` the
    function that found it, ``states`` the DP states it reached (summed over
    settings), ``seconds`` the wall time, and ``per_setting`` the best value
    found on each setting.
    """

    value: float
    plan: Plan
    method: str
    states: int
    seconds: float
    per_setting: Mapping[str, float] = field(default_factory=dict)


def _sites(instance: Instance) -> List[Point]:
    if instance.sites is None:
        raise ValueError("the exact methods search a finite site list: give the instance its sites")
    return list(dict.fromkeys(tuple(p) for p in instance.sites))


def _send_options(instance: Instance, setting: Setting,
                  sites: Sequence[Point]) -> List[List[Tuple[int, float]]]:
    """For each device, the sites in reach of it on ``setting`` and its send time there."""
    out = []
    for dev in instance.devices:
        opts = []
        for q, p in enumerate(sites):
            d = math.dist(p, dev.position)
            if setting.reaches(d):
                opts.append((q, setting.send_s(dev.size_bytes, d)))
        out.append(opts)
    return out


# --------------------------------------------------------------------------- #
# The exact solver
# --------------------------------------------------------------------------- #

def solve(instance: Instance, *, max_cells: int = MAX_CELLS) -> Solution:
    """The best plan over the instance's sites, on its best setting (step 3.2)."""
    t0 = time.perf_counter()
    sites = _sites(instance)
    n, n_sites = len(instance.devices), len(sites)
    dock = n_sites                                  # the dock's index among the points
    cells = (1 << n) * (n_sites + 1)
    if cells > max_cells:
        raise TooLarge(f"{n} devices and {n_sites} sites need {cells:,} cells, over {max_cells:,}")
    pts = sites + [tuple(instance.dock)]
    tau = np.array([[instance.travel_s(a, b) for b in pts] for a in pts], dtype=float)
    limit = instance.time_limit_s + TOL
    upload = instance.upload_s
    home_leg = tau[:n_sites, dock] + upload         # from each site: back to the dock and upload
    deadlines = [d.deadline_s + TOL for d in instance.devices]

    masks = np.arange(1 << n, dtype=np.int64)
    weight_of = np.zeros(1 << n)
    popcount = np.zeros(1 << n, dtype=np.int64)
    for j, dev in enumerate(instance.devices):
        bit = (masks >> j) & 1
        weight_of += bit * dev.weight
        popcount += bit
    layers = [masks[popcount == k] for k in range(n + 1)]

    best_value, best_plan, states = 0.0, Plan(instance.settings[0].name), 0
    per_setting: Dict[str, float] = {}
    for setting in instance.settings:
        opts = _send_options(instance, setting, sites)
        t = np.full((1 << n, n_sites + 1), np.inf)
        last = np.full((1 << n, n_sites + 1), -1, dtype=np.int8)
        prev = np.full((1 << n, n_sites + 1), -1, dtype=np.int16)
        t[0, dock] = 0.0
        for k in range(n):
            m = layers[k]
            tk = t[m]
            alive = np.isfinite(tk).any(axis=1)
            if not alive.any():
                break
            m, tk = m[alive], tk[alive]
            # Arrival at each site from the best place to have been.
            arrive = np.full((len(m), n_sites), np.inf)
            came = np.zeros((len(m), n_sites), dtype=np.int16)
            for p in range(n_sites + 1):
                col = tk[:, p]
                if not np.isfinite(col).any():
                    continue
                cand = col[:, None] + tau[p, None, :n_sites]
                better = cand < arrive
                arrive = np.where(better, cand, arrive)
                came = np.where(better, np.int16(p), came)
            for j in range(n):
                if not opts[j]:
                    continue
                free = ((m >> j) & 1) == 0
                if not free.any():
                    continue
                nxt = m[free] | (1 << j)
                arr_j, came_j = arrive[free], came[free]
                for q, send in opts[j]:
                    fin = arr_j[:, q] + send
                    ok = (fin <= deadlines[j]) & (fin + home_leg[q] <= limit)
                    if not ok.any():
                        continue
                    tgt, fv = nxt[ok], fin[ok]
                    imp = fv < t[tgt, q]
                    if not imp.any():
                        continue
                    tgt = tgt[imp]
                    t[tgt, q] = fv[imp]
                    last[tgt, q] = j
                    prev[tgt, q] = came_j[ok][imp, q]
        reached = np.isfinite(t).any(axis=1)
        states += int(np.isfinite(t).sum())
        vals = np.where(reached, weight_of, -np.inf)
        mask = int(np.argmax(vals))
        value = float(vals[mask])
        per_setting[setting.name] = value
        if value > best_value + 1e-12:
            best_value = value
            best_plan = _walk_back(instance, setting, sites, t, last, prev, mask, dock)
    return Solution(best_value, best_plan, "solve", states, time.perf_counter() - t0, per_setting)


def _walk_back(instance, setting, sites, t, last, prev, mask, dock) -> Plan:
    q = int(np.argmin(t[mask]))
    stops: List[Stop] = []
    while mask:
        j = int(last[mask, q])
        p = int(prev[mask, q])
        stops.append(Stop(sites[q], (instance.devices[j].id,)))
        mask ^= 1 << j
        q = p
    assert q == dock
    return Plan(setting.name, tuple(reversed(stops)))


# --------------------------------------------------------------------------- #
# The planner's own set of plans (step 3.8)
# --------------------------------------------------------------------------- #

def solve_grouped(instance: Instance, groups: Mapping[str, Sequence[Stop]]) -> Solution:
    """The best plan over the planner's plan set, on its best setting.

    ``groups[setting]`` are the stops the planner is offered on that setting:
    each a site and its members, every device in at most one. A plan visits
    distinct groups in any order and serves a non-empty subset of each
    group's members there, as one stop. Exponential in the devices and in
    each group's size: for the small cases of step 3.8.
    """
    t0 = time.perf_counter()
    index = {d.id: j for j, d in enumerate(instance.devices)}
    limit = instance.time_limit_s + TOL
    best_value, best_plan, states = 0.0, Plan(instance.settings[0].name), 0
    per_setting: Dict[str, float] = {}
    for setting in instance.settings:
        offered = tuple(groups.get(setting.name, ()))
        members = []
        for g in offered:
            row = []
            for did in g.devices:
                dev = instance.device(did)
                d = math.dist(g.site, dev.position)
                if setting.reaches(d):
                    row.append((index[did], setting.send_s(dev.size_bytes, d), dev.deadline_s))
            members.append(row)
        group_bits = [sum(1 << j for j, _, _ in row) for row in members]
        home = [instance.travel_s(g.site, instance.dock) + instance.upload_s for g in offered]
        # state (mask, current group or -1 at the dock) -> (earliest time, parent, served subset).
        # Every move serves someone, so a state's parents all serve fewer
        # devices: the states are expanded by layers of the served count.
        frontier: Dict[Tuple[int, int], float] = {(0, -1): 0.0}
        parent: Dict[Tuple[int, int], Tuple[Tuple[int, int], Tuple[int, ...]]] = {}
        best_here, best_state = 0.0, (0, -1)
        layers: Dict[int, List[Tuple[int, int]]] = {0: [(0, -1)]}
        for count in range(len(instance.devices) + 1):
            for state in layers.pop(count, ()):
                mask, g = state
                clock = frontier[state]
                here = instance.dock if g < 0 else offered[g].site
                for h, row in enumerate(members):
                    if not row or mask & group_bits[h]:
                        continue
                    arrive = clock + instance.travel_s(here, offered[h].site)
                    # A subset that is late or over the limit refuses its supersets
                    # (the send times add up and the deadline is their minimum).
                    refused: List[int] = []
                    for size in range(1, len(row) + 1):
                        for sub in combinations(row, size):
                            bits = sum(1 << j for j, _, _ in sub)
                            if any(bits & r == r for r in refused):
                                continue
                            fin = arrive + math.fsum(s for _, s, _ in sub)
                            if fin > min(dl for _, _, dl in sub) + TOL or fin + home[h] > limit:
                                refused.append(bits)
                                continue
                            nxt = (mask | bits, h)
                            if nxt not in frontier:
                                layers.setdefault(count + size, []).append(nxt)
                            if fin < frontier.get(nxt, math.inf):
                                frontier[nxt] = fin
                                parent[nxt] = (state, tuple(j for j, _, _ in sub))
        states += len(frontier)
        for (mask, g), _ in frontier.items():
            w = math.fsum(instance.devices[j].weight for j in range(len(instance.devices))
                          if mask >> j & 1)
            if w > best_here + 1e-12:
                best_here, best_state = w, (mask, g)
        per_setting[setting.name] = best_here
        if best_here > best_value + 1e-12:
            stops: List[Stop] = []
            s = best_state
            while s in parent:
                p, served = parent[s]
                stops.append(Stop(offered[s[1]].site, tuple(instance.devices[j].id for j in served)))
                s = p
            best_value, best_plan = best_here, Plan(setting.name, tuple(reversed(stops)))
    return Solution(best_value, best_plan, "solve_grouped", states, time.perf_counter() - t0,
                    per_setting)


# --------------------------------------------------------------------------- #
# T1's one-stop methods (step 3.3)
# --------------------------------------------------------------------------- #

_Front = List[Tuple[float, float, Tuple[int, ...]]]   # (send time, importance, devices)


def _add(front: _Front, entry: Tuple[float, float, Tuple[int, ...]]) -> _Front:
    """Insert ``entry`` into a Pareto front (time up, importance up), dropping what it beats."""
    c, v, _ = entry
    if any(c2 <= c + 1e-12 and v2 >= v - 1e-12 for c2, v2, _ in front):
        return front
    kept = [e for e in front if not (c <= e[0] + 1e-12 and v >= e[1] - 1e-12)]
    kept.append(entry)
    kept.sort()
    return kept


def best_one_stop(instance: Instance) -> Solution:
    """T1's Proposition 2: the best plan with at most one stop.

    For each setting and site, a stop serving S is valid when its send time
    is at most every member's room E_j = min(D_j, T - back_j) - arrival.
    In order of decreasing room the last device of S has the least, so the
    best stop ending with device t is t plus the best set of earlier devices
    within E_t - send_t: one knapsack front, extended device by device.
    """
    t0 = time.perf_counter()
    sites = _sites(instance)
    best_value, best_plan, states = 0.0, Plan(instance.settings[0].name), 0
    per_setting: Dict[str, float] = {}
    for setting in instance.settings:
        best_here = 0.0
        for p in sites:
            alpha = instance.travel_s(instance.dock, p)
            beta = instance.travel_s(p, instance.dock) + instance.upload_s
            rows = []
            for j, dev in enumerate(instance.devices):
                d = math.dist(p, dev.position)
                if setting.reaches(d):
                    room = min(dev.deadline_s, instance.time_limit_s - beta) - alpha
                    rows.append((room, j, setting.send_s(dev.size_bytes, d)))
            rows.sort(key=lambda r: -r[0])
            front: _Front = [(0.0, 0.0, ())]
            for room, j, send in rows:
                cap = room - send + TOL
                fits = [e for e in front if e[0] <= cap]
                if fits and room + TOL >= send:
                    c, v, devs = max(fits, key=lambda e: e[1])
                    value = v + instance.devices[j].weight
                    if value > best_here + 1e-12:
                        best_here = value
                    if value > best_value + 1e-12:
                        best_value = value
                        ids = tuple(instance.devices[i].id for i in devs + (j,))
                        best_plan = Plan(setting.name, (Stop(p, ids),))
                for c, v, devs in list(front):
                    front = _add(front, (c + send, v + instance.devices[j].weight, devs + (j,)))
                states += len(front)
        per_setting[setting.name] = best_here
    return Solution(best_value, best_plan, "best_one_stop", states, time.perf_counter() - t0,
                    per_setting)


def best_one_site(instance: Instance) -> Solution:
    """T1's Proposition 4: the best plan when the instance has exactly one site.

    The drone may stop at the site many times. Some best plan serves one
    device per stop, in order of the latest finish L_j = min(D_j, T - back)
    (earliest due first), so Lawler and Moore's program goes through the
    devices in that order and keeps, for each total send time, the most
    importance on time.
    """
    t0 = time.perf_counter()
    sites = _sites(instance)
    if len(sites) != 1:
        raise ValueError(f"best_one_site needs exactly one site, got {len(sites)}")
    p = sites[0]
    alpha = instance.travel_s(instance.dock, p)
    beta = instance.travel_s(p, instance.dock) + instance.upload_s
    best_value, best_plan, states = 0.0, Plan(instance.settings[0].name), 0
    per_setting: Dict[str, float] = {}
    for setting in instance.settings:
        rows = []
        for j, dev in enumerate(instance.devices):
            d = math.dist(p, dev.position)
            if setting.reaches(d):
                latest = min(dev.deadline_s, instance.time_limit_s - beta)
                rows.append((latest, j, setting.send_s(dev.size_bytes, d)))
        rows.sort()
        front: _Front = [(0.0, 0.0, ())]
        for latest, j, send in rows:
            for c, v, devs in list(front):
                if alpha + c + send <= latest + TOL:
                    front = _add(front, (c + send, v + instance.devices[j].weight, devs + (j,)))
            states += len(front)
        c, v, devs = max(front, key=lambda e: e[1])
        per_setting[setting.name] = v
        if v > best_value + 1e-12:
            best_value = v
            best_plan = Plan(setting.name, tuple(Stop(p, (instance.devices[i].id,)) for i in devs))
    return Solution(best_value, best_plan, "best_one_site", states, time.perf_counter() - t0,
                    per_setting)
