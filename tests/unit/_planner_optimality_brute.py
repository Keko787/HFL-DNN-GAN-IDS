"""Brute-force references for the exact solver (step 3.4).

Independent of ``experiments.planner_optimality.exact``: plain depth-first enumeration of
plans, with no earliest-time dominance. A prefix that breaks a rule is cut
off, which loses nothing: a late stop stays late, and by the triangle
inequality a prefix that cannot get home in time has no extension that can.
:func:`brute_singleton` also cuts a branch whose value plus every device left
cannot beat the best found (branch and bound), which loses no better plan.

* :func:`brute_singleton`: every plan of one-device stops (every order, every
  site in reach of each device), on every setting.
* :func:`brute_general`: every plan, stops of any size, on every setting; for
  four devices or fewer. It checks that the one-device family loses nothing.
* :func:`brute_grouped`: every plan of the planner's family (distinct groups,
  a non-empty subset of members each).
* :func:`random_instance`: the random cases.
"""

from __future__ import annotations

import math
import random
from itertools import combinations
from typing import List, Optional, Sequence, Tuple

from experiments.planner_optimality.problem import TOL, Device, Instance, Plan, Setting, Stop


def _options(inst: Instance, setting: Setting, sites):
    out = []
    for dev in inst.devices:
        row = []
        for p in sites:
            d = math.dist(p, dev.position)
            if d <= setting.reach_m + TOL:
                row.append((p, setting.send_s(dev.size_bytes, d)))
        out.append(row)
    return out


def brute_singleton(inst: Instance) -> Tuple[float, Plan]:
    sites = list(dict.fromkeys(inst.sites))
    best = [0.0, Plan(inst.settings[0].name)]
    for setting in inst.settings:
        opts = _options(inst, setting, sites)
        servable = [j for j in range(len(inst.devices)) if opts[j]]

        def dfs(here, clock, served, value, stops):
            if value > best[0] + 1e-12:
                best[0], best[1] = value, Plan(setting.name, tuple(stops))
            # Branch and bound: even serving every device left cannot beat the best.
            if value + math.fsum(inst.devices[j].weight for j in servable
                                 if j not in served) <= best[0] + 1e-12:
                return
            for j, dev in enumerate(inst.devices):
                if j in served:
                    continue
                for p, send in opts[j]:
                    fin = clock + inst.travel_s(here, p) + send
                    if fin > dev.deadline_s + TOL:
                        continue
                    if fin + inst.travel_s(p, inst.dock) + inst.upload_s > inst.time_limit_s + TOL:
                        continue
                    dfs(p, fin, served | {j}, value + dev.weight, stops + [Stop(p, (dev.id,))])

        dfs(inst.dock, 0.0, frozenset(), 0.0, [])
    return best[0], best[1]


def brute_general(inst: Instance) -> float:
    if len(inst.devices) > 4:
        raise ValueError("brute_general is for four devices or fewer")
    sites = list(dict.fromkeys(inst.sites))
    best = 0.0
    for setting in inst.settings:
        opts = _options(inst, setting, sites)
        send = {(j, p): s for j, row in enumerate(opts) for p, s in row}

        def dfs(here, clock, served, value):
            nonlocal best
            best = max(best, value)
            rest = [j for j in range(len(inst.devices)) if j not in served]
            for p in sites:
                inreach = [j for j in rest if (j, p) in send]
                for size in range(1, len(inreach) + 1):
                    for sub in combinations(inreach, size):
                        fin = clock + inst.travel_s(here, p) + math.fsum(send[(j, p)] for j in sub)
                        if fin > min(inst.devices[j].deadline_s for j in sub) + TOL:
                            continue
                        if fin + inst.travel_s(p, inst.dock) + inst.upload_s > inst.time_limit_s + TOL:
                            continue
                        dfs(p, fin, served | set(sub),
                            value + math.fsum(inst.devices[j].weight for j in sub))

        dfs(inst.dock, 0.0, frozenset(), 0.0)
    return best


def brute_grouped(inst: Instance, groups) -> float:
    best = 0.0
    for setting in inst.settings:
        offered = list(groups.get(setting.name, ()))

        def dfs(here, clock, used, value):
            nonlocal best
            best = max(best, value)
            for h, g in enumerate(offered):
                if h in used:
                    continue
                devs = [inst.device(d) for d in g.devices
                        if math.dist(g.site, inst.device(d).position) <= setting.reach_m + TOL]
                for size in range(1, len(devs) + 1):
                    for sub in combinations(devs, size):
                        fin = clock + inst.travel_s(here, g.site) + math.fsum(
                            setting.send_s(d.size_bytes, math.dist(g.site, d.position)) for d in sub)
                        if fin > min(d.deadline_s for d in sub) + TOL:
                            continue
                        if fin + inst.travel_s(g.site, inst.dock) + inst.upload_s > inst.time_limit_s + TOL:
                            continue
                        dfs(g.site, fin, used | {h}, value + math.fsum(d.weight for d in sub))

        dfs(inst.dock, 0.0, frozenset(), 0.0)
    return best


def random_setting(rng: random.Random, name: str) -> Setting:
    reach = rng.uniform(25.0, 80.0)
    k = rng.randint(1, 3)
    cuts = sorted(rng.uniform(0.2, 0.9) * reach for _ in range(k - 1)) + [reach]
    rates = sorted((rng.uniform(1_000.0, 10_000.0) for _ in range(k)), reverse=True)
    return Setting(name, reach, tuple(zip(cuts, rates)))


def random_instance(rng: random.Random, n: int, *, n_extra_sites: int = 2,
                    one_site: bool = False, deadlines: bool = True,
                    quantum: Optional[float] = None) -> Instance:
    """Devices on a 200 m square, sites at some devices and a few extra points."""
    devs = []
    for j in range(n):
        dl = rng.uniform(10.0, 70.0) if deadlines and rng.random() < 0.5 else math.inf
        devs.append(Device(f"d{j}", (rng.uniform(-100, 100), rng.uniform(-100, 100)),
                           weight=rng.choice([1, 1, 2, 3, 0.5]), deadline_s=dl,
                           size_bytes=rng.choice([0.0, 5_000.0, 10_000.0, 20_000.0])))
    settings = tuple(random_setting(rng, f"s{b}") for b in range(rng.randint(1, 3)))
    if one_site:
        sites: List = [(rng.uniform(-30, 30), rng.uniform(-30, 30))]
        devs = [Device(d.id, (sites[0][0] + rng.uniform(-20, 20), sites[0][1] + rng.uniform(-20, 20)),
                       weight=d.weight, deadline_s=d.deadline_s, size_bytes=d.size_bytes)
                for d in devs]
    else:
        sites = [d.position for d in devs if rng.random() < 0.7]
        sites += [(rng.uniform(-100, 100), rng.uniform(-100, 100)) for _ in range(n_extra_sites)]
        if rng.random() < 0.3:
            sites.append((0.0, 0.0))
    return Instance(devices=tuple(devs), settings=settings, dock=(0.0, 0.0),
                    speed_m_s=10.0, time_limit_s=rng.uniform(20.0, 80.0),
                    upload_s=rng.choice([0.0, 2.0, 5.0]), sites=tuple(sites),
                    travel_quantum_s=quantum)
