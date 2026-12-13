"""Planner optimality analysis, Phase 3 step 3.10: an upper bound for sizes the solver cannot reach.

:func:`lp_bound` is a linear program whose optimum is never below the best
plan's served importance, solved with SciPy's HiGHS. Per setting (a plan uses
one setting, so the bound is the largest over settings), with x_jp the share
of device j served at site p (in reach) and y_p the share of site p visited:

    max   sum_j w_j sum_p x_jp
    s.t.  sum_p x_jp <= 1                              each device once
          x_jp <= y_p <= z <= 1                        a device's site is visited
          sum_jp send_jp x_jp + sum_p nn_p y_p + (nn_o + u) z <= T     time
          sum_{j : D_j <= D} sum_p send_jp x_jp <= D   for each deadline D
          x_jp = 0 when p cannot be reached, served and left in time at all

Why each row holds for every valid plan (x, y, z its 0/1 indicators):

* *Time.* The trip is the sends plus the legs plus the upload. Count each
  leg between distinct points as half of each end: every point the route
  visits has a leg in and a leg out, each at least the point's
  nearest-neighbour leg ``nn`` among the dock and all sites (rounded up when
  travel is rounded, as ``Instance.travel_s`` is). So the legs total at least
  the sum of ``nn`` over the visited points, the dock included.
* *Deadlines.* The devices due by D all finish sending by D, one after
  another from time 0, so their sends fit in [0, D].
* *Reachable.* A device served at p is reached no sooner than flying straight
  there, finishes no sooner than that plus its send, and the drone is home no
  sooner than that plus the leg back and the upload.

The matrix is sparse (one row per device, per device-site pair, per site,
the time row and one per deadline), so it scales to the full site list at
96 devices; sites no device can use are left out, which leaves the optimum
as it was.

It is a relaxation of a plan, not of a route, so it is weak where the route
matters; its job is to bound the gap from above where the exact solver runs
out (step 5.4) and to be checked against it where both exist.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Tuple

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from experiments.planner_optimality.problem import TOL, Instance

__all__ = ["Bound", "lp_bound"]

Point = Tuple[float, float]


@dataclass(frozen=True)
class Bound:
    """An upper bound on the best plan's value, its per-setting values and time."""

    value: float
    per_setting: Mapping[str, float] = field(default_factory=dict)
    seconds: float = 0.0


def _nearest_legs(instance: Instance, points: List[Point]) -> List[float]:
    """Each point's shortest leg to a different point. The flying time never
    falls as the distance grows, so it is the leg to the nearest such point,
    found with a k-d tree (the dock may sit on a site: at most two points
    coincide, so three neighbours always hold a different one)."""
    if len(points) < 2:
        return [0.0] * len(points)
    arr = np.asarray(points, dtype=float)
    dist, idx = cKDTree(arr).query(arr, k=min(len(points), 3))
    out = []
    for i, a in enumerate(points):
        near = next((points[j] for d, j in zip(dist[i], idx[i]) if j != i and d > 0), None)
        if near is None:  # every neighbour found coincides with a: look at all
            others = [instance.travel_s(a, b) for b in points if b != a]
            out.append(min(others) if others else 0.0)
        else:
            out.append(instance.travel_s(a, near))
    return out


def lp_bound(instance: Instance) -> Bound:
    t0 = time.perf_counter()
    if instance.sites is None:
        raise ValueError("the bound is over a finite site list: give the instance its sites")
    sites = list(dict.fromkeys(tuple(p) for p in instance.sites))
    dock = tuple(instance.dock)
    nn = _nearest_legs(instance, sites + [dock])
    out_s = [instance.travel_s(dock, p) for p in sites]
    back_s = [instance.travel_s(p, dock) for p in sites]
    dev_xy = np.asarray([d.position for d in instance.devices], dtype=float).reshape(-1, 2)
    site_xy = np.asarray(sites, dtype=float).reshape(-1, 2)
    far = np.sqrt(((dev_xy[:, None, :] - site_xy[None, :, :]) ** 2).sum(axis=2))
    limit = instance.time_limit_s
    per: Dict[str, float] = {}
    for setting in instance.settings:
        cols: List[Tuple[int, int, float]] = []          # (device, site, send)
        for j, q in zip(*np.nonzero(far <= setting.reach_m + 2 * TOL + 1e-9)):
            dev, p = instance.devices[j], sites[q]
            d = math.dist(p, dev.position)
            if not setting.reaches(d):
                continue
            send = setting.send_s(dev.size_bytes, d)
            fin = out_s[q] + send
            if fin > dev.deadline_s + TOL:
                continue
            if fin + back_s[q] + instance.upload_s > limit + TOL:
                continue
            cols.append((int(j), int(q), send))
        if not cols:
            per[setting.name] = 0.0
            continue
        # A site no device can use stays unvisited at the optimum: leave it out.
        used = sorted({q for _, q, _ in cols})
        ycol = {q: len(cols) + i for i, q in enumerate(used)}
        nz = len(cols) + len(used)
        nvar = nz + 1
        c = np.zeros(nvar)
        for k, (j, _, _) in enumerate(cols):
            c[k] = -instance.devices[j].weight
        r_i: List[int] = []
        c_i: List[int] = []
        vals: List[float] = []
        rhs: List[float] = []

        def add(row: Dict[int, float], b: float) -> None:
            for i, v in row.items():
                r_i.append(len(rhs))
                c_i.append(i)
                vals.append(v)
            rhs.append(b)

        mine: Dict[int, List[int]] = {}
        for k, (j, _, _) in enumerate(cols):
            mine.setdefault(j, []).append(k)
        for j in sorted(mine):
            if len(mine[j]) > 1:
                add({k: 1.0 for k in mine[j]}, 1.0)
        for k, (_, q, _) in enumerate(cols):
            add({k: 1.0, ycol[q]: -1.0}, 0.0)
        for q in used:
            add({ycol[q]: 1.0, nz: -1.0}, 0.0)
        if math.isfinite(limit):
            row = {k: send for k, (_, _, send) in enumerate(cols)}
            for q in used:
                row[ycol[q]] = nn[q]
            row[nz] = nn[len(sites)] + instance.upload_s
            add(row, limit)
        for due in sorted({d.deadline_s for d in instance.devices if math.isfinite(d.deadline_s)}):
            row = {k: send for k, (j, _, send) in enumerate(cols)
                   if instance.devices[j].deadline_s <= due}
            if row:
                add(row, due + TOL)
        a_ub = coo_matrix((vals, (r_i, c_i)), shape=(len(rhs), nvar)).tocsr()
        res = linprog(c, A_ub=a_ub, b_ub=np.array(rhs), bounds=(0.0, 1.0), method="highs")
        if res.status != 0:
            raise RuntimeError(f"the bound's LP did not solve: {res.message}")
        per[setting.name] = float(-res.fun)
    value = max(per.values(), default=0.0)
    return Bound(value=value + 1e-9, per_setting=per, seconds=time.perf_counter() - t0)
