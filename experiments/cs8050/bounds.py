"""CMP_SC 8050 project, Phase 3 step 3.10: an upper bound for sizes the solver cannot reach.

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

from experiments.cs8050.problem import TOL, Instance

__all__ = ["Bound", "lp_bound"]


@dataclass(frozen=True)
class Bound:
    """An upper bound on the best plan's value, its per-setting values and time."""

    value: float
    per_setting: Mapping[str, float] = field(default_factory=dict)
    seconds: float = 0.0


def lp_bound(instance: Instance) -> Bound:
    t0 = time.perf_counter()
    if instance.sites is None:
        raise ValueError("the bound is over a finite site list: give the instance its sites")
    sites = list(dict.fromkeys(tuple(p) for p in instance.sites))
    dock = tuple(instance.dock)
    points = sites + [dock]
    nn = []
    for i, a in enumerate(points):
        others = [instance.travel_s(a, b) for k, b in enumerate(points) if k != i and b != a]
        nn.append(min(others) if others else 0.0)
    limit = instance.time_limit_s
    per: Dict[str, float] = {}
    for setting in instance.settings:
        cols: List[Tuple[int, int, float]] = []          # (device, site, send)
        for j, dev in enumerate(instance.devices):
            for q, p in enumerate(sites):
                d = math.dist(p, dev.position)
                if not setting.reaches(d):
                    continue
                send = setting.send_s(dev.size_bytes, d)
                fin = instance.travel_s(dock, p) + send
                if fin > dev.deadline_s + TOL:
                    continue
                if fin + instance.travel_s(p, dock) + instance.upload_s > limit + TOL:
                    continue
                cols.append((j, q, send))
        if not cols:
            per[setting.name] = 0.0
            continue
        nx, ns = len(cols), len(sites)
        ny0, nz = nx, nx + ns                            # y_p at nx + q, z at nx + ns
        nvar = nx + ns + 1
        c = np.zeros(nvar)
        for k, (j, _, _) in enumerate(cols):
            c[k] = -instance.devices[j].weight
        rows, rhs = [], []

        def add(row: Dict[int, float], b: float) -> None:
            vec = np.zeros(nvar)
            for i, v in row.items():
                vec[i] += v
            rows.append(vec)
            rhs.append(b)

        for j in range(len(instance.devices)):
            mine = [k for k, (jj, _, _) in enumerate(cols) if jj == j]
            if len(mine) > 1:
                add({k: 1.0 for k in mine}, 1.0)
        for k, (_, q, _) in enumerate(cols):
            add({k: 1.0, ny0 + q: -1.0}, 0.0)
        for q in range(ns):
            add({ny0 + q: 1.0, nz: -1.0}, 0.0)
        if math.isfinite(limit):
            row = {k: send for k, (_, _, send) in enumerate(cols)}
            for q in range(ns):
                row[ny0 + q] = row.get(ny0 + q, 0.0) + nn[q]
            row[nz] = nn[ns] + instance.upload_s
            add(row, limit)
        for due in sorted({d.deadline_s for d in instance.devices if math.isfinite(d.deadline_s)}):
            row = {k: send for k, (j, _, send) in enumerate(cols)
                   if instance.devices[j].deadline_s <= due}
            if row:
                add(row, due + TOL)
        res = linprog(c, A_ub=np.array(rows), b_ub=np.array(rhs), bounds=[(0.0, 1.0)] * nvar,
                      method="highs")
        if res.status != 0:
            raise RuntimeError(f"the bound's LP did not solve: {res.message}")
        per[setting.name] = float(-res.fun)
    value = max(per.values(), default=0.0)
    return Bound(value=value + 1e-9, per_setting=per, seconds=time.perf_counter() - t0)
