"""Planner optimality analysis, Phase 4 steps 4.1 to 4.3: the planner's stop placement and its limit.

**The rule (step 4.1).** ``hermes.scheduler.stages.s3a_cluster.cluster_by_rf_range``
places a setting's stops, at the setting's reach r:

1. take the device not yet grouped that comes first in the priority order
   (delivery priority, then bucket, then the earliest deadline; ties keep the
   order the devices were given in): the *anchor*;
2. its group is every device not yet grouped within r of the anchor
   (distance at most r), the anchor included;
3. the stop is the group's centroid if every member is within r of it, else
   the anchor's own position (which reaches every member by step 2);
4. repeat until every device is in a group.

:func:`s3a_groups` runs that function itself, unchanged, on a list of points.

**The limit (step 4.2).** Every anchor is more than r from every earlier
anchor: a device within r of an earlier anchor joined that anchor's group. A
disc of radius r holds at most 5 points that are pairwise more than r apart.
Every anchor lies in some disc of a smallest cover, so the rule makes at most
5 times the fewest stops possible (T3, Theorem 2, in
``DeveloperDocs/planner_optimality/proofs/t3_t4.tex``).

**The fewest stops** (:func:`min_stops`). A disc of radius r that covers two or
more points can be moved, keeping them covered, until two of them lie on its
edge; one that covers one point can be centred on it. So some smallest cover
has every centre at a device or at a point where two devices' reach circles
cross: the full site list of step 1.5. :func:`min_stops` solves the set cover
over those candidates exactly, as an integer program (SciPy's ``milp``).

**The bad case (step 4.3).** :func:`pentagon` puts 5 devices on a regular
pentagon of circumradius r(1 - delta) around a centre: one stop at the centre
reaches all 5, but the sides are 2r(1 - delta) sin 36 deg > r for delta < 0.149,
so each device is its own anchor and the rule makes 5 stops, whatever the
priority order. k pentagons far apart make 5k stops against k.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from experiments.planner_optimality.harness import circle_crossings

__all__ = [
    "Group", "s3a_groups", "anchors", "candidate_centres", "min_stops", "MinCover",
    "pentagon", "pentagons", "PENTAGON_DELTA", "max_spread_points",
]

Point = Tuple[float, float]

#: The pentagon's shrink: the devices sit at r(1 - delta) from the centre, so
#: the centre reaches them with room for rounding, and the sides
#: (2r(1 - delta) sin 36 deg = 1.117 r at 0.05) stay above r.
PENTAGON_DELTA = 0.05

#: Coverage tolerance, relative to the reach: a circle crossing is exactly r
#: from its two devices, up to rounding.
_REL_TOL = 1e-9


@dataclass(frozen=True)
class Group:
    """One stop the rule places: its site, its members (indices into the
    points given, the anchor first) and whether the site is the centroid."""

    site: Point
    members: Tuple[int, ...]
    at_centroid: bool

    @property
    def anchor(self) -> int:
        return self.members[0]


def s3a_groups(points: Sequence[Point], r: float,
               order: Optional[Sequence[int]] = None) -> List[Group]:
    """The planner's own placement (``cluster_by_rf_range``, unchanged) on ``points``.

    Every device gets the same bucket, priority and deadline, so the anchors
    are taken in ``order`` (default: the order of ``points``), as the
    function's stable sort keeps ties.
    """
    from hermes.scheduler.stages.s3a_cluster import cluster_by_rf_range
    from hermes.types import Bucket, DeviceID
    from hermes.types.scheduler import DeviceSchedulerState

    idx = list(range(len(points))) if order is None else [int(i) for i in order]
    if sorted(idx) != list(range(len(points))):
        raise ValueError("order must list every point once")
    ids = {i: DeviceID(f"p{i:04d}") for i in idx}
    back = {v: k for k, v in ids.items()}
    states = {ids[i]: DeviceSchedulerState(device_id=ids[i], bucket=Bucket.NEW,
                                           last_known_position=(float(points[i][0]),
                                                                float(points[i][1]), 0.0))
              for i in idx}
    out = []
    for wp in cluster_by_rf_range([ids[i] for i in idx], states, {}, float(r)):
        members = tuple(back[d] for d in wp.devices)
        site = (float(wp.position[0]), float(wp.position[1]))
        cx = math.fsum(float(points[m][0]) for m in members) / len(members)
        cy = math.fsum(float(points[m][1]) for m in members) / len(members)
        at_centroid = math.dist(site, (cx, cy)) <= 1e-9 * max(1.0, float(r))
        out.append(Group(site, members, at_centroid))
    return out


def anchors(groups: Sequence[Group]) -> Tuple[int, ...]:
    return tuple(g.anchor for g in groups)


def candidate_centres(points: Sequence[Point], r: float) -> List[Point]:
    """The device positions and every point where two reach circles cross."""
    pts = [(float(x), float(y)) for x, y in points]
    return list(dict.fromkeys(pts + circle_crossings(pts, float(r))))


@dataclass(frozen=True)
class MinCover:
    """A smallest set of stops of reach r that reaches every point."""

    count: int
    centres: Tuple[Point, ...]


def min_stops(points: Sequence[Point], r: float) -> MinCover:
    """The fewest stops of reach ``r`` (sites anywhere) that reach every point.

    Exact: some smallest cover has its centres among :func:`candidate_centres`
    (module docstring), and the set cover over them is solved as an integer
    program.
    """
    from scipy.optimize import Bounds, LinearConstraint, milp

    pts = [(float(x), float(y)) for x, y in points]
    if not pts:
        return MinCover(0, ())
    cands = candidate_centres(pts, r)
    tol = _REL_TOL * max(1.0, float(r))
    a = np.array([[1.0 if math.dist(c, p) <= r + tol else 0.0 for c in cands] for p in pts])
    if not (a.sum(axis=1) > 0).all():  # pragma: no cover - every point covers itself
        raise AssertionError("a point no candidate reaches")
    res = milp(c=np.ones(len(cands)), constraints=LinearConstraint(a, lb=1.0, ub=np.inf),
               integrality=np.ones(len(cands)), bounds=Bounds(0, 1))
    if not res.success:  # pragma: no cover
        raise RuntimeError(f"set cover failed: {res.message}")
    chosen = tuple(c for c, x in zip(cands, res.x) if x > 0.5)
    return MinCover(len(chosen), chosen)


def pentagon(centre: Point, r: float, *, delta: float = PENTAGON_DELTA,
             phase: float = 0.0) -> List[Point]:
    """5 points on a regular pentagon of circumradius r(1 - delta) around ``centre``."""
    if not 0.0 < delta < 1.0 - 1.0 / (2.0 * math.sin(math.pi / 5.0)):
        raise ValueError(f"delta must be in (0, {1 - 1 / (2 * math.sin(math.pi / 5)):.4f}), "
                         f"so the sides stay above r, got {delta!r}")
    rad = r * (1.0 - delta)
    return [(centre[0] + rad * math.cos(phase + 2 * math.pi * k / 5),
             centre[1] + rad * math.sin(phase + 2 * math.pi * k / 5)) for k in range(5)]


def pentagons(k: int, r: float, *, spacing: Optional[float] = None,
              delta: float = PENTAGON_DELTA, origin: Point = (0.0, 0.0)) -> List[Point]:
    """``k`` pentagons in a row, centres ``spacing`` apart (default 4r, so no
    device of one is within r of another's): 5k devices, k stops suffice."""
    gap = 4.0 * r if spacing is None else float(spacing)
    if gap <= 2.0 * r * (1.0 - delta) + r:
        raise ValueError("pentagons closer than that interact")
    out: List[Point] = []
    for i in range(int(k)):
        out.extend(pentagon((origin[0] + i * gap, origin[1]), r, delta=delta))
    return out


def max_spread_points(r: float, n: int) -> float:
    """The smallest pairwise distance of ``n`` points on a circle of radius r
    (the regular polygon's side): above r exactly when n <= 5."""
    return 2.0 * r * math.sin(math.pi / n)
