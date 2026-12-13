"""Planner optimality analysis, Phase 4 steps 4.3 and 4.6: the tricky layouts.

Each family is a hand-built layout with the time limit that makes it bite
(``budget_s``, the planner's mission budget in seconds from takeoff, for the
harness's ``HarnessConfig.budget_s``). Importing this module registers every
case below in ``layouts``' tricky registry by name.

**Pentagons** (step 4.3, T3 Theorem 2 is tight). ``pentagon-k<k>``: k
pentagons of 5 devices at 0.95 of the wide reach (60 m) around centres 240 m
apart in a row. One stop at each centre reaches its 5 devices, but no device
is within 60 m of another, so the planner's placement makes 5k stops on the
wide setting: exactly 5 times the fewest. ``pentagon-near``: one pentagon
150 m east of the dock, with a 75 s limit (step 4.4): the best wide plan, one
stop near the centre, serves all 5; on its own five stops the wide setting
serves 2. ``pentagon-dock``: the same pentagon centred on the dock, with a
20 s limit: one stop 4 m from the dock reaches all 5 (a crossing point of two
reach circles), but every one of the wide setting's own five stops is 57 m
out, too far to fly there and back in 20 s, so they serve none.

**Exchange trap** (step 4.6). ``exchange-m<m>``: two single-device stops,
65 m north and south of the dock, a cluster of m devices 150 m east (8 m
across, one wide stop), and five devices beyond it that no plan within the
limit reaches (so the wide setting has 8 stops and the planner searches it
locally). The limit lets the drone fly to the cluster, serve all m and come
back with 0.5 s to spare, or serve both near stops, but no near stop goes
with the cluster. The 2-opt tour leaves the dock to a near stop, so the
trim keeps the near stops and drops the cluster. Then no move helps: an
insert of the cluster fails at every place, a drop serves less (and V falls
too, dropping one near stop saves too little time), and no move exchanges
stops. The search serves 2 where m fit: a gap of 1 - 2/m on the wide
setting, for m = 4 to 22 at these positions (``phase4 route``'s scan). From
m = 23 a near stop and m - 20 cluster devices fit, and the gap shrinks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

from experiments.planner_optimality import layouts as L
from experiments.planner_optimality.placement import pentagon, pentagons

__all__ = ["TrickyCase", "CASES", "case", "names", "exchange_trap", "WIDE_REACH_M",
           "WIDE_SEND_S", "UPLOAD_S", "SPEED_M_S"]

Point = Tuple[float, float]

#: The wide setting at the harness's defaults (60 m RF range, 1 MB): its reach,
#: one member's send time within 10 m of the stop, the upload and the speed
#: (Phase 4's physics probe; the tests check them against the runtime).
WIDE_REACH_M = 60.0
WIDE_SEND_S = 0.798
UPLOAD_S = 0.18
SPEED_M_S = 5.0


@dataclass(frozen=True)
class TrickyCase:
    """A hand-built layout and the limit it is meant for."""

    name: str
    layout: L.Layout
    budget_s: float
    note: str


def _ring(centre: Point, m: int, radius: float) -> List[Point]:
    if m == 1:
        return [centre]
    return [(centre[0] + radius * math.cos(2 * math.pi * i / m),
             centre[1] + radius * math.sin(2 * math.pi * i / m)) for i in range(m)]


def exchange_trap(m: int, *, east_m: float = 150.0, north_m: float = 65.0,
                  slack_s: float = 0.5) -> Tuple[List[Point], float]:
    """The exchange trap's positions and limit (module docstring)."""
    if m < 1:
        raise ValueError("the cluster needs a device")
    near = [(0.0, north_m), (0.0, -north_m)]
    cluster = _ring((east_m, 0.0), m, 4.0)
    b = east_m
    far = [(b + 40.0, 75.0), (b + 40.0, -75.0), (b + 100.0, 0.0), (b + 110.0, 90.0),
           (b + 110.0, -90.0)]
    budget = 2.0 * b / SPEED_M_S + m * WIDE_SEND_S + UPLOAD_S + slack_s
    return near + cluster + far, budget


def _build() -> Dict[str, TrickyCase]:
    out: Dict[str, TrickyCase] = {}

    def add(name: str, pts: List[Point], field_m: float, budget: float, note: str) -> None:
        lay = L.Layout(L.FAMILY_TRICKY, len(pts), field_m, 0, 0, pts, params={"name": name})
        out[name] = TrickyCase(name, lay, float(budget), note)

    for k in (1, 2, 3, 4):
        pts = pentagons(k, WIDE_REACH_M, spacing=4.0 * WIDE_REACH_M, origin=(150.0, 0.0))
        add(f"pentagon-k{k}", pts, 150.0 + 240.0 * k, 1e6,
            f"{5 * k} devices; the wide placement makes {5 * k} stops, {k} suffice")
    add("pentagon-near", pentagon((150.0, 0.0), WIDE_REACH_M), 300.0, 75.0,
        "one pentagon 150 m out at 75 s: the best wide plan serves 5, the wide stops 2")
    add("pentagon-dock", pentagon((0.0, 0.0), WIDE_REACH_M), 100.0, 20.0,
        "one pentagon around the dock at 20 s: the best wide plan serves 5, the wide stops 0")
    for m in (4, 6, 8, 10, 12, 14):
        pts, budget = exchange_trap(m)
        add(f"exchange-m{m}", pts, 300.0, budget,
            f"the wide local search serves 2 where {m} fit")
    return out


CASES: Dict[str, TrickyCase] = _build()

for _name, _case in CASES.items():
    if _name not in L.tricky_names():
        L.register_tricky(_name, (lambda c=_case: (c.layout.positions, c.layout.field_m)))


def case(name: str) -> TrickyCase:
    return CASES[name]


def names() -> Tuple[str, ...]:
    return tuple(CASES)
