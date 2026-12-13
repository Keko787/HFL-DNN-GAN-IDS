"""Planner optimality analysis, Phase 3 steps 3.5 and 3.6: the harness around the unchanged planner.

:func:`run_planner` builds the planner's inputs for a layout the way the mule
does (``tests/unit/test_p4_fl_scheduler_plan.py``'s ``_t2_ferry``: a
``FerryRuntime`` from a ``FerrySpec``, its ``plan_classes`` in a
``PlanSetup``, a plan-mode ``FLScheduler`` that ingests the layout's devices),
calls ``build_ferry_plan``, which runs ``plan_search`` unchanged, and records
the setting chosen, the stops, the devices served, the search used
(``exact``, ``stop_subsets`` or ``local``), the candidates scored and the
planning time. Nothing in ``hermes`` is modified or patched.

:func:`instances` turns the planner's own inputs into the simplified problem,
one instance per setting (a plan uses one setting, so the best plan is the
best of the per-setting ones). It reads them with
``experiments.analysis.o1_oracle.capture``, which recomputes them exactly as
``build_ferry_plan`` computes them: the demand, the coverage weights, S3's
deadlines, the budget's end and each class's offered stops. Times are
measured from takeoff. Each device sends the planner's session bytes, and
its send time at each site is the planner's own member dwell there
(``FerryRuntime.member_dwell_s`` at the planar distance, the mean SNR): the
setting's rate steps are built at every device-to-site distance that occurs,
so the checker's send time equals the planner's wherever a plan can stop.

Two site lists per setting (step 3.6):

* ``planner``: the stops the planner is offered on the class (S3a's).
* ``full``: those stops, the device positions, and every point where two
  devices' reach circles cross.

The simplified problem leaves out the planner's extra rules (step 1.8). The
harness keeps them off: no age cap, so no hover stops; no energy capacity
(checked); deadlines bound a stop's finish; ``coverage_rank``
lexicographic, which ranks by served importance first.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from experiments.planner_optimality.layouts import Layout
from experiments.planner_optimality.problem import Device, Instance, Plan, Setting, Stop, check_plan

__all__ = [
    "HarnessConfig", "PlannerRun", "PlannerWorld", "CaseInstances",
    "full_tour_s", "run_planner", "instances", "circle_crossings",
]

Point = Tuple[float, float]


@dataclass(frozen=True)
class HarnessConfig:
    """The planner's settings for a run.

    ``budget_s`` None takes the layout's share of :func:`full_tour_s`. The
    deadline time scale sets S3's deadlines (25 s, the T2 trial's unit, puts
    every deadline 1,500 s out, where it never binds). ``search`` passes
    ``PlanSearchParams`` fields, e.g. ``{"exact_max_devices": 0}``.
    """

    rf_range_m: float = 60.0
    reference: str = "wide"
    budget_s: Optional[float] = None
    deadline_time_scale: float = 25.0
    t_nom_s: float = 200.0
    theta_bytes: int = 52
    member_admission: str = "subset"
    coverage_rank: str = "lexicographic"
    band_class_policy: str = "search"
    search: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PlannerRun:
    """What the unchanged planner did on one layout."""

    layout: str
    n_devices: int
    budget_s: float
    band: str
    mode: str
    n_candidates: int
    wall_s: float
    served: Tuple[str, ...]
    value: float
    route: Tuple[Tuple[Point, Tuple[str, ...]], ...]
    per_class: Tuple[Mapping[str, Any], ...]

    def plan(self) -> Plan:
        return Plan(self.band, tuple(Stop(site, devs) for site, devs in self.route))

    def to_json(self) -> Dict[str, Any]:
        return {
            "layout": self.layout, "n_devices": self.n_devices, "budget_s": self.budget_s,
            "band": self.band, "mode": self.mode, "n_candidates": self.n_candidates,
            "wall_s": self.wall_s, "served": list(self.served), "value": self.value,
            "route": [[list(s), list(d)] for s, d in self.route],
            "per_class": [dict(pc) for pc in self.per_class],
        }


@dataclass(frozen=True)
class CaseInstances:
    """The simplified problem for one planner run, one instance per setting and list."""

    planner: Mapping[str, Instance]
    full: Mapping[str, Instance]
    groups: Mapping[str, Tuple[Stop, ...]]


# --------------------------------------------------------------------------- #
# The planner's world
# --------------------------------------------------------------------------- #

def _runtime(layout: Layout, config: HarnessConfig):
    from hermes.mule.ferry import FerryRuntime, FerrySpec

    spec = FerrySpec.from_config(
        rf_range_m=config.rf_range_m, seed=layout.seed, contact_band=config.reference,
        backhaul_model="seconds", backhaul_period=750.0, backhaul_regime="clean",
        payload_bytes=int(layout.size_bytes),
    )
    rt = FerryRuntime(spec, None, rf_range_m=config.rf_range_m)
    rt.set_payload(theta_bytes=int(config.theta_bytes))
    if rt.spec.flight.energy.capacity_j is not None:
        raise ValueError("the simplified problem has no energy limit; the spec sets one")
    return rt


def _tour_length(points: Sequence[Point], start: Point) -> float:
    """A short closed tour from ``start`` through ``points``: nearest neighbour, then 2-opt."""
    left = list(points)
    order = [tuple(start)]
    while left:
        here = order[-1]
        nxt = min(left, key=lambda p: (math.dist(here, p), p))
        left.remove(nxt)
        order.append(nxt)
    order.append(tuple(start))
    improved = True
    while improved:
        improved = False
        for i in range(1, len(order) - 2):
            for j in range(i + 1, len(order) - 1):
                a, b, c, d = order[i - 1], order[i], order[j], order[j + 1]
                if math.dist(a, c) + math.dist(b, d) < math.dist(a, b) + math.dist(c, d) - 1e-9:
                    order[i:j + 1] = reversed(order[i:j + 1])
                    improved = True
    return math.fsum(math.dist(a, b) for a, b in zip(order, order[1:]))


def full_tour_s(layout: Layout, config: HarnessConfig = HarnessConfig()) -> float:
    """One full tour of every device on the widest-rate setting: fly a short
    closed tour through every device's own position, send there at distance
    0, and upload. The time limit's reference (step 5.2: provisional)."""
    from hermes.types import MissionPass

    rt = _runtime(layout, config)
    cls = rt.plan_classes()[0]
    speed = cls.model.cruise_speed_m_s
    send = rt.member_dwell_s(0.0, MissionPass.COLLECT, 0.0, band=cls.name)
    upload = cls.model.ferry.upload_s()
    return _tour_length(layout.positions, (0.0, 0.0)) / speed + layout.n_devices * send + upload


@dataclass(frozen=True)
class PlannerWorld:
    """A planner run with what produced it: the scheduler, its clock at
    takeoff and the runtime whose physics priced it."""

    run: PlannerRun
    scheduler: Any
    now: float
    runtime: Any


def run_planner(layout: Layout, config: HarnessConfig = HarnessConfig()) -> PlannerWorld:
    """Run the unchanged planner on ``layout``."""
    from hermes.l1.mission_clock import MissionClock
    from hermes.scheduler import FLScheduler
    from hermes.scheduler.plan import AgeCapSpec, PlanOptions, PlanScoreParams, PlanSearchParams
    from hermes.scheduler.plan.types import PlanSetup
    from hermes.types import DeviceID, MissionSlice, MuleID
    from hermes.types.registry import DeviceRecord, SpectrumSig

    budget = float(config.budget_s) if config.budget_s is not None else (
        layout.limit_share * full_tour_s(layout, config))
    rt = _runtime(layout, config)
    options = PlanOptions(
        band_class_policy=config.band_class_policy, member_admission=config.member_admission,
        cap=AgeCapSpec(s_missions=None),
        score=PlanScoreParams(coverage_rank=config.coverage_rank),
        search=PlanSearchParams(**dict(config.search)),
    )
    setup = PlanSetup(options=options, classes=rt.plan_classes(), reference=config.reference,
                      t_ref_s=config.t_nom_s, turnaround_s=rt.spec.flight.turnaround_s)
    clock = MissionClock()
    sch = FLScheduler(
        now_fn=clock, mission_budget_s=budget, feasibility_model=rt.feasibility_model(),
        deadline_time_scale=config.deadline_time_scale, refuse_deadline_overrides=True,
        validate_flown_order=True, replan_fallback="trim", miss_priority=True,
        member_admission=config.member_admission, plan_mode="ferry", plan=setup,
    )
    ids = tuple(DeviceID(d) for d in layout.device_ids())
    records = [DeviceRecord(device_id=d, last_known_position=(x, y, 0.0),
                            spectrum_sig=SpectrumSig(bands=(0,), last_good_snr_per_band=(20.0,)))
               for d, (x, y) in zip(ids, layout.positions)]
    sch.ingest_slice(MissionSlice(mule_id=MuleID("planner-optimality"), device_ids=ids, issued_round=0,
                                  issued_at=clock()), registry_records=records)
    sch.start_mission()
    sch.set_mission_round(1)
    now = clock()
    t0 = time.perf_counter()
    sch.build_ferry_plan()
    wall = time.perf_counter() - t0
    commit = sch.last_plan
    served = tuple(str(d) for wp in commit.queue for d in wp.devices)
    run = PlannerRun(
        layout=layout.name, n_devices=layout.n_devices, budget_s=budget, band=commit.band,
        mode=commit.search_mode, n_candidates=int(commit.n_candidates), wall_s=wall,
        served=served, value=math.fsum(float(commit.weights[d]) for wp in commit.queue
                                       for d in wp.devices),
        route=tuple(((float(wp.position[0]), float(wp.position[1])),
                     tuple(str(d) for d in wp.devices)) for wp in commit.queue),
        per_class=tuple(dict(pc) for pc in commit.per_class),
    )
    return PlannerWorld(run=run, scheduler=sch, now=now, runtime=rt)


# --------------------------------------------------------------------------- #
# The simplified problem from the planner's inputs
# --------------------------------------------------------------------------- #

def circle_crossings(points: Sequence[Point], r: float) -> List[Point]:
    """Every point where two of the circles of radius ``r`` around ``points`` cross."""
    out = []
    for i, a in enumerate(points):
        for b in points[i + 1:]:
            d = math.dist(a, b)
            if d == 0.0 or d > 2 * r:
                continue
            mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
            h = math.sqrt(max(0.0, r * r - (d / 2) ** 2))
            ux, uy = (b[1] - a[1]) / d, -(b[0] - a[0]) / d
            out.append((mx + h * ux, my + h * uy))
            if h > 0.0:
                out.append((mx - h * ux, my - h * uy))
    return out


def _setting(rt, cls, size_bytes: float, distances: Sequence[float]) -> Setting:
    """``cls`` as a simplified setting whose send time equals the planner's
    member dwell at every distance given (and at the reach)."""
    from hermes.types import MissionPass

    reach = float(cls.radius_m)
    ds = sorted({float(d) for d in distances if d <= reach + 1e-9})
    ds = [d for d in ds if d < reach] + [reach]
    steps, last_rate = [], math.inf
    for d in ds:
        dwell = rt.member_dwell_s(d, MissionPass.COLLECT, 0.0, band=cls.name)
        if dwell is None:
            raise ValueError(f"{cls.name}: no rate at {d} m inside the reach of {reach} m")
        rate = min(last_rate, size_bytes / dwell)
        d = max(d, 1e-6)
        # The rate moves in the radio's few steps: a run of equal rates is one
        # step out to its last distance, which keeps every send time and keeps
        # the step list short (rate_at reads it in order).
        # (Two distances at most 1e-6 share one clamped step: the later rate,
        # as before.)
        if steps and (steps[-1][1] == rate or steps[-1][0] == d):
            steps[-1] = (d, rate)
        else:
            steps.append((d, rate))
        last_rate = rate
    return Setting(cls.name, reach, tuple(steps))


def instances(world: PlannerWorld, *, full: bool = True) -> CaseInstances:
    """The simplified problem on the planner's own inputs (steps 3.5 and 3.6)."""
    from experiments.analysis.o1_oracle import capture
    from hermes.types import MissionPass

    now, rt = world.now, world.runtime
    inp = capture(world.scheduler, now=now)
    size = float(rt.session_bytes(MissionPass.COLLECT))
    devices = []
    for d in inp.demand:
        x, y = inp.positions[d][:2]
        dl = inp.deadlines[d] - now
        devices.append(Device(str(d), (float(x), float(y)), weight=float(inp.weights[d]),
                              deadline_s=max(0.0, dl)))
    limit = math.inf if inp.budget_end is None else inp.budget_end - now
    planner: Dict[str, Instance] = {}
    fulls: Dict[str, Instance] = {}
    groups: Dict[str, Tuple[Stop, ...]] = {}
    for cls in inp.classes:
        phys = cls.model.ferry
        devs = tuple(Device(d.id, d.position, d.weight, d.deadline_s, size) for d in devices)
        offered = tuple(Stop((float(wp.position[0]), float(wp.position[1])),
                             tuple(str(m) for m in wp.devices)) for wp in inp.offered[cls.name])
        groups[cls.name] = offered
        lists = {"planner": [s.site for s in offered]}
        if full:
            pos = [d.position for d in devs]
            lists["full"] = list(dict.fromkeys(
                lists["planner"] + pos + circle_crossings(pos, float(cls.radius_m))))
        for name, sites in lists.items():
            dists = [math.dist(p, d.position) for p in sites for d in devs]
            setting = _setting(rt, cls, size, dists)
            inst = Instance(devices=devs, settings=(setting,), dock=tuple(phys.dock[:2]),
                            speed_m_s=float(cls.model.cruise_speed_m_s), time_limit_s=limit,
                            upload_s=float(phys.upload_s()), sites=tuple(sites))
            (planner if name == "planner" else fulls)[cls.name] = inst
    return CaseInstances(planner=planner, full=fulls, groups=groups)
