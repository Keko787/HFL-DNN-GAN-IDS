"""FerrySim's cells and seed streams (FeRRy Phase 5, unit U8a).

**The cells** (the user's decision 3 (a); critic A1, A9 and C3). The pair score
matters only where it has real choices: at Exp 5's defaults (the clean contact
channel and the measured 18.8 KB model) FX flies exactly as F
(Experiment_4_Run_Guide.md section 2.7), and with 6 devices a collection flight
makes one stop in 66 to 72 of 72 flights (the Phase 5 design, finding 1), so
looking ahead cannot matter there. Each cell therefore pre-registers its
contact regime and its payload (critic A9), and the cells are:

* the **control** at N = 6, Exp 5's size, with the jittery contact channel at
  1 MB: declared as the cell where looking ahead cannot matter (critic A1);
  Study 5.5 is not read on it. Its budgets are Phase 4's priors, the knee
  90 s and the stress budget 45 s (the Phase 5 design D-G (a);
  HERMES_Configuration_Reference.md section 18.7), until the Phase 3/4 pilots
  measure them;
* the **decision-rich** cell at N = 12, jittery, 1 MB, with 2 to 5 Pass-1
  stops per flight, where Studies 5.5 and 5.6 are read. Its knee and stress
  budget need a pilot (critic B6), so the stand-in budgets 120 s and 180 s
  are flown until one measures them (decision 3);
* the **negative control**: the clean contact channel at 1 MB and N = 12, the
  same budgets (critic C3: at the measured payload the slot would be vacuous,
  so that control could not fail).

The budgets each size flies, their caps and Study 5.6's lags are in the
re-pin block below (:data:`BUDGETS_S`, :data:`CAP_S`, :data:`STUDY_5_6_LAGS_S`).
Once the stack's pilots measure the N = 6 and N = 12 knee and stress budgets,
``scripts/exp5/repin.py`` moves them there: the cells, their names (which carry
the budget), the caps, the lags and Study 5.6's periods, and the families'
hashes move together.

The cap S of every cell is the S* tool's at the cell's two budgets
(``experiments.analysis.age_cap_s_star``; the user's decision 1 of Phase 4:
F's S* on 90 % of 30 layouts at every budget given, never below 2), run at
planning level during the build (the Phase 5 spec, "What needs your
go-ahead", item 5):

    --N 6  --budgets 90 45   --contact-band wide --payload-bytes 1000000
      --regime jittery --ferry-physics '{"contact_regime": "jittery"}'   -> S = 2
    --N 12 --budgets 120 180 (same flags, contact regime jittery or clean) -> S = 2

(``python -m experiments.analysis.age_cap_s_star ... --families F``; a test
re-runs it.) The rest of a cell is Phase 4's pilot configuration
(Experiment_4_Run_Guide.md section 2.7, as UG5's trials fly it,
``tests/golden/_build_p4_plan.py``): the simulated clock, wide as the
reference class, realism, the T_nom deadline unit, ``replan`` with the
``trim`` fallback (the pair slot needs ``replan``: orchestrator resolution
R3), ``agg:cutoff``, the channel reliability source, 4 missions. The cell's
network regime is ``jittery`` in every cell, so only the contact regime
differs between the families.

**One score per contact regime** (decision 3): :data:`FAMILIES` groups the
cells a score practises over, both sizes and both budgets of the jittery
regime, and both budgets of the clean control.

**Study 5.6's cells** (the user's decision 6 (a); critic A3; the
orchestrator's resolution R22): the decision-rich cell at each stand-in budget,
but for its name and its contact channel's interference period P_c, set to 4 x
and 2 x the lag between decisions, so that the lag is a quarter (``-q``) or a
half (``-h``) of the period; the clean N = 12 cells are their control. The lag
is A3's, from one Pass-1 arrival to the next in the same sortie
(:func:`arrival_lags`), not the leg: FX's median on the validation stream of
the matching Study 5.5 cell at the default P_c, pooled over the lags of its
first 200 episodes and rounded to the nearest second (:data:`STUDY_5_6_LAGS_S`;
``evaluate.fx_lag_median`` measures it); the cells are re-pinned with the
budgets after the N = 12 pilot, on the same sample and statistic. They stay
out of :data:`CELLS` (decision 3's cells, the headroom report's default) and
out of the families ``jittery`` and ``clean``, whose cells and hashes are
unchanged. The family ``jittery56`` is the jittery cells and these four, for a
jittery score that practises at Study 5.6's periods too; whether it does is the
user's choice at the campaign, made before the 5.5 sweep, since a manifest
records its family's hash (R22). Study 5.5 is read on its own two cells
(:data:`STUDY_5_5_CELLS`), whichever family trained the score.

**The scale family** (the build plan's Exp 5 addendum, Study 5.11 (c):
FerrySim beyond the stack). The jittery decision-rich cell at N = 24, 48 and
96, one mule, on a field that grows with N at N = 6's density (half-width
``100 * sqrt(N / 6)`` m: 200, 282.8 and 400 m;
``experiments.exp4.topology_builder.grown_field_radius_m``), since the
realism field's fixed 100 m would raise the density with N. Each size flies
two stand-in budgets until its budget pilot (``python -m experiments.ferrysim
pilot``) measures the knee: the binding edge, the largest budget on a 10 s grid
at which F's S* on 90 % of the S* tool's 30 layouts is still 2 (one mission
can no longer serve every servable device on more than a tenth of them), and
1.5 times it. The rule reproduces the N = 12 stand-ins exactly (edge 120 s,
and 180 s); at N = 6 its edge is 80 s, beside the priors 45 and 90 s. Found by
bisection with the S* tool at planning level (``--families F --field-ref-n 6``
with the cells' flags), on 2 Oct 2026:

    N = 24, field 200.0 m:  edge  350 s, 1.5 x edge  525 s   -> S = 2
    N = 48, field 282.8 m:  edge  680 s, 1.5 x edge 1020 s   -> S = 2
    N = 96, field 400.0 m:  edge 1330 s, 1.5 x edge 1995 s   -> S = 2

(S* on 90 % of layouts is 2 at the edge and 1 at 1.5 x, so S takes decision
1's floor, 2, as everywhere.) These cells stay out of :data:`CELLS` and out of
every other family, whose cells and hashes are unchanged: the cell's field
(``field_radius_m``) is left out of a cell's JSON when it is the driver's
default (None), as every other cell's is. The learned score trains at N = 6
and 12, so a score flown here is out of practice (its /N features shift), a
declared test.

**The DDIL families** (build B10 of the DDIL unified plan, its FQ track;
``docs/hermes/ferry/FeRRy_DDIL_Unified_Plan.md``). A cell may carry the honest
DDIL channel of build D1 (``hermes/l1/channel_model.py``, ``hermes/mule/ferry.py``):
the channel's interference amplitude and burst process (:data:`DDIL_CHANNEL_FIELDS`,
which vary by cell) and step 1's switches (:data:`DDIL_SWITCH_FIELDS`: the
session model, the re-poll, shared interference and the causal estimate,
which a run's cells share; ``train.TrainSpec`` refuses a mix). Each is a
``ferry_physics`` key (``experiments.exp4.driver.FERRY_PHYSICS_FIELDS``), set in
:meth:`FerryCell.driver_settings` when given and left out of the cell's JSON
at None, as ``field_radius_m`` is, so every family above hashes as it did.
Two families use them:

* ``jittery56-s1`` (FQ-s1's): ``jittery56``'s cells on step 1's physics at
  its primary settings (:data:`STEP1_SWITCHES`), the physics change alone;
* ``ddil`` (FQ-d's): N = 6 and N = 12 at their knees, step 1's switches on
  and shared interference throughout (the bands are nested, decision 9): the
  default channel, 11 and 17 dB (step 1's amplitudes), and the burst process
  at 10% and 40% of the time, 17 dB deep, 6.7 s on average (decision 11).
  The jammed cells (a narrow-band jam window, a wideband jam at finite power)
  join it with build D8, which brings the band outage; until then the family
  holds no jam, and its hash moves when they join. The lossier path-loss
  exponent (n = 2.7) stays out, so step 9's n = 2.7 cell tests the learned
  arm outside what it trained on.

**The seed streams** (the spec, other choices 8; critic B14). A FerrySim
episode is one trial of a cell, and its trial seed (the driver's
``Cell.seed``: the layout, the availability, the channel's phases and every
keyed draw) comes from one of three streams: ``ferrysim-train-<seed>`` for
training run ``<seed>``, ``ferrysim-val`` for validation (the headroom report
and ε use it) and ``ferrysim-heldout`` for Study 5.5's held-out judgement,
shared by every checkpoint and reference (common random numbers). They are
disjoint by construction: a trial seed is 32 bits, as the runner's are
(``experiments/runner/grid.py``), its top two bits name its stream kind
(:data:`STREAM_TAGS`) and the other 30 are a SHA-256 of the stream, the cell and
the episode index; within a stream a repeated seed is skipped, so a stream's
episodes are distinct. :func:`check_disjoint` checks any set of seeds against
their streams. A seed is a pure function of its stream, cell and index, so a
stream never moves when another is extended.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

from experiments.runner import Cell

#: Every cell's payload per direction (bytes): 1 MB, declared (decision 3).
PAYLOAD_BYTES = 1_000_000
#: Missions per episode: one trial of four missions (the Phase 5 design D-G).
N_MISSIONS = 4
#: The RF range (m), the grid's default and wide's planar range.
RF_RANGE_M = 60.0
#: The cells' network (backhaul) regime: the same in every cell, so the
#: families differ in their contact channel only (critic A9).
NETWORK_REGIME = "jittery"

ROLE_CONTROL = "control"
ROLE_DECISION_RICH = "decision-rich"
ROLE_NEGATIVE_CONTROL = "negative-control"
ROLES: Tuple[str, ...] = (ROLE_CONTROL, ROLE_DECISION_RICH, ROLE_NEGATIVE_CONTROL)

#: Where a cell's budget comes from: Phase 4's priors at N = 6, the stand-in
#: budgets at N = 12 until a pilot measures that cell's knee (critic B6), and
#: after the re-pin the stack's measured knee and stress budgets.
BUDGET_KNEE_PRIOR = "knee-prior"
BUDGET_STRESS_PRIOR = "stress-prior"
BUDGET_STAND_IN = "stand-in"
BUDGET_KNEE = "knee"
BUDGET_STRESS = "stress"

FAMILY_JITTERY = "jittery"
FAMILY_CLEAN = "clean"
#: The jittery regime's second family: its cells and Study 5.6's (resolution R22).
FAMILY_JITTERY_56 = "jittery56"
#: Study 5.11 (c)'s cells at N = 24, 48 and 96 on a growing field (the Exp 5
#: addendum): :data:`SCALE_CELLS`.
FAMILY_SCALE = "scale"
#: The reference size whose density the scale family keeps (N = 6 in the
#: realism field's 100 m).
SCALE_REF_N = 6
#: The DDIL families (build B10; the module docstring): FQ-s1's, ``jittery56``'s
#: cells on step 1's physics, and FQ-d's, the DDIL channels at the knees.
FAMILY_JITTERY_56_S1 = "jittery56-s1"
FAMILY_DDIL = "ddil"

#: A cell's DDIL channel (build D1), which varies by cell: the interference
#: amplitude (dB) and the Gilbert-Elliott burst process (share of time, mean
#: length s, depth dB). Each is a ``ferry_physics`` key.
DDIL_CHANNEL_FIELDS: Tuple[str, ...] = (
    "interference_amp_db", "burst_duty", "burst_mean_s", "burst_depth_db")
#: Step 1's switches (build D1), which a run's cells share: the session model's
#: timeout and resumable transfers, the re-poll, the class whose interference
#: every class takes, and the causal channel estimate. Each is a ``ferry_physics`` key.
DDIL_SWITCH_FIELDS: Tuple[str, ...] = (
    "session_t_out_s", "session_resumable", "contact_repoll", "interference_shared",
    "channel_estimate")
DDIL_FIELDS: Tuple[str, ...] = DDIL_CHANNEL_FIELDS + DDIL_SWITCH_FIELDS
#: Step 1's primary settings (decisions 2 and 9; the ``DDIL1`` probe's every-switch
#: cells, ``scripts/exp5/loss_probes.py``): ``t_out`` 10 s, not resumable, the
#: re-poll on, every class on narrow's interference, and the causal estimate.
STEP1_SWITCHES: Dict[str, Any] = {
    "session_t_out_s": 10.0, "contact_repoll": True, "interference_shared": "narrow",
    "channel_estimate": "causal"}
#: Step 1's amplitudes beside the default channel's (dB), and its burst process:
#: 17 dB deep, 6.7 s on average (step 0's below-floor stretches; decision 11).
DDIL_AMPS_DB: Tuple[float, ...] = (11.0, 17.0)
DDIL_BURST_DUTIES: Tuple[float, ...] = (0.1, 0.4)
DDIL_BURST_MEAN_S = 6.7
DDIL_BURST_DEPTH_DB = 17.0


@dataclasses.dataclass(frozen=True)
class FerryCell:
    """One FerrySim cell: the trial a FerrySim episode runs, but for its seed.

    ``family`` is the contact regime the cell's score practises in (one score
    per regime; Study 5.6's cells are the jittery regime's, whichever of its
    families the score practises over), ``role`` what the cell is for
    (:data:`ROLES`), ``cap_s`` the S* tool's S at the family's budgets for this
    size. :meth:`driver_settings` and :meth:`cell` give exactly what
    ``Exp4Driver(**settings).run_trial(cell)`` takes, the arm's own
    configuration aside (the arm is the episode's). ``interference_period_s``
    sets the contact channel's interference period P_c (None: the regime's own,
    60 s; ``CONTACT_REGIMES`` in ``hermes/l1/channel_model.py``), for Study
    5.6's cells (decision 6 (a); :data:`STUDY_5_6_CELLS`). ``field_radius_m``
    sets the realism field's half-width (None: the driver's 100 m), for the
    scale family (:data:`SCALE_CELLS`); at None it is left out of
    :meth:`to_json`, so the other cells' JSON, and their families' hashes,
    are unchanged. The DDIL fields (:data:`DDIL_FIELDS`, build B10) set build
    D1's channel and step 1's switches, and are left out of :meth:`to_json`
    at None in the same way.
    """

    name: str
    family: str
    role: str
    n_devices: int
    budget_s: float
    budget_role: str
    cap_s: int
    contact_regime: str
    n_missions: int = N_MISSIONS
    payload_bytes: int = PAYLOAD_BYTES
    rf_range_m: float = RF_RANGE_M
    network_regime: str = NETWORK_REGIME
    interference_period_s: Optional[float] = None
    field_radius_m: Optional[float] = None
    # DDIL build B10: build D1's channel (DDIL_CHANNEL_FIELDS) and step 1's
    # switches (DDIL_SWITCH_FIELDS); None leaves each at the recorded physics.
    interference_amp_db: Optional[float] = None
    burst_duty: Optional[float] = None
    burst_mean_s: Optional[float] = None
    burst_depth_db: Optional[float] = None
    session_t_out_s: Optional[float] = None
    session_resumable: Optional[bool] = None
    contact_repoll: Optional[bool] = None
    interference_shared: Optional[str] = None
    channel_estimate: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name or "|" in self.name:
            raise ValueError(f"a cell's name is a non-empty string without '|', got {self.name!r}")
        if self.role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}, got {self.role!r}")
        for field_name in ("n_devices", "cap_s", "n_missions", "payload_bytes"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{field_name} must be an int >= 1, got {value!r}")
        if not float(self.budget_s) > 0.0:
            raise ValueError(f"budget_s must be > 0, got {self.budget_s!r}")
        period = self.interference_period_s
        if period is not None and not (isinstance(period, (int, float))
                                       and not isinstance(period, bool) and period > 0.0):
            raise ValueError(f"interference_period_s must be > 0 or None, got {period!r}")
        field_m = self.field_radius_m
        if field_m is not None and not (isinstance(field_m, (int, float))
                                        and not isinstance(field_m, bool) and field_m > 0.0):
            raise ValueError(f"field_radius_m must be > 0 or None, got {field_m!r}")
        self._check_ddil()

    def _check_ddil(self) -> None:
        """The DDIL fields' types and ranges; the mule's ``FerrySpec`` checks the
        rest (which class may be shared, which estimate) when the trial builds it."""
        def number(name: str, *, low: float = 0.0, high: Optional[float] = None,
                   zero_ok: bool = False) -> None:
            value = getattr(self, name)
            if value is None:
                return
            ok = (isinstance(value, (int, float)) and not isinstance(value, bool)
                  and (value >= low if zero_ok else value > low)
                  and (high is None or value < high))
            if not ok:
                span = f"in ({low:g}, {high:g})" if high is not None else (
                    f">= {low:g}" if zero_ok else f"> {low:g}")
                raise ValueError(f"{name} must be {span} or None, got {value!r}")

        number("interference_amp_db", zero_ok=True)
        number("burst_duty", high=1.0)
        number("burst_mean_s")
        number("burst_depth_db")
        number("session_t_out_s")
        bursts = [getattr(self, f) is None for f in ("burst_duty", "burst_mean_s",
                                                     "burst_depth_db")]
        if len(set(bursts)) != 1:
            raise ValueError("burst_duty, burst_mean_s and burst_depth_db are set together "
                             "or not at all (build D1's burst process)")
        for name in ("session_resumable", "contact_repoll"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, bool):
                raise ValueError(f"{name} must be a bool or None, got {value!r}")
        for name in ("interference_shared", "channel_estimate"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(f"{name} must be a non-empty string or None, got {value!r}")
        if self.session_resumable and self.session_t_out_s is None:
            raise ValueError("session_resumable needs session_t_out_s: a resumable transfer "
                             "is the session model's (build D1)")

    def ddil_switches(self) -> Dict[str, Any]:
        """Step 1's switches this cell sets (:data:`DDIL_SWITCH_FIELDS`), None left out."""
        return {f: getattr(self, f) for f in DDIL_SWITCH_FIELDS if getattr(self, f) is not None}

    def driver_settings(self) -> Dict[str, Any]:
        """The ``Exp4Driver`` settings of this cell's trials (Phase 4's pilot flags).

        As UG5's ``PLAN_PILOT`` (``tests/golden/_build_p4_plan.py``) with this
        cell's budget, cap and contact regime (and its interference period and
        field, when set).
        """
        physics: Dict[str, Any] = {"contact_regime": str(self.contact_regime)}
        if self.interference_period_s is not None:
            physics["interference_period_s"] = float(self.interference_period_s)
        for name in DDIL_FIELDS:              # build B10: D1's channel and switches
            value = getattr(self, name)
            if value is not None:
                physics[name] = float(value) if isinstance(value, (int, float)) and \
                    not isinstance(value, bool) else value
        settings = dict(
            mission_clock="sim", realism=True, contact_band="wide",
            deadline_time_scale="t_nom", in_flight_response="replan",
            replan_fallback="trim", aggregation="agg:cutoff",
            contact_reliability_source="channel", payload_bytes=int(self.payload_bytes),
            mission_budget_s=float(self.budget_s), age_cap_missions=int(self.cap_s),
            ferry_physics=physics,
        )
        if self.field_radius_m is not None:
            settings["h1_field_radius_m"] = float(self.field_radius_m)
        return settings

    def cell_params(self) -> Dict[str, Any]:
        """The runner's grid axes of this cell (``Cell.params``)."""
        return {"N": int(self.n_devices), "rrf": float(self.rf_range_m),
                "n_missions": int(self.n_missions), "regime": str(self.network_regime)}

    @property
    def cell_id(self) -> str:
        """The runner's cell id of these axes (``key=value|...``, sorted), so a
        kept trace's directory parses as the trace scorer expects."""
        p = self.cell_params()
        return "|".join(f"{k}={p[k]}" for k in sorted(p))

    def cell(self, arm: str, seed: int, trial_index: int = 0) -> Cell:
        """The driver's ``Cell`` of one episode of this cell, flown by ``arm``."""
        return Cell(cell_id=self.cell_id, arm=str(arm), trial_index=int(trial_index),
                    seed=int(seed), params=self.cell_params())

    def to_json(self) -> Dict[str, Any]:
        out = dataclasses.asdict(self)
        if out["field_radius_m"] is None:
            # The driver's field: left out, so a cell from before the scale
            # family hashes as it did.
            del out["field_radius_m"]
        for name in DDIL_FIELDS:
            if out[name] is None:
                # The recorded physics: left out, so a cell from before the
                # DDIL families (build B10) hashes as it did.
                del out[name]
        return out


# --------------------------------------------------------------------------- #
# The re-pin block: what moves when the stack's pilots measure the budgets (the
# run guide's "The re-pin"; go-ahead item 5; R29). scripts/exp5/repin.py
# rewrites it, between the markers, and every cell below is built from it, so
# the cells, their names (which carry the budget), the caps, Study 5.6's lags
# and periods and the families' hashes move together.
# --------------------------------------------------------------------------- #
# >>> re-pin block
#: The (stress, knee) budgets (s) of each size's cells, and where each comes from
#: (BUDGET_*): the stack's knee and stress pilots (params.toml [pilot_outputs]),
#: re-pinned 2026-10-05 by scripts/exp5/repin.py.
BUDGETS_S: Dict[int, Tuple[float, float]] = {6: (75.0, 150.0), 12: (90.0, 180.0)}
BUDGET_ROLES: Dict[int, Tuple[str, str]] = {
    6: (BUDGET_STRESS, BUDGET_KNEE), 12: (BUDGET_STRESS, BUDGET_KNEE)}
#: The cap S per (size, contact regime): the S* tool's S at the size's two
#: budgets, never below 2 (module docstring).
CAP_S: Dict[Tuple[int, str], int] = {(6, "jittery"): 2, (12, "jittery"): 2, (12, "clean"): 2}
#: Study 5.6's lags (s), A3's from one Pass-1 arrival to the next in the same
#: sortie (:func:`arrival_lags`), by the Study 5.5 cell they were measured on
#: (decision 6 (a); critic A3's rule; resolution R22): FX's median over the
#: first 200 episodes of that cell's validation stream (``ferrysim-val``) at the
#: default P_c of 60 s, pooled over every lag of the sample, rounded to the
#: nearest second; ``experiments.ferrysim.evaluate.fx_lag_median(cell)``
#: measures it, and a slow test measures it again. The integers are a
#: pre-registration convention fixed by this sample and statistic, not a
#: measurement to the second. Measured 2026-10-05: jit-n12-90: 26.94 s over 672 lags (IQR 22.1 to 34.4 s); jit-n12-180: 34.11 s over 397 lags (IQR 26.6 to 47.6 s).
STUDY_5_6_LAGS_S: Dict[str, int] = {"jit-n12-90": 27, "jit-n12-180": 34}
# <<< re-pin block


def cell_label(prefix: str, n_devices: int, budget_s: float) -> str:
    """A cell's name: its contact family's prefix, its size and its budget."""
    return f"{prefix}-n{n_devices}-{float(budget_s):g}"


def _size_cells(prefix: str, family: str, role: str, n: int, regime: str
                ) -> Tuple[FerryCell, ...]:
    return tuple(FerryCell(cell_label(prefix, n, budget), family, role, n, float(budget),
                           budget_role, CAP_S[(n, regime)], regime)
                 for budget, budget_role in zip(BUDGETS_S[n], BUDGET_ROLES[n]))


#: The cells (decision 3 (a)), each size's stress budget first: the control at
#: N = 6, the decision-rich cells at N = 12 and their clean negative control.
CELLS: Tuple[FerryCell, ...] = (
    _size_cells("jit", FAMILY_JITTERY, ROLE_CONTROL, 6, "jittery")
    + _size_cells("jit", FAMILY_JITTERY, ROLE_DECISION_RICH, 12, "jittery")
    + _size_cells("cln", FAMILY_CLEAN, ROLE_NEGATIVE_CONTROL, 12, "clean"))

#: The Study 5.5 cells' names (decision 5: N = 12, the jittery regime), stress
#: budget first.
_N12_STRESS, _N12_KNEE = (cell_label("jit", 12, b) for b in BUDGETS_S[12])

#: Study 5.6's interference periods P_c (s): the quarter cells fly 4 x the lag
#: (lag / P_c = 0.25), the half cells 2 x (0.5), at each N = 12 budget. The half
#: cells follow the rule too, though their periods lie near the default 60 s.
P_C_QUARTER_STRESS_S = 4 * STUDY_5_6_LAGS_S[_N12_STRESS]
P_C_HALF_STRESS_S = 2 * STUDY_5_6_LAGS_S[_N12_STRESS]
P_C_QUARTER_KNEE_S = 4 * STUDY_5_6_LAGS_S[_N12_KNEE]
P_C_HALF_KNEE_S = 2 * STUDY_5_6_LAGS_S[_N12_KNEE]

_BY_NAME_5_5 = {c.name: c for c in CELLS}

#: Study 5.6's cells (decision 6 (a); resolution R22): each is the Study 5.5 cell
#: of its budget, but for its name and its interference period, the quarter
#: cell (``-q``) and the half cell (``-h``).
STUDY_5_6_CELLS: Tuple[FerryCell, ...] = tuple(
    dataclasses.replace(_BY_NAME_5_5[base], name=f"{base}-{suffix}",
                        interference_period_s=float(period))
    for base, periods in ((_N12_STRESS, (P_C_QUARTER_STRESS_S, P_C_HALF_STRESS_S)),
                          (_N12_KNEE, (P_C_QUARTER_KNEE_S, P_C_HALF_KNEE_S)))
    for suffix, period in zip(("q", "h"), periods))

#: The scale family's field half-widths (m), N = 6's density in the realism
#: field's 100 m: ``topology_builder.grown_field_radius_m(100.0, N, 6)``,
#: written out so that the registry is a table (a test checks them).
SCALE_FIELD_M: Dict[int, float] = {24: 200.0, 48: 282.8, 96: 400.0}


def _scale_cell(n: int, budget_s: float) -> FerryCell:
    return FerryCell(f"scl-n{n}-{budget_s:g}", FAMILY_SCALE, ROLE_DECISION_RICH, n, budget_s,
                     BUDGET_STAND_IN, 2, "jittery", field_radius_m=SCALE_FIELD_M[n])


#: Study 5.11 (c)'s cells (the Exp 5 addendum; the module docstring): N = 24,
#: 48 and 96 at N = 6's density, each at its binding edge and 1.5 times it,
#: stand-ins until the size's budget pilot; S = 2.
SCALE_CELLS: Tuple[FerryCell, ...] = (
    _scale_cell(24, 350.0), _scale_cell(24, 525.0),
    _scale_cell(48, 680.0), _scale_cell(48, 1020.0),
    _scale_cell(96, 1330.0), _scale_cell(96, 1995.0),
)

def _jittery56_s1_cells() -> Tuple[FerryCell, ...]:
    """``jittery56``'s cells on step 1's physics (FQ-s1's family, build B10): each
    renamed ``<name>-s1``, with :data:`STEP1_SWITCHES` and nothing else changed."""
    base = tuple(c for c in CELLS if c.family == FAMILY_JITTERY) + STUDY_5_6_CELLS
    return tuple(dataclasses.replace(c, name=f"{c.name}-s1", family=FAMILY_JITTERY_56_S1,
                                     **STEP1_SWITCHES) for c in base)


def _ddil_cells() -> Tuple[FerryCell, ...]:
    """FQ-d's family (build B10; the module docstring): at each size's knee, the
    default channel, 11 and 17 dB and the burst process at both duty cycles, each
    with step 1's switches on and shared interference."""
    channels: List[Tuple[str, Dict[str, Any]]] = [("def", {})]
    channels += [(f"a{amp:g}", {"interference_amp_db": float(amp)}) for amp in DDIL_AMPS_DB]
    channels += [(f"b{round(duty * 100):d}",
                  {"burst_duty": float(duty), "burst_mean_s": DDIL_BURST_MEAN_S,
                   "burst_depth_db": DDIL_BURST_DEPTH_DB}) for duty in DDIL_BURST_DUTIES]
    out: List[FerryCell] = []
    for n, role in ((6, ROLE_CONTROL), (12, ROLE_DECISION_RICH)):
        knee, knee_role = BUDGETS_S[n][1], BUDGET_ROLES[n][1]
        for suffix, channel in channels:
            out.append(FerryCell(f"ddl-n{n}-{float(knee):g}-{suffix}", FAMILY_DDIL, role, n,
                                 float(knee), knee_role, CAP_S[(n, "jittery")], "jittery",
                                 **channel, **STEP1_SWITCHES))
    return tuple(out)


#: FQ-s1's family (build B10): ``jittery56``'s eight cells on step 1's physics.
JITTERY_56_S1_CELLS: Tuple[FerryCell, ...] = _jittery56_s1_cells()
#: FQ-d's family (build B10): ten cells, five channels at each size's knee; the
#: jammed cells join with build D8.
DDIL_CELLS: Tuple[FerryCell, ...] = _ddil_cells()

#: Every cell by name: decision 3's, Study 5.6's, the scale family's and the
#: DDIL families'.
CELLS_BY_NAME: Dict[str, FerryCell] = {
    c.name: c for c in CELLS + STUDY_5_6_CELLS + SCALE_CELLS + JITTERY_56_S1_CELLS
    + DDIL_CELLS}

#: One score per contact regime, practised over these cells (decision 3): the
#: jittery family, both sizes and both budgets at the default P_c, and the clean
#: control; or, for the jittery regime's score, ``jittery56``, the jittery
#: family's cells and Study 5.6's (resolution R22). ``jittery56`` changes
#: neither ``jittery`` nor ``clean``, and ``scale`` (Study 5.11 (c), flown and
#: not trained on: the learned score practises at N = 6 and 12) none of them.
FAMILIES: Dict[str, Tuple[FerryCell, ...]] = {
    FAMILY_JITTERY: tuple(c for c in CELLS if c.family == FAMILY_JITTERY),
    FAMILY_CLEAN: tuple(c for c in CELLS if c.family == FAMILY_CLEAN),
    FAMILY_JITTERY_56: tuple(c for c in CELLS if c.family == FAMILY_JITTERY) + STUDY_5_6_CELLS,
    FAMILY_SCALE: SCALE_CELLS,
    # DDIL build B10: FQ-s1's and FQ-d's families; they move none of the above.
    FAMILY_JITTERY_56_S1: JITTERY_56_S1_CELLS,
    FAMILY_DDIL: DDIL_CELLS,
}

#: The cells Study 5.5 is read on (decision 5: N = 12, the jittery regime), by
#: name: Study 5.6's cells are decision-rich N = 12 jittery cells too, and the
#: rule reads these two whichever family trained the score (resolution R22).
STUDY_5_5_CELLS: Tuple[FerryCell, ...] = (CELLS_BY_NAME[_N12_STRESS],
                                         CELLS_BY_NAME[_N12_KNEE])

#: Study 5.6's control: the clean N = 12 cells, at the default P_c (resolution R22).
STUDY_5_6_CONTROL_CELLS: Tuple[FerryCell, ...] = tuple(
    CELLS_BY_NAME[cell_label("cln", 12, b)] for b in BUDGETS_S[12])


def cell_named(name: Union[str, FerryCell]) -> FerryCell:
    """The cell called ``name`` (:data:`CELLS`, :data:`STUDY_5_6_CELLS`,
    :data:`SCALE_CELLS`); a :class:`FerryCell` is itself."""
    if isinstance(name, FerryCell):
        return name
    try:
        return CELLS_BY_NAME[name]
    except (KeyError, TypeError):
        raise ValueError(f"no FerrySim cell {name!r}; the cells are {sorted(CELLS_BY_NAME)}") \
            from None


def family_sha256(family: str) -> str:
    """SHA-256 of a family's cells as JSON: the cell family's hash a manifest
    records (the spec, other choices 6)."""
    try:
        cells = FAMILIES[family]
    except KeyError:
        raise ValueError(f"no cell family {family!r}; the families are {sorted(FAMILIES)}") \
            from None
    blob = json.dumps([c.to_json() for c in cells], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("ascii")).hexdigest()


def arrival_lags(sorties: Iterable[Any]) -> List[float]:
    """Critic A3's lag, the base of Study 5.6's ratio (resolution R22): the time
    from each Pass-1 arrival to the next arrival in the same sortie, in seconds.

    ``sorties`` are an episode's sortie records (``episode.EpisodeResult``'s
    ``sorties``, each a ``reward.SortieRecord``), whose ``stops`` are the
    Pass-1 stops flown, in order (the mule's ``pass_1_flown``), each with its
    arrival ``t_s``. The lag holds the dwell at the first stop and the leg to
    the next. A sortie's last stop starts no lag: its decision's span runs to
    the end of the upload, not to an arrival.
    """
    return [float(b.t_s) - float(a.t_s) for s in sorties for a, b in zip(s.stops, s.stops[1:])]


# --------------------------------------------------------------------------- #
# Seed streams
# --------------------------------------------------------------------------- #

STREAM_TRAIN = "train"
STREAM_VAL = "val"
STREAM_HELDOUT = "heldout"
STREAM_KINDS: Tuple[str, ...] = (STREAM_TRAIN, STREAM_VAL, STREAM_HELDOUT)

#: The validation and held-out streams' names (the spec, other choices 8).
VAL_STREAM = "ferrysim-val"
HELDOUT_STREAM = "ferrysim-heldout"
_TRAIN_PREFIX = "ferrysim-train-"

#: A trial seed's top two bits: its stream kind. 0 is no FerrySim stream (the
#: runner's and the goldens' seeds, e.g. UG5's 59 and 26).
STREAM_TAGS: Dict[str, int] = {STREAM_TRAIN: 1, STREAM_VAL: 2, STREAM_HELDOUT: 3}
_TAG_SHIFT = 30
_LOW_MASK = (1 << _TAG_SHIFT) - 1


def train_stream(run_seed: int) -> str:
    """Training run ``run_seed``'s stream, ``ferrysim-train-<run_seed>``."""
    if isinstance(run_seed, bool) or not isinstance(run_seed, int) or run_seed < 0:
        raise ValueError(f"a training run's seed is an int >= 0, got {run_seed!r}")
    return f"{_TRAIN_PREFIX}{run_seed}"


def stream_kind(stream: str) -> str:
    """The kind of a stream name: ``train``, ``val`` or ``heldout``."""
    if stream == VAL_STREAM:
        return STREAM_VAL
    if stream == HELDOUT_STREAM:
        return STREAM_HELDOUT
    if isinstance(stream, str) and stream.startswith(_TRAIN_PREFIX):
        tail = stream[len(_TRAIN_PREFIX):]
        if tail.isdigit() and str(int(tail)) == tail:
            return STREAM_TRAIN
    raise ValueError(
        f"a FerrySim stream is {VAL_STREAM!r}, {HELDOUT_STREAM!r} or "
        f"'{_TRAIN_PREFIX}<seed>', got {stream!r}")


def trial_seed(stream: str, cell: str, index: int) -> int:
    """The trial seed of episode ``index`` of ``cell`` in ``stream``, repeats included.

    ``(tag << 30) | SHA-256(stream|cell|index)`` mod 2**30, with the stream
    kind's tag (:data:`STREAM_TAGS`). :func:`stream_seeds` skips a repeat
    within a stream; this is the raw draw.
    """
    tag = STREAM_TAGS[stream_kind(stream)]
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise ValueError(f"an episode index is an int >= 0, got {index!r}")
    digest = hashlib.sha256(f"{stream}|{cell}|{index}".encode("utf-8")).digest()
    return (tag << _TAG_SHIFT) | (int.from_bytes(digest[:4], "big") & _LOW_MASK)


def seed_kind(seed: int) -> Optional[str]:
    """The stream kind a trial seed's tag names, or None (no FerrySim stream)."""
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < (1 << 32):
        raise ValueError(f"a trial seed is a 32-bit int, got {seed!r}")
    tag = seed >> _TAG_SHIFT
    for kind, value in STREAM_TAGS.items():
        if value == tag:
            return kind
    return None


def stream_seeds(stream: str, cell: str, count: int, *, start: int = 0) -> Tuple[int, ...]:
    """Episodes ``start`` .. ``start + count - 1`` of ``cell`` in ``stream``: distinct seeds.

    Episode e is the e-th distinct seed of the raw draws 0, 1, 2, ...
    (:func:`trial_seed`), so a seed repeated within the stream is skipped and
    a stream's episodes never repeat; the result does not depend on ``start``
    and ``count`` beyond the slice they select.
    """
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError(f"count is an int >= 0, got {count!r}")
    if isinstance(start, bool) or not isinstance(start, int) or start < 0:
        raise ValueError(f"start is an int >= 0, got {start!r}")
    seen = set()
    out: List[int] = []
    raw = 0
    while len(out) < start + count:
        seed = trial_seed(stream, cell, raw)
        raw += 1
        if seed in seen:
            continue
        seen.add(seed)
        out.append(seed)
    return tuple(out[start:])


def check_disjoint(groups: Iterable[Tuple[str, Iterable[int]]]) -> None:
    """Refuse seeds that put two streams' episodes together (critic B14).

    ``groups`` holds (stream name, trial seeds) pairs, one per cell of a
    stream, say. Raises ValueError when a seed's tag is not its stream's kind
    (so it may be another stream's), when streams of different kinds share a
    seed, or when a validation or held-out group repeats one (a cell's
    episodes must be distinct).
    """
    owner: Dict[int, str] = {}
    for stream, seeds in groups:
        kind = stream_kind(stream)
        listed = list(seeds)
        if kind != STREAM_TRAIN and len(set(listed)) != len(listed):
            raise ValueError(f"stream {stream!r} repeats an episode's seed")
        for seed in listed:
            if seed_kind(seed) != kind:
                raise ValueError(
                    f"seed {seed} of stream {stream!r} carries the tag of "
                    f"{seed_kind(seed)!r}, not {kind!r}")
            other = owner.get(seed)
            if other is not None and stream_kind(other) != kind:
                raise ValueError(f"seed {seed} is in both {other!r} and {stream!r}")
            owner.setdefault(seed, stream)


def train_episode(run_seed: int, family: str, index: int) -> Tuple[FerryCell, int]:
    """Episode ``index`` of training run ``run_seed`` over ``family``'s cells.

    The cell is drawn uniformly from the family by a keyed draw of (run,
    index), and the seed from the run's stream for that cell, so a training
    run's episodes are a pure function of its seed and never meet the
    validation or held-out streams. A seed may repeat within a training run
    (about one pair in 2**30 draws), which is harmless to training.
    """
    cells = FAMILIES.get(family)
    if not cells:
        raise ValueError(f"no cell family {family!r}; the families are {sorted(FAMILIES)}")
    stream = train_stream(run_seed)
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise ValueError(f"an episode index is an int >= 0, got {index!r}")
    digest = hashlib.sha256(f"{stream}|cell|{family}|{index}".encode("utf-8")).digest()
    cell = cells[int.from_bytes(digest[:4], "big") % len(cells)]
    return cell, trial_seed(stream, cell.name, index)


__all__ = [
    "BUDGETS_S",
    "BUDGET_ROLES",
    "CAP_S",
    "CELLS",
    "CELLS_BY_NAME",
    "DDIL_CELLS",
    "DDIL_CHANNEL_FIELDS",
    "DDIL_FIELDS",
    "DDIL_SWITCH_FIELDS",
    "FAMILIES",
    "FAMILY_CLEAN",
    "FAMILY_DDIL",
    "FAMILY_JITTERY",
    "FAMILY_JITTERY_56",
    "FAMILY_JITTERY_56_S1",
    "FerryCell",
    "JITTERY_56_S1_CELLS",
    "STEP1_SWITCHES",
    "HELDOUT_STREAM",
    "N_MISSIONS",
    "PAYLOAD_BYTES",
    "P_C_HALF_KNEE_S",
    "P_C_HALF_STRESS_S",
    "P_C_QUARTER_KNEE_S",
    "P_C_QUARTER_STRESS_S",
    "ROLES",
    "STREAM_HELDOUT",
    "STREAM_KINDS",
    "STREAM_TAGS",
    "STREAM_TRAIN",
    "STREAM_VAL",
    "STUDY_5_5_CELLS",
    "STUDY_5_6_CELLS",
    "STUDY_5_6_CONTROL_CELLS",
    "STUDY_5_6_LAGS_S",
    "VAL_STREAM",
    "arrival_lags",
    "cell_label",
    "cell_named",
    "check_disjoint",
    "family_sha256",
    "seed_kind",
    "stream_kind",
    "stream_seeds",
    "train_episode",
    "train_stream",
    "trial_seed",
]
