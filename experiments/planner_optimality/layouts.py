"""Planner optimality analysis, Phase 3 step 3.1: the seeded layout generator.

A layout is where the devices stand, how much each sends, and how tight the
time limit is, with the seed that drew it. Three families:

* ``spread``: devices uniform on the square field, drawn by
  ``experiments.exp4.topology_builder.device_positions`` exactly as every
  recorded trial drew them, so a spread layout of the same size and seed is a
  recorded trial's layout.
* ``clustered``: devices around a few centres, each a Gaussian blob clipped to
  the field.
* ``tricky``: hand-built layouts, registered by name. Phase 4 fills it with the
  bad cases of the planner's shortcuts (steps 4.3 and 4.6).

``field_m`` is the half-width of the square, centred on the dock at the
origin, as ``device_positions``' ``spread_m`` is: a 300 m field spans 600 m.

The time limit is stored as a label (``loose`` or ``tight``) and a share of
the time one full tour of every device takes. The harness turns the share into
seconds, because the tour's time needs the radio physics. The shares here are
provisional until step 5.2 fixes them.

Layout ``k`` of a family, size and field has the seed
``u32(n, LAYOUT_SEED_LABEL, family, field_m, k)``, the same hash as
``experiments.exp4.model_task._u32`` (re-stated here so this module does not
load the trial code). Each layout saves as JSON with its seed and reloads
equal.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Mapping, Optional, Sequence, Tuple

from experiments.exp4.topology_builder import device_positions

__all__ = [
    "LAYOUT_SEED_LABEL", "FAMILY_SPREAD", "FAMILY_CLUSTERED", "FAMILY_TRICKY", "FAMILIES",
    "LIMIT_LOOSE", "LIMIT_TIGHT", "LIMIT_SHARES",
    "Layout", "layout_seed", "spread", "clustered", "tricky", "register_tricky",
    "tricky_names", "make", "layouts", "save", "load",
]

# Frozen: part of every layout's seed. Changing it changes every layout and breaks
# reproduction of results/planner_optimality (the label is the study's first name).
LAYOUT_SEED_LABEL = "cs8050"

FAMILY_SPREAD = "spread"
FAMILY_CLUSTERED = "clustered"
FAMILY_TRICKY = "tricky"
FAMILIES = (FAMILY_SPREAD, FAMILY_CLUSTERED, FAMILY_TRICKY)

LIMIT_LOOSE = "loose"
LIMIT_TIGHT = "tight"
#: The time limit as a share of one full tour of every device (step 5.2
#: fixes these; provisional until then).
LIMIT_SHARES: Mapping[str, float] = {LIMIT_LOOSE: 0.8, LIMIT_TIGHT: 0.4}

#: The default data size per device, 1 MB as in the planner's pilots.
DEFAULT_SIZE_BYTES = 1_000_000.0
#: Clustered layouts: how many centres and how wide each blob is, by default.
DEFAULT_CLUSTERS = 3
DEFAULT_CLUSTER_SIGMA_M = 25.0

Point = Tuple[float, float]


def layout_seed(n_devices: int, family: str, field_m: float, index: int) -> int:
    """Layout ``index``'s seed: ``_u32(n, LAYOUT_SEED_LABEL, family, field_m, index)``."""
    payload = "|".join([str(int(n_devices)), LAYOUT_SEED_LABEL, family, f"{float(field_m):g}", str(int(index))])
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:4], "big")


@dataclass(frozen=True)
class Layout:
    """One layout: its family, size, field, seed and every device's position."""

    family: str
    n_devices: int
    field_m: float
    index: int
    seed: int
    positions: Tuple[Point, ...]
    size_bytes: float = DEFAULT_SIZE_BYTES
    limit: str = LIMIT_LOOSE
    params: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.family not in FAMILIES:
            raise ValueError(f"family must be one of {FAMILIES}, got {self.family!r}")
        pos = tuple((float(x), float(y)) for x, y in self.positions)
        if len(pos) != int(self.n_devices):
            raise ValueError(f"{len(pos)} positions for {self.n_devices} devices")
        if self.limit not in LIMIT_SHARES:
            raise ValueError(f"limit must be one of {tuple(LIMIT_SHARES)}, got {self.limit!r}")
        if not (float(self.size_bytes) >= 0 and math.isfinite(float(self.size_bytes))):
            raise ValueError(f"size_bytes must be finite and >= 0, got {self.size_bytes!r}")
        object.__setattr__(self, "positions", pos)
        object.__setattr__(self, "n_devices", int(self.n_devices))
        object.__setattr__(self, "field_m", float(self.field_m))
        object.__setattr__(self, "size_bytes", float(self.size_bytes))
        object.__setattr__(self, "params", dict(self.params))

    @property
    def limit_share(self) -> float:
        """The time limit as a share of one full tour of every device."""
        return LIMIT_SHARES[self.limit]

    @property
    def name(self) -> str:
        """A short name: family, size, field and index (tricky: its own name)."""
        if self.family == FAMILY_TRICKY:
            return f"tricky-{self.params.get('name', self.index)}"
        return f"{self.family}-n{self.n_devices}-f{self.field_m:g}-{self.index}"

    def device_ids(self) -> Tuple[str, ...]:
        """The devices' ids, as the Exp 4 topology names them (``exp4-dev-000``)."""
        return tuple(f"exp4-dev-{i:03d}" for i in range(self.n_devices))

    def to_json(self) -> Dict[str, Any]:
        return {
            "family": self.family, "n_devices": self.n_devices, "field_m": self.field_m,
            "index": self.index, "seed": self.seed, "size_bytes": self.size_bytes,
            "limit": self.limit, "params": dict(self.params),
            "positions": [list(p) for p in self.positions],
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "Layout":
        return cls(
            family=data["family"], n_devices=data["n_devices"], field_m=data["field_m"],
            index=data["index"], seed=data["seed"], size_bytes=data["size_bytes"],
            limit=data["limit"], params=data.get("params", {}),
            positions=tuple(tuple(p) for p in data["positions"]),
        )


# --------------------------------------------------------------------------- #
# The families
# --------------------------------------------------------------------------- #

def spread(n_devices: int, field_m: float, index: int, *,
           size_bytes: float = DEFAULT_SIZE_BYTES, limit: str = LIMIT_LOOSE) -> Layout:
    """A spread-out layout: ``device_positions`` with this layout's seed."""
    seed = layout_seed(n_devices, FAMILY_SPREAD, field_m, index)
    pos = device_positions(int(n_devices), seed, float(field_m))
    return Layout(FAMILY_SPREAD, n_devices, field_m, index, seed, tuple(pos),
                  size_bytes=size_bytes, limit=limit)


def clustered(n_devices: int, field_m: float, index: int, *,
              n_clusters: int = DEFAULT_CLUSTERS, sigma_m: float = DEFAULT_CLUSTER_SIGMA_M,
              size_bytes: float = DEFAULT_SIZE_BYTES, limit: str = LIMIT_LOOSE) -> Layout:
    """A clustered layout: ``n_clusters`` centres uniform on the inner 80 % of
    the field, each device at a centre chosen in turn plus a Gaussian offset of
    ``sigma_m`` per axis, clipped to the field."""
    if int(n_clusters) < 1:
        raise ValueError(f"n_clusters must be >= 1, got {n_clusters!r}")
    seed = layout_seed(n_devices, FAMILY_CLUSTERED, field_m, index)
    rng = random.Random(seed)
    f = float(field_m)
    centres = [(rng.uniform(-0.8 * f, 0.8 * f), rng.uniform(-0.8 * f, 0.8 * f))
               for _ in range(int(n_clusters))]
    pos = []
    for i in range(int(n_devices)):
        cx, cy = centres[i % len(centres)]
        x = min(f, max(-f, rng.gauss(cx, float(sigma_m))))
        y = min(f, max(-f, rng.gauss(cy, float(sigma_m))))
        pos.append((x, y))
    return Layout(FAMILY_CLUSTERED, n_devices, field_m, index, seed, tuple(pos),
                  size_bytes=size_bytes, limit=limit,
                  params={"n_clusters": int(n_clusters), "sigma_m": float(sigma_m),
                          "centres": [list(c) for c in centres]})


#: Hand-built layouts by name: each builder returns the positions and a
#: field half-width. Phase 4 registers the shortcuts' bad cases here.
_TRICKY: Dict[str, Callable[[], Tuple[Sequence[Point], float]]] = {}


def register_tricky(name: str, builder: Callable[[], Tuple[Sequence[Point], float]]) -> None:
    """Register a hand-built layout (Phase 4, steps 4.3 and 4.6)."""
    if name in _TRICKY:
        raise ValueError(f"tricky layout {name!r} is already registered")
    _TRICKY[name] = builder


def tricky_names() -> Tuple[str, ...]:
    return tuple(sorted(_TRICKY))


def tricky(name: str, *, size_bytes: float = DEFAULT_SIZE_BYTES,
           limit: str = LIMIT_LOOSE) -> Layout:
    """A registered hand-built layout. None are registered before Phase 4."""
    if name not in _TRICKY:
        raise KeyError(f"no tricky layout {name!r}; registered: {list(tricky_names()) or 'none yet'}")
    pos, field_m = _TRICKY[name]()
    pos = tuple(pos)
    return Layout(FAMILY_TRICKY, len(pos), field_m, 0, 0, pos, size_bytes=size_bytes,
                  limit=limit, params={"name": name})


def make(family: str, n_devices: int, field_m: float, index: int, **kw: Any) -> Layout:
    """One layout of ``family`` (``spread`` or ``clustered``)."""
    if family == FAMILY_SPREAD:
        return spread(n_devices, field_m, index, **kw)
    if family == FAMILY_CLUSTERED:
        return clustered(n_devices, field_m, index, **kw)
    raise ValueError(f"make draws spread or clustered layouts; tricky ones are by name, got {family!r}")


def layouts(family: str, n_devices: int, field_m: float, count: int, **kw: Any) -> Iterator[Layout]:
    """Layouts 0 to ``count - 1`` of one family, size and field."""
    for k in range(int(count)):
        yield make(family, n_devices, field_m, k, **kw)


# --------------------------------------------------------------------------- #
# Files
# --------------------------------------------------------------------------- #

def save(layout: Layout, path: Path) -> Path:
    """Write ``layout`` as JSON (with its seed) to ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(layout.to_json(), indent=1) + "\n", encoding="utf-8")
    return path


def load(path: Path) -> Layout:
    return Layout.from_json(json.loads(Path(path).read_text(encoding="utf-8")))
