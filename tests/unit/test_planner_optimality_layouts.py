"""Planner optimality analysis, Phase 3 step 3.1: the seeded layout generator."""

from __future__ import annotations

import pytest

from experiments.planner_optimality import layouts as L
from experiments.exp4.topology_builder import device_positions


@pytest.mark.parametrize("family", [L.FAMILY_SPREAD, L.FAMILY_CLUSTERED])
def test_the_same_seed_gives_the_same_layout(family):
    a = L.make(family, 12, 300, 4)
    b = L.make(family, 12, 300, 4)
    assert a == b and a.seed == b.seed
    assert L.make(family, 12, 300, 5).positions != a.positions
    assert L.make(family, 12, 500, 4).seed != a.seed


def test_spread_layouts_are_the_recorded_trials_draw():
    lay = L.spread(10, 200, 0)
    assert list(lay.positions) == device_positions(10, lay.seed, 200.0)


@pytest.mark.parametrize("family", [L.FAMILY_SPREAD, L.FAMILY_CLUSTERED])
@pytest.mark.parametrize("field_m", [200, 300, 500])
def test_devices_stay_on_the_field(family, field_m):
    for lay in L.layouts(family, 40, field_m, 5):
        assert all(abs(x) <= field_m and abs(y) <= field_m for x, y in lay.positions)
        assert lay.n_devices == 40 and len(lay.device_ids()) == 40


def test_clustered_layouts_cluster():
    lay = L.clustered(30, 500, 0, n_clusters=3, sigma_m=10.0)
    centres = lay.params["centres"]
    for i, (x, y) in enumerate(lay.positions):
        cx, cy = centres[i % 3]
        assert abs(x - cx) <= 60 and abs(y - cy) <= 60   # six sigma


def test_layouts_round_trip_through_json(tmp_path):
    for lay in (L.spread(7, 300, 2, limit=L.LIMIT_TIGHT), L.clustered(9, 200, 1, size_bytes=5e5)):
        path = L.save(lay, tmp_path / f"{lay.name}.json")
        assert L.load(path) == lay


def test_tricky_layouts_are_by_name():
    with pytest.raises(KeyError):
        L.tricky("nothing-yet")
    L.register_tricky("test-pair", lambda: ([(0.0, 0.0), (100.0, 0.0)], 150.0))
    try:
        lay = L.tricky("test-pair")
        assert lay.family == L.FAMILY_TRICKY and lay.n_devices == 2
        assert lay.name == "tricky-test-pair"
        with pytest.raises(ValueError):
            L.register_tricky("test-pair", lambda: ([], 1.0))
    finally:
        L._TRICKY.pop("test-pair", None)
    with pytest.raises(ValueError):
        L.make(L.FAMILY_TRICKY, 3, 100, 0)


def test_limit_labels():
    assert L.spread(3, 200, 0).limit_share == L.LIMIT_SHARES["loose"]
    with pytest.raises(ValueError):
        L.spread(3, 200, 0, limit="medium")


def test_layout_seed_label_is_frozen():
    """The label is part of every layout's seed: changing it changes every layout
    and the frozen results in results/planner_optimality could not be reproduced."""
    import hashlib

    from experiments.planner_optimality import layouts as L

    assert L.LAYOUT_SEED_LABEL == "cs8050"
    payload = "|".join(["8", "cs8050", L.FAMILY_SPREAD, "300", "0"])
    expected = int.from_bytes(hashlib.sha256(payload.encode()).digest()[:4], "big")
    assert L.layout_seed(8, L.FAMILY_SPREAD, 300.0, 0) == expected
