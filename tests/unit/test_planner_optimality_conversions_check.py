"""Planner optimality analysis, Phase 3 step 3.7: the solver gives T1's conversions the same yes or no.

Both directions of Lemmas 1 and 2 (and Remark 3's Euclidean TSP conversion),
checked by machine on small cases: the exact solver's best value on the
converted instance reaches the target exactly when the source instance's
answer, found by brute force, is yes.
"""

from __future__ import annotations

import itertools
import math
import random

import pytest

from experiments.planner_optimality.exact import solve
from experiments.planner_optimality.reductions import (
    from_euclidean_tsp,
    from_grid_graph,
    from_knapsack,
    _connected,
)

SEED = 3070


def _has_hamiltonian_cycle(pts):
    pts = list(pts)
    if len(pts) < 3:
        return False
    first, rest = pts[0], pts[1:]
    for perm in itertools.permutations(rest):
        cyc = (first,) + perm
        if all(abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1 for a, b in zip(cyc, cyc[1:] + cyc[:1])):
            return True
    return False


def _random_grid_graphs(rng, count):
    block = [(x, y) for x in range(3) for y in range(3)]
    out = []
    while len(out) < count:
        k = rng.randint(3, 8)
        pts = tuple(rng.sample(block, k))
        if _connected(pts):
            out.append(pts)
    return out


@pytest.mark.parametrize("quantum", [None, 1.0, 2.5])
def test_lemma_1_yes_exactly_when_a_hamiltonian_cycle_exists(quantum):
    rng = random.Random(SEED)
    graphs = _random_grid_graphs(rng, 60)
    yes = 0
    for pts in graphs:
        inst, target = from_grid_graph(pts, quantum_s=quantum)
        hc = _has_hamiltonian_cycle(pts)
        yes += hc
        assert (solve(inst).value >= target - 1e-9) == hc, pts
    assert 5 <= yes <= 55        # the sample holds both answers


def test_remark_3_yes_exactly_when_a_tour_fits_the_bound():
    rng = random.Random(SEED + 1)
    for _ in range(40):
        n = rng.randint(3, 7)
        cities = list({(rng.randint(0, 20), rng.randint(0, 20)) for _ in range(n)})
        if len(cities) < 3:
            continue
        first, rest = cities[0], cities[1:]
        best = min(
            sum(math.dist(a, b) for a, b in zip((first,) + p, p + (first,)))
            for p in itertools.permutations(rest)
        )
        for bound, want in ((best * (1 + 1e-6), True), (best * (1 - 1e-6), False)):
            inst, target = from_euclidean_tsp(cities, bound)
            assert (solve(inst).value >= target - 1e-9) == want, (cities, bound)


@pytest.mark.parametrize("quantum", [None, 2.5])
def test_lemma_2_yes_exactly_when_a_subset_fits(quantum):
    rng = random.Random(SEED + 2)
    for _ in range(30):
        n = rng.randint(1, 12)
        sizes = [rng.randint(1, 20) for _ in range(n)]
        values = [rng.randint(1, 20) for _ in range(n)]
        cap = rng.randint(0, sum(sizes))
        best = max(
            sum(values[i] for i in range(n) if m >> i & 1)
            for m in range(1 << n)
            if sum(sizes[i] for i in range(n) if m >> i & 1) <= cap
        )
        for target, want in ((best, True), (best + 1, False)):
            inst, w = from_knapsack(sizes, values, cap, target, quantum_s=quantum)
            assert (solve(inst).value >= w - 1e-9) == want
