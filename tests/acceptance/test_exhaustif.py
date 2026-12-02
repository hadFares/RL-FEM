"""T4 : la recherche exhaustive renvoie la meilleure des L^n actions."""

import pytest

from _commun import SEEDS_ACCEPTANCE
from generator import generate_assembly
from mesh import level_sizes

import env
import exhaustive


@pytest.mark.parametrize("seed", [SEEDS_ACCEPTANCE[10], SEEDS_ACCEPTANCE[11]])
def test_optimum(seed):
    asm = generate_assembly((3, 3), seed)
    n = len(asm.plates)
    levels, r = exhaustive.optimum(asm)
    levels = [int(l) for l in levels]
    L = len(level_sizes())
    assert len(levels) == n and set(levels) <= set(range(L))
    assert env.reward(asm, levels)[0] == pytest.approx(r, abs=1e-12)
    for lv in range(L):                            # au moins aussi bon que chaque action uniforme
        assert r >= env.reward(asm, [lv] * n)[0] - 1e-12
