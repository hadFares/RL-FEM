"""La recherche exhaustive renvoie la meilleure des L^n actions."""

import pytest

from _commun import SEEDS_ACCEPTANCE, load_cfg
from config import with_n_range
from generator import generate_assembly
from mesh import level_sizes

import env
import exhaustive

CFG = load_cfg()


@pytest.mark.parametrize("seed", [SEEDS_ACCEPTANCE[10], SEEDS_ACCEPTANCE[11]])
def test_optimum(seed):
    asm = generate_assembly(seed, with_n_range(CFG, (2, 2))["generateur"])
    n, L = len(asm.plates), len(level_sizes(CFG))
    levels, r = exhaustive.optimum(asm, CFG)
    assert len(levels) == n and set(levels) <= set(range(L))
    assert env.reward(asm, levels, CFG)[0] == pytest.approx(r, abs=1e-12)
    for lv in range(L):                            # au moins aussi bon que chaque action uniforme
        assert r >= env.reward(asm, [lv] * n, CFG)[0] - 1e-12
