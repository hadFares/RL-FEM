"""src/env.py doit donner la récompense v3 de la section 2 du plan (implémentation de référence
indépendante dans _reference.py)."""

import random

import pytest

from _commun import SEEDS_ACCEPTANCE, load_cfg
from _reference import reference_reward
from config import with_n_range
from generator import generate_assembly
from mesh import level_sizes

import env

SEEDS = [SEEDS_ACCEPTANCE[i] for i in range(3)]
CFG = load_cfg()
SIZES = level_sizes(CFG)
L = len(SIZES)


@pytest.fixture(scope="module", params=SEEDS)
def asm(request):
    return generate_assembly(request.param, with_n_range(CFG, (3, 4))["generateur"])


def test_tout_fin(asm):
    r, tps, err, seuil = env.reward(asm, [0] * len(asm.plates), CFG)
    assert (r, tps, err, seuil) == (-CFG["recompense"]["alpha"], 1.0, 0.0, 0.0)


def test_egal_a_la_reference(asm):
    n = len(asm.plates)
    rng = random.Random(asm.seed)
    for levels in ([1] * n, [L - 1] * n, [rng.randrange(L) for _ in range(n)]):
        got = env.reward(asm, levels, CFG)
        ref = reference_reward(asm, levels, CFG, SIZES)
        for name, g, e in zip(("r", "Tps", "Err", "Seuil"), got, ref):
            assert g == pytest.approx(e, rel=1e-6, abs=1e-9), f"{name} pour {levels}"


def test_bornes_et_monotonie(asm):
    n = len(asm.plates)
    out = {lv: env.reward(asm, [lv] * n, CFG) for lv in range(L)}
    assert all(out[lv][1] > out[lv + 1][1] > 0 for lv in range(L - 1))
    assert out[L - 1][2] > 0                         # Err dépend bien du maillage
    for r, tps, err, seuil in out.values():
        assert err >= 0 and -1e-12 <= seuil <= 1 + 1e-12 and r < 0


def test_deterministe(asm):
    levels = [1] * (len(asm.plates) - 1) + [L - 1]
    assert env.reward(asm, levels, CFG) == env.reward(asm, levels, CFG)
