"""T3 : src/env.py doit donner la récompense de docs/recompense.md (§9) avec les choix des consignes."""

import random

import pytest

from _commun import SEEDS_ACCEPTANCE, load_cfg
from _reference import reference_reward
from generator import generate_assembly
from mesh import level_sizes

import env

SEEDS = [SEEDS_ACCEPTANCE[i] for i in range(3)]
L = len(level_sizes())


@pytest.fixture(scope="module", params=SEEDS)
def asm(request):
    return generate_assembly((3, 4), request.param)


def _cfg():
    return load_cfg()["recompense"]


def test_tout_fin(asm):
    n = len(asm.plates)
    r, tps, err, seuil = env.reward(asm, [0] * n)
    assert tps == pytest.approx(1.0, abs=1e-12)
    assert err == pytest.approx(0.0, abs=1e-9)
    assert seuil == pytest.approx(0.0, abs=1e-9)
    assert r == pytest.approx(-_cfg()["alpha"], abs=1e-9)


def test_egal_a_la_reference(asm):
    n = len(asm.plates)
    rng = random.Random(asm.seed)
    actions = [[1] * n, [L - 1] * n, [rng.randrange(L) for _ in range(n)]]
    for levels in actions:
        got = env.reward(asm, levels)
        ref = reference_reward(asm, levels, _cfg())
        for name, g, e in zip(("r", "Tps", "Err", "Seuil"), got, ref):
            assert g == pytest.approx(e, rel=1e-6, abs=1e-9), f"{name} pour {levels}"


def test_bornes_et_monotonie(asm):
    n = len(asm.plates)
    out = {lv: env.reward(asm, [lv] * n) for lv in range(L)}
    assert all(out[lv][1] > out[lv + 1][1] > 0 for lv in range(L - 1))
    assert out[L - 1][2] > 0                         # Err dépend bien du maillage
    for r, tps, err, seuil in out.values():
        assert err >= 0 and -1e-12 <= seuil <= n + 1e-12 and r < 0


def test_deterministe(asm):
    n = len(asm.plates)
    levels = [1] * (n - 1) + [L - 1]
    assert env.reward(asm, levels) == pytest.approx(env.reward(asm, levels), abs=1e-12)
