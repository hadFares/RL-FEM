"""Planificateur honnête (src/baselines/planificateur.py) : honnêteté, budget, forme des pas, estimation de N_f."""

import numpy as np
import pytest

from problem import env
from baselines import planificateur as pl
from config import load_config, with_n_range
from problem.generator import generate_assembly
from learning.graph import adjacency
from problem.mesh import build_mesh, level_sizes

CFG = load_config()
CFG_PETIT = with_n_range(CFG, (4, 5))   # petits assemblages : tests rapides
GRAINES = [700000, 700001]              # graines de validation de l'oracle (hors entraînement et test)


@pytest.fixture(scope="module")
def petits():
    return [generate_assembly(s, CFG_PETIT["generateur"]) for s in GRAINES]


def test_estimation_noeuds_fins():
    h0 = level_sizes(CFG)[0]
    for s in (600000, 600001):
        a = generate_assembly(s, CFG["generateur"])
        N = len(build_mesh(a, [0] * len(a.plates), level_sizes(CFG)).nodes)
        assert abs(pl.estimate_fine_nodes(a, h0) / N - 1) < 0.03


def test_plaques_candidates(petits):
    for a in petits:
        carriers = {c.plate for c in a.components}
        A = adjacency(a)
        cand = pl.candidate_plates(a)
        assert carriers <= set(cand)
        for i in cand:
            assert i in carriers or any(A[i, j] > 0 for j in carriers)


def test_sans_solution_fine(petits, monkeypatch):
    """Le planificateur ne doit jamais calculer ni lire la référence."""
    def interdit(*args, **kwargs):
        raise AssertionError("le planificateur a demandé la solution fine")
    for name in ("reference", "make_reference", "raw_terms", "info_task", "raw_terms_task"):
        monkeypatch.setattr(env, name, interdit)
    res = pl.plan(petits[0], CFG_PETIT, budget=8)
    # aucune action résolue n'est « tout au niveau 0 » (la référence elle-même)
    assert all(any(lv != 0 for lv in a) for a in res.resolutions)


@pytest.mark.parametrize("budget", [1, 5, 12])
def test_budget_et_forme_des_pas(petits, budget):
    L = len(level_sizes(CFG_PETIT))
    for a in petits:
        res = pl.plan(a, CFG_PETIT, budget=budget)
        assert res.n_resolutions <= budget
        assert res.steps[0].action == tuple([L - 1] * len(a.plates))
        for s0, s1 in zip(res.steps, res.steps[1:]):
            diff = [i for i, (u, v) in enumerate(zip(s0.action, s1.action)) if u != v]
            assert len(diff) == 1 and s1.action[diff[0]] == s0.action[diff[0]] - 1
            assert s1.gain > 0
        assert res.action == res.steps[-1].action
        assert all(a_ in res.resolutions for a_ in (s.action for s in res.steps))


def test_sans_budget_s_arrete_seul(petits):
    for a in petits:
        res = pl.plan(a, CFG_PETIT)
        assert res.stop in ("gain", "fin")
        assert res.n_resolutions < pl.MAX_RESOLUTIONS
        assert res.seconds > 0


def test_deterministe_et_cache_partage(petits):
    a = petits[0]
    cache = {}
    long = pl.plan(a, CFG_PETIT, budget=20, cache=cache)
    court = pl.plan(a, CFG_PETIT, budget=5, cache=cache)       # relit le cache
    seul = pl.plan(a, CFG_PETIT, budget=5)                     # sans cache
    assert court.action == seul.action
    assert court.n_resolutions == seul.n_resolutions <= 5      # chaque recherche compte les siennes
    assert set(court.resolutions) <= set(long.resolutions)
    assert np.isclose(sum(N for N, _ in court.resolutions.values()),
                      sum(N for N, _ in seul.resolutions.values()))


def test_depart_8_mm(petits):
    lv = pl.start_level(CFG_PETIT, "8 mm")
    assert level_sizes(CFG_PETIT)[lv] == 8.0
    for a in petits:
        res = pl.plan(a, CFG_PETIT, budget=12, start=lv)
        assert res.steps[0].action == tuple([lv] * len(a.plates))
        assert all(max(act) <= lv for act in res.resolutions)   # jamais plus grossier que le départ
    with pytest.raises(ValueError):
        pl.start_level(CFG_PETIT, "3 mm")
