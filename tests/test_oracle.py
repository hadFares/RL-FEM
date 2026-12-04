"""T5 : oracle (descente plaque par plaque multi-départs) et bases de comparaison."""

import itertools
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from problem.assembly import Assembly, Component, Plate, upstream_corner
from baselines.baselines import h1_action, h1_grid, h2_action, h2_grid, plate_scores, random_actions
from config import load_config, physics_hash, results_dir, with_n_range
from baselines.oracle import neighbors, run_oracle, weight_name, weight_settings


class FakeEvaluator:
    """Même interface qu'oracle.Evaluator, avec une récompense synthétique r(action)."""

    def __init__(self, n, L, f):
        self.L, self.f = L, f
        self.asm = {"a": SimpleNamespace(plates=[None] * n)}
        self.evaluated = set()

    def ensure(self, pairs):
        before = len(self.evaluated)
        self.evaluated.update(tuple(a) for _, a in pairs)
        return len(self.evaluated) - before

    def rewards(self, k, actions, rc):
        return np.array([self.f(tuple(a)) for a in actions])

    def save(self):
        pass


def _descente(f, start, L):
    """Descente plaque par plaque écrite directement (meilleur voisin s'il améliore r)."""
    cur, r = start, f(start)
    while True:
        nb = neighbors(cur, L)
        vals = [f(a) for a in nb]
        b = int(np.argmax(vals))
        if vals[b] <= r + 1e-12:
            return cur
        cur, r = nb[b], vals[b]


def test_voisins():
    nb = neighbors((0, 2, 4), 5)
    assert len(nb) == 12 and len(set(nb)) == 12
    assert all(sum(x != y for x, y in zip(a, (0, 2, 4))) == 1 for a in nb)


def test_recompense_separable_optimum_global():
    target = (3, 0, 4, 1, 2, 2)
    f = lambda a: -sum((x - t) ** 2 for x, t in zip(a, target))  # noqa: E731
    ev = FakeEvaluator(6, 5, f)
    res = run_oracle(ev, ["a"], {"w": None})[("a", "w")]
    assert res["action"] == target and res["r"] == 0
    assert all(final == target for final in res["finals"].values())
    assert res["resolutions"] == len(ev.evaluated) < 5**6


def test_optima_locaux_et_depart_supplementaire():
    """Un pic isolé n'est atteint que depuis le départ supplémentaire (action de la GNN)."""
    rng = np.random.default_rng(0)
    table = {a: float(rng.normal()) for a in itertools.product(range(3), repeat=4)}
    peak = (2, 0, 1, 2)
    f = lambda a: 10.0 if a == peak else table[a]  # noqa: E731
    sans = run_oracle(FakeEvaluator(4, 3, f), ["a"], {"w": None})[("a", "w")]
    for start, final in sans["finals"].items():               # mêmes points finaux que la descente directe
        assert final == _descente(f, start, 3)
        assert all(f(x) <= f(final) + 1e-12 for x in neighbors(final, 3))   # optimum local
    assert sans["r"] == max(f(x) for x in sans["finals"].values())
    avec = run_oracle(FakeEvaluator(4, 3, f), ["a"], {"w": None}, extra_starts={"a": [peak]})[("a", "w")]
    assert avec["action"] == peak and avec["depart"] == peak


def test_plusieurs_reglages_independants():
    rc = {"alpha": 1.0, "beta": 30.0, "gamma": 2.0, "delta_K": 5.0, "tau_K": 2.0, "exposant_tps": 1.5}
    settings = weight_settings(rc)
    assert len(settings) == 9 and settings["b100_g30"]["beta"] == 100.0 and settings["b10_g2"]["gamma"] == 2.0
    assert all(s["alpha"] == 1.0 and s["delta_K"] == 5.0 for s in settings.values())


def _petit_assemblage():
    """Trois plaques en ligne ; deux composants sur la plaque 0, aucun ailleurs."""
    plates = [Plate(x=10 * i, y=0, width=10, height=20, k=100.0, e=2.0) for i in range(3)]
    comps = [Component(x=2, y=2, width=3, height=3, power=1.0, T_crit=60.0, plate=0),
             Component(x=2, y=10, width=4, height=5, power=0.5, T_crit=45.0, plate=0)]
    return Assembly(plates=plates, components=comps, T_inf=25.0, h0=50.0, s0=20.0, flow_angle=0.0,
                    x0=upstream_corner(plates, 0.0), seed=3)


def test_h1():
    asm = _petit_assemblage()
    assert h1_action(asm, 0, 2, 4) == (0, 2, 4)
    assert len(h1_grid(5)) == 125 and len(set(h1_grid(5))) == 125


def test_h2():
    asm = _petit_assemblage()
    T_hat = np.array([50.0, 44.0])                   # marges 10 K et 1 K
    score, density = plate_scores(asm, T_hat)
    assert score[0] == pytest.approx(1.0) and math.isinf(score[1]) and math.isinf(score[2])
    assert density[0] == pytest.approx(1.5 / (10 * 20 * 1e-6)) and density[1] == 0.0
    assert h2_action(asm, T_hat, 0.0, None, 0, 3) == (3, 3, 3)       # marge 1 K > 0
    assert h2_action(asm, T_hat, 5.0, None, 0, 3) == (0, 3, 3)
    assert h2_action(asm, T_hat, None, 1e4, 1, 4) == (4, 4, 4)       # densité 7 500 W/m² < 1e4
    assert h2_action(asm, T_hat, None, 1e3, 1, 4) == (1, 4, 4)
    assert h2_action(asm, T_hat, None, None, 1, 4) == (4, 4, 4)
    grid = h2_grid(5, [1e3, 3e3, 1e4])
    assert len(grid) == 200 and len(set(grid)) == 200 and all(a < b for _, _, a, b in grid)
    assert len(h2_grid(8, [1e3, 3e3, 1e4])) <= 200


def test_aleatoire_reproductible():
    asm = _petit_assemblage()
    a, b = random_actions(asm, 5), random_actions(asm, 5)
    assert a == b and len(a) == 64 and all(len(x) == 3 and set(x) <= set(range(5)) for x in a)
    levels = np.array(a).ravel()
    assert 0.1 < np.mean(levels == 0) < 0.3


def test_validation_contre_l_exhaustif():
    """✔ T5 : sur 20 assemblages à n = 5 (3 125 actions chacun), l'oracle prend au moins 90 % de la
    marge exhaustive au-dessus du meilleur uniforme et trouve l'optimum exact dans au moins 70 % des
    cas, pour le réglage de poids de la configuration (scripts/valider_oracle.py)."""
    cfg = load_config()
    v = json.loads((results_dir(cfg) / "validation_oracle.json").read_text(encoding="utf-8"))["validation_n5"]
    assert v["n"] == 5 and v["actions_par_assemblage"] == 5**5
    assert v["empreinte_physique"] == physics_hash(with_n_range(cfg, (5, 5)))    # configuration en vigueur
    r = v["reglages"][weight_name(cfg["recompense"]["beta"], cfg["recompense"]["gamma"])]
    assert r["part_de_la_marge"] >= 0.90 and r["optimum_exact"] >= 0.70
