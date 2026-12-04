"""T6 : graphe de contact et entrées de la GNN (src/learning/graph.py).

Lancer avec : uv run pytest tests/test_graph.py
"""

import numpy as np
import pytest

from problem.assembly import LENGTH_UNIT
from config import load_config
from problem.generator import generate_assembly
from learning.graph import FEATURES, build_graph, diameter, mean_h


def _features(asm):
    A, X = build_graph(asm)
    return A, X, {name: X[:, j] for j, name in enumerate(FEATURES)}


def test_caracteristiques_physiques():
    asm = generate_assembly(10_000_400, load_config()["generateur"])
    A, X, f = _features(asm)
    n = len(asm.plates)
    assert X.shape == (n, len(FEATURES)) and np.all(np.isfinite(X))
    for old in ("source", "log1p_q", "puissance_W_source", "log_h", "log_danger"):
        assert old not in FEATURES
    assert np.all(f["bord_libre_cm"] >= 0)
    np.testing.assert_allclose(f["perimetre_cm"] - f["bord_libre_cm"], A.sum(1) / 10)
    h_bar = mean_h(asm)
    p = asm.plates[0]
    L2 = p.width * p.height * LENGTH_UNIT**2
    assert f["log_biot"][0] == pytest.approx(np.log(2 * h_bar[0] * L2 / (p.k * p.e * LENGTH_UNIT)))
    assert f["n_composants"].sum() == len(asm.components) == f["n_composants_total"][0]
    assert f["puissance_W"].sum() == pytest.approx(asm.total_power) == pytest.approx(f["puissance_totale_W"][0])
    none = f["n_composants"] == 0
    assert np.all(f["log1p_danger"][none] == 0) and np.all(f["dT_crit_min_K"][none] == 0)
    for i in np.flatnonzero(~none):
        comps = [c for c in asm.components if c.plate == i]
        dtc = min(c.T_crit for c in comps) - asm.T_inf
        assert f["dT_crit_min_K"][i] == pytest.approx(dtc)
        area = asm.plates[i].width * asm.plates[i].height * LENGTH_UNIT**2
        danger = sum(c.power for c in comps) / (2 * h_bar[i] * area * dtc)
        assert f["log1p_danger"][i] == pytest.approx(np.log1p(danger))
        assert f["puissance_max_W"][i] == pytest.approx(max(c.power for c in comps))
    assert np.all(f["log_h0"] == np.log(asm.h0)) and np.all(f["s0_mm"] == asm.s0)


def test_h_moyen():
    """Moyenne de h sur une plaque : grille 8 x 8 contre une grille 200 x 200."""
    asm = generate_assembly(10_000_401, load_config()["generateur"])
    h_bar = mean_h(asm)
    for i, p in enumerate(asm.plates[:4]):
        t = (np.arange(200) + 0.5) / 200
        x, y = np.meshgrid(p.x + t * p.width, p.y + t * p.height)
        assert h_bar[i] == pytest.approx(float(np.mean(asm.h(x, y))), rel=2e-3)
        assert asm.h0 * 0.1 < h_bar[i] <= asm.h0


def test_entrees_finies_sur_le_jeu_d_entrainement(jeux_v3):
    """Pas de NaN ni d'infini sur les 2 000 assemblages d'entraînement."""
    for asm in jeux_v3["entrainement"]:
        A, X = build_graph(asm)
        assert np.all(np.isfinite(X)) and np.all(np.isfinite(A)), asm.seed


def test_diametre_d_une_chaine():
    A = np.zeros((4, 4))
    for i in range(3):
        A[i, i + 1] = A[i + 1, i] = 1.0
    assert diameter(A) == 3
