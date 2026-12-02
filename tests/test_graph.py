"""Vérifications du graphe de contact et des caractéristiques (src/graph.py).

Lancer avec : uv run pytest tests/test_graph.py
"""

import numpy as np
import pytest

from assembly import LENGTH_UNIT
from config import load_config, with_n_range
from generator import generate_assembly
from graph import FEATURES, build_graph, diameter


def test_caracteristiques_physiques():
    asm = generate_assembly(10_000_400, with_n_range(load_config(), (4, 6))["generateur"])
    A, X = build_graph(asm)
    f = {name: X[:, j] for j, name in enumerate(FEATURES)}
    assert X.shape == (len(asm.plates), len(FEATURES)) and np.all(np.isfinite(X))
    assert np.all(f["bord_libre_cm"] >= 0)
    np.testing.assert_allclose(f["perimetre_cm"] - f["bord_libre_cm"], A.sum(1) / 10)
    p = asm.plates[0]
    L2 = p.width * p.height * LENGTH_UNIT**2
    assert f["log_biot"][0] == pytest.approx(np.log(2 * asm.h0 * L2 / (p.k * p.e * LENGTH_UNIT)))
    assert f["n_composants"].sum() == len(asm.components)
    assert f["puissance_totale_W"][0] == pytest.approx(f["puissance_W"].sum())


def test_diametre_d_une_chaine():
    A = np.zeros((4, 4))
    for i in range(3):
        A[i, i + 1] = A[i + 1, i] = 1.0
    assert diameter(A) == 3
