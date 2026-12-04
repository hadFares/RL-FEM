"""Vérifications de l'équation de la chaleur (src/problem/heat.py) sur des assemblages du générateur v3.

Lancer avec : uv run pytest tests/test_heat.py
"""

import numpy as np
import pytest
from skfem import solve

from config import load_config, with_n_range
from problem.generator import generate_assembly
from problem.heat import assemble_heat, heat_balance, triangle_rect_overlap
from problem.mesh import build_mesh, level_sizes

CFG = load_config()


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_energy_balance(seed):
    """Puissance injectée = pertes faces + pertes tranche (exact pour la solution EF)."""
    asm = generate_assembly(10_000_200 + seed, with_n_range(CFG, (3, 6))["generateur"])
    mesh = build_mesh(asm, [1] * len(asm.plates), level_sizes(CFG))
    problem = assemble_heat(asm, mesh)
    T = solve(problem.A, problem.b)
    bal = heat_balance(asm, problem, T)
    assert bal["injected"] == pytest.approx(asm.total_power, rel=1e-12)
    assert bal["faces"] + bal["edges"] == pytest.approx(bal["injected"], rel=1e-10)
    # Principe du maximum : rien n'est plus froid que l'air. En P1, le terme 2h·T·v
    # autorise un léger dépassement discret sur maillage grossier, d'où la tolérance relative.
    assert T.min() >= asm.T_inf - 1e-2 * (T.max() - asm.T_inf)


def test_intersection_triangle_rectangle():
    tri = np.array([[[0, 0], [4, 0], [0, 4]]], dtype=float)
    assert triangle_rect_overlap(tri, (0.5, 0.5, 1, 1))[0] == pytest.approx(1.0)      # rectangle inclus
    assert triangle_rect_overlap(tri, (-1, -1, 10, 10))[0] == pytest.approx(8.0)      # triangle inclus
    assert triangle_rect_overlap(tri, (5, 5, 1, 1))[0] == 0.0                         # disjoints
    assert triangle_rect_overlap(tri, (0, 0, 2, 4))[0] == pytest.approx(6.0)
    assert triangle_rect_overlap(tri, (4, 0, 1, 1))[0] == pytest.approx(0.0)          # un sommet seulement
    square = np.array([[[0, 0], [10, 0], [10, 10]], [[0, 0], [10, 10], [0, 10]]], dtype=float)
    assert triangle_rect_overlap(square, (2.3, 1.7, 3.1, 6.2)).sum() == pytest.approx(3.1 * 6.2, rel=1e-14)
    rng = np.random.default_rng(0)                  # contre un tirage de Monte-Carlo
    T = rng.uniform(0, 10, size=(5, 3, 2))
    R = (2.0, 3.0, 4.0, 2.5)
    pts = rng.uniform(0, 10, size=(400_000, 2))
    in_r = (pts[:, 0] >= 2) & (pts[:, 0] <= 6) & (pts[:, 1] >= 3) & (pts[:, 1] <= 5.5)
    for t, a in zip(T, triangle_rect_overlap(T, R)):
        d = [(t[(i + 1) % 3, 0] - t[i, 0]) * (pts[:, 1] - t[i, 1]) - (t[(i + 1) % 3, 1] - t[i, 1]) * (pts[:, 0] - t[i, 0])
             for i in range(3)]
        inside = (np.all([x >= 0 for x in d], axis=0) | np.all([x <= 0 for x in d], axis=0))
        assert abs(100 * np.mean(inside & in_r) - a) < 0.1
