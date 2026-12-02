"""Vérifications de l'environnement de récompense (src/env.py).

Lancer avec : uv run pytest tests/test_env_unitaire.py
"""

from dataclasses import replace

import numpy as np
import pytest
from skfem import solve

import env
from config import load_config, with_n_range
from generator import generate_assembly
from heat import LENGTH_UNIT, assemble_heat
from mesh import build_mesh, level_sizes

CFG = load_config()
SIZES = level_sizes(CFG)
LAST = len(SIZES) - 1  # « un nœud »


@pytest.fixture(scope="module")
def asm():
    return generate_assembly(10_000_300, with_n_range(CFG, (3, 3))["generateur"])


def test_interpolation_reproduit_un_champ_affine(asm):
    """Le P1 reproduit exactement une fonction affine, quel que soit le triangle trouvé."""
    ref = env.reference(asm, CFG, disk=False)
    sol = env.solve_levels(asm, [1, LAST, 1], SIZES)
    affine = lambda p: 3.0 + 0.2 * p[:, 0] - 0.7 * p[:, 1]  # noqa: E731
    sol.T = affine(sol.nodes)
    np.testing.assert_allclose(env.interpolate_on(sol, ref), affine(ref.nodes), atol=1e-9)


def test_interpolation_egale_probes(asm):
    """Même résultat que basis.probes de scikit-fem."""
    ref = env.reference(asm, CFG, disk=False)
    m = build_mesh(asm, [2] * 3, SIZES)
    p = assemble_heat(asm, m)
    T = solve(p.A, p.b)
    sol = env.Solution(m.nodes, m.triangles, m.piece, T, [np.unique(m.triangles[m.piece == i]) for i in range(3)])
    expected = p.basis.probes(ref.nodes.T * LENGTH_UNIT) @ T
    np.testing.assert_allclose(env.interpolate_on(sol, ref), expected, rtol=1e-10)


def test_cache_distingue_les_assemblages(tmp_path, monkeypatch):
    """Même graine, autre contenu : autre référence, en mémoire comme sur disque."""
    import config
    monkeypatch.setattr(config, "ROOT", tmp_path)
    a = generate_assembly(7, with_n_range(CFG, (3, 3))["generateur"])
    b = generate_assembly(7, with_n_range(CFG, (4, 4))["generateur"])
    c = replace(a, T_inf=a.T_inf + 5.0)
    ra, rb, rc = (env.reference(x, CFG) for x in (a, b, c))
    assert len(ra.piece_nodes) == 3 and len(rb.piece_nodes) == 4
    assert rc.T.mean() == pytest.approx(ra.T.mean() + 5.0)
    env._REF_CACHE.clear()
    ra_disque = env.reference(a, CFG)                     # relue sur disque
    np.testing.assert_array_equal(ra_disque.T, ra.T)
    assert all(np.array_equal(x, y) for x, y in zip(ra_disque.comp_nodes, ra.comp_nodes))
    assert len(list((tmp_path / "results" / "cache").rglob("*.npz"))) == 3


def test_termes_pour_une_action_melangee(asm):
    ref = env.reference(asm, CFG, disk=False)
    N, err_K, Mg = env.raw_terms(asm, [0, LAST, 1], ref, SIZES)
    info = ref.info(asm)
    tps, err, seuil = env.reward_terms(N, err_K, Mg, info, CFG["recompense"])
    assert 0 < tps < 1 and err > 0 and 0 <= seuil <= 1
    assert N < info.N_f and Mg.shape == (len(asm.components),)
    assert err == pytest.approx(err_K / info.dT_f)
