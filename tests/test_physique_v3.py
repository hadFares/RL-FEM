"""T2 : composants, convection variable et récompense v3 (docs/plan_complexification.md, §2 et T2)."""

import math
from dataclasses import replace

import numpy as np
import pytest
from skfem import Basis, BilinearForm, ElementTriP0, ElementTriP1, FacetBasis, LinearForm, solve
from skfem.helpers import dot, grad

import env
from assembly import LENGTH_UNIT, Assembly, Component, Plate, upstream_corner
from config import load_config, with_n_range
from generator import generate_assembly
from heat import assemble_heat, heat_balance, source_density, to_skfem
from mesh import build_mesh, level_sizes

CFG = load_config()
SIZES = level_sizes(CFG)
L = len(SIZES)
SEEDS = range(10_000_100, 10_000_120)   # graines des tests, disjointes de celles de la v3


def _solve(assembly, levels):
    mesh = build_mesh(assembly, levels, SIZES)
    problem = assemble_heat(assembly, mesh)
    return mesh, problem, solve(problem.A, problem.b)


def _actions(n, seed):
    """Chaque action uniforme (« un nœud » compris) et 10 actions mélangées tirées au hasard."""
    rng = np.random.default_rng(seed)
    return [[lv] * n for lv in range(L)] + [rng.integers(L, size=n).tolist() for _ in range(10)]


@pytest.fixture(scope="module")
def vingt():
    """20 assemblages v3 et, pour chacun, les termes bruts de chaque action uniforme."""
    out = []
    for s in SEEDS:
        asm = generate_assembly(s, CFG["generateur"])
        ref = env.reference(asm, CFG, disk=False)
        out.append((asm, [env.raw_terms(asm, [lv] * len(asm.plates), ref, SIZES) for lv in range(L)]))
    return out


@pytest.mark.parametrize("seed", [SEEDS[0], SEEDS[1]])
def test_puissance_injectee_et_bilan(seed):
    asm = generate_assembly(seed, CFG["generateur"])
    P = asm.total_power
    for levels in _actions(len(asm.plates), seed):
        mesh, problem, T = _solve(asm, levels)
        bal = heat_balance(asm, problem, T)
        assert bal["injected"] == pytest.approx(P, rel=1e-12), levels
        assert bal["faces"] + bal["edges"] == pytest.approx(bal["injected"], rel=1e-10), levels


def test_source_au_prorata_des_aires():
    """Un composant à cheval sur des triangles : chaque triangle reçoit sa part d'aire."""
    asm = generate_assembly(SEEDS[2], CFG["generateur"])
    mesh = build_mesh(asm, [L - 1] * len(asm.plates), SIZES)       # « un nœud » : gros triangles
    q = source_density(asm, mesh)
    tri = mesh.nodes[mesh.triangles]
    u, v = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    area_m2 = 0.5 * np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) * LENGTH_UNIT**2
    assert (q * area_m2).sum() == pytest.approx(asm.total_power, rel=1e-12)
    assert np.all(q >= 0) and np.all(q[~np.isin(mesh.piece, [c.plate for c in asm.components])] == 0)


def _ancienne_formulation(assembly, mesh, source, power):
    """Implémentation de référence de la v2 : q uniforme sur la plaque source, h uniforme."""
    m = to_skfem(mesh)
    k = np.array([p.k for p in assembly.plates])
    e = np.array([p.e for p in assembly.plates]) * LENGTH_UNIT
    p = assembly.plates[source]
    q = np.zeros(len(assembly.plates))
    q[source] = power / (p.width * p.height * LENGTH_UNIT**2)
    h, T_inf = assembly.h0, assembly.T_inf
    basis = Basis(m, ElementTriP1())
    p0 = basis.with_element(ElementTriP0())
    ke, qf = p0.interpolate((k * e)[mesh.piece]), p0.interpolate(q[mesh.piece])
    A = BilinearForm(lambda u, v, w: w.ke * dot(grad(u), grad(v)) + 2.0 * h * u * v).assemble(basis, ke=ke)
    b = LinearForm(lambda v, w: (w.q + 2.0 * h * T_inf) * v).assemble(basis, q=qf)
    eb = FacetBasis(m, ElementTriP1(), facets=m.boundary_facets())
    ee = eb.with_element(ElementTriP0()).interpolate(e[mesh.piece])
    A = A + BilinearForm(lambda u, v, w: h * w.e * u * v).assemble(eb, e=ee)
    b = b + LinearForm(lambda v, w: h * w.e * T_inf * v).assemble(eb, e=ee)
    return solve(A, b)


@pytest.mark.parametrize("level", [0, 2, L - 1])
def test_cas_de_controle_ancienne_formulation(level):
    """Un composant couvrant exactement une plaque, h0 constant (s0 infini) : même champ que la v2."""
    base = generate_assembly(SEEDS[3], with_n_range(CFG, (4, 4))["generateur"])
    src = next(i for i, p in enumerate(base.plates) if p.k >= 1.0)
    p = base.plates[src]
    comp = Component(x=p.x, y=p.y, width=p.width, height=p.height, power=1.7, T_crit=60.0, plate=src)
    asm = replace(base, components=[comp], s0=math.inf)
    mesh, problem, T = _solve(asm, [level] * len(asm.plates))
    T_old = _ancienne_formulation(asm, mesh, src, 1.7)
    assert np.abs(T - T_old).max() <= 1e-10 * (T_old.max() - asm.T_inf)


def test_h_decroit_le_long_de_l_ecoulement():
    asm = generate_assembly(SEEDS[4], CFG["generateur"])
    corners = [(p.x + a * p.width, p.y + b * p.height) for p in asm.plates for a in (0, 1) for b in (0, 1)]
    d = np.array(asm.flow_direction)
    s = (np.array(corners) - np.array(asm.x0)) @ d
    assert s.min() == pytest.approx(0.0, abs=1e-9) and asm.x0 == upstream_corner(asm.plates, asm.flow_angle)
    h = asm.h(*np.array(corners).T)
    assert np.all(h <= asm.h0 + 1e-12) and h[np.argmin(s)] == pytest.approx(asm.h0)
    order = np.argsort(s)
    assert np.all(np.diff(h[order]) <= 1e-12)
    assert asm.h(asm.x0[0] + 3 * asm.s0 * d[0], asm.x0[1] + 3 * asm.s0 * d[1]) == pytest.approx(asm.h0 / 2)


def test_sans_composant_temperature_ambiante():
    asm = replace(generate_assembly(SEEDS[5], CFG["generateur"]), components=[])
    _, _, T = _solve(asm, [1] * len(asm.plates))
    np.testing.assert_allclose(T, asm.T_inf, atol=1e-9)


def test_plaque_tres_conductrice_bilan_global():
    """Plaque quasi isotherme, h uniforme : P = (T - T_inf)(2 h S + h e Per)."""
    w, ht, e = 40, 20, 3
    plate = Plate(x=10, y=10, width=w, height=ht, k=1e6, e=e)
    comp = Component(x=20, y=15, width=5, height=4, power=2.0, T_crit=80.0, plate=0)
    asm = Assembly(plates=[plate], components=[comp], T_inf=25.0, h0=20.0, s0=math.inf, flow_angle=0.3,
                   x0=upstream_corner([plate], 0.3))
    _, _, T = _solve(asm, [1])
    S, Per = w * ht * LENGTH_UNIT**2, 2 * (w + ht) * LENGTH_UNIT
    assert np.ptp(T) < 1e-3
    assert T.mean() == pytest.approx(25.0 + 2.0 / (2 * 20.0 * S + 20.0 * e * LENGTH_UNIT * Per), rel=1e-6)


def test_tout_au_niveau_0_donne_moins_alpha():
    asm = generate_assembly(SEEDS[6], CFG["generateur"])
    r, tps, err, seuil = env.reward(asm, [0] * len(asm.plates), CFG)
    assert r == -CFG["recompense"]["alpha"] and tps == 1.0 and err == 0.0 and seuil == 0.0


def test_maxima_des_composants():
    """M^f : maximum de T_f sur les nœuds du rectangle ; centre interpolé s'il n'y en a aucun."""
    asm = generate_assembly(SEEDS[7], CFG["generateur"])
    ref = env.reference(asm, CFG, disk=False)
    for c, idx, M in zip(asm.components, ref.comp_nodes, ref.Mf):
        assert len(idx) > 0
        x, y, w, h = c.rect
        pts = ref.nodes[idx]
        assert np.all((pts[:, 0] >= x - 1e-9) & (pts[:, 0] <= x + w + 1e-9))
        assert np.all((pts[:, 1] >= y - 1e-9) & (pts[:, 1] <= y + h + 1e-9))
        assert M == ref.T[idx].max()
    tiny = Component(x=asm.components[0].x + 0.3, y=asm.components[0].y + 0.3, width=0.01, height=0.01,
                     power=0.0, T_crit=50.0, plate=asm.components[0].plate)
    sol = env.solve_levels(asm, [0] * len(asm.plates), SIZES)
    no_node = env.nodes_in_rect(sol.nodes, tiny.rect)
    assert len(no_node) == 0
    centre = env.component_maxima(replace(asm, components=[tiny]), sol, [no_node], sol.T)[0]
    assert sol.T.min() <= centre <= sol.T.max()


def test_err_croit_avec_le_niveau(vingt):
    """Err(tout l) < Err(tout l+1) dans au moins 90 % des paires (l, l+1) sur 20 assemblages."""
    croit = [terms[lv + 1][1] > terms[lv][1] for _, terms in vingt for lv in range(L - 1)]
    assert np.mean(croit) >= 0.9, f"{np.mean(croit):.0%} des paires"


def test_nombre_de_noeuds_decroit_strictement(vingt):
    for asm, terms in vingt:
        N = [t[0] for t in terms]
        assert all(a > b for a, b in zip(N, N[1:])), (asm.seed, N)
