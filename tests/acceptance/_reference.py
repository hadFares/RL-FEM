"""Récompense v3 de référence, écrite directement à partir de la section 2 du plan
(docs/plan_complexification.md), indépendamment de src/env.py. Sert seulement à le vérifier.

T_g est évalué aux nœuds de référence avec basis.probes de scikit-fem, par paquets de 256 points
(en un seul appel, probes alloue un tableau (2, triangles, points)).
"""

import numpy as np
from skfem import solve

from assembly import LENGTH_UNIT
from heat import assemble_heat
from mesh import build_mesh


def _solve(assembly, levels, sizes):
    mesh = build_mesh(assembly, list(levels), sizes)
    problem = assemble_heat(assembly, mesh)
    return mesh, problem, solve(problem.A, problem.b)


def _probe(problem, T, points_mm):
    pts = np.asarray(points_mm, dtype=float).T * LENGTH_UNIT
    return np.concatenate([problem.basis.probes(pts[:, s:s + 256]) @ T for s in range(0, pts.shape[1], 256)])


def reference_reward(assembly, levels, cfg, sizes):
    c = cfg["recompense"]
    n = len(assembly.plates)
    mf, pf, Tf = _solve(assembly, [0] * n, sizes)
    mg, pg, Tg = _solve(assembly, levels, sizes)

    tps = (len(mg.nodes) / len(mf.nodes)) ** 1.5
    Tg_on_f = _probe(pg, Tg, mf.nodes)
    dT_f = Tf.max() - assembly.T_inf
    pieces = [np.unique(mf.triangles[mf.piece == i]) for i in range(n)]
    err = float(np.mean([np.abs(Tf[idx] - Tg_on_f[idx]).mean() for idx in pieces])) / dT_f

    def S(T, T_crit):
        return 1.0 / (1.0 + np.exp(-(T - (T_crit - c["delta_K"])) / c["tau_K"]))

    seuils = []
    for comp in assembly.components:
        x, y, w, h = comp.rect
        inside = ((mf.nodes[:, 0] >= x - 1e-9) & (mf.nodes[:, 0] <= x + w + 1e-9)
                  & (mf.nodes[:, 1] >= y - 1e-9) & (mf.nodes[:, 1] <= y + h + 1e-9))
        if inside.any():
            Mf, Mg = Tf[inside].max(), Tg_on_f[inside].max()
        else:
            Mf, Mg = _probe(pf, Tf, [comp.center])[0], _probe(pg, Tg, [comp.center])[0]
        seuils.append(abs(S(Mg, comp.T_crit) - S(Mf, comp.T_crit)))
    seuil = float(np.mean(seuils))

    r = -(c["alpha"] * tps + c["beta"] * err + c["gamma"] * seuil)
    return r, tps, err, seuil
