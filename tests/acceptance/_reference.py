"""Récompense de référence, écrite directement à partir de docs/recompense.md (§9) et
des choix NV01, NV04, NV05 des consignes. Sert seulement à vérifier src/env.py.

M_i est le maximum du champ P1 sur la pièce i, donc le maximum sur les nœuds des
triangles de la pièce, dans le maillage où le champ est calculé.
"""

import numpy as np
from skfem import solve

from assembly import LENGTH_UNIT
from heat import assemble_heat
from mesh import FINE, build_mesh


def _solve(assembly, levels):
    mesh = build_mesh(assembly, list(levels))
    problem = assemble_heat(assembly, mesh)
    return mesh, problem, solve(problem.A, problem.b)


def _nodes_of_piece(mesh, i):
    return np.unique(mesh.triangles[mesh.piece == i])


def reference_reward(assembly, levels, c):
    n = len(assembly.plates)
    mf, _, Tf = _solve(assembly, [FINE] * n)
    mg, pg, Tg = _solve(assembly, levels)

    tps = (len(mg.nodes) / len(mf.nodes)) ** 1.5

    # T_g évalué aux nœuds fins (coordonnées en mètres, comme heat.to_skfem)
    Tg_on_fine = pg.basis.probes(mf.nodes.T * LENGTH_UNIT) @ Tg
    pieces_f = [_nodes_of_piece(mf, i) for i in range(n)]
    err = float(np.mean([np.abs(Tf[idx] - Tg_on_fine[idx]).mean() for idx in pieces_f]))

    def S(T):
        return 1.0 / (1.0 + np.exp(-(T - (assembly.T_crit - c["delta_K"])) / c["tau_K"]))

    Mf = np.array([Tf[idx].max() for idx in pieces_f])
    Mg = np.array([Tg[_nodes_of_piece(mg, i)].max() for i in range(n)])
    seuil = float(np.abs(S(Mg) - S(Mf)).sum())

    r = -(c["alpha"] * tps + c["beta"] * err + c["gamma"] * seuil)
    return r, tps, err, seuil
