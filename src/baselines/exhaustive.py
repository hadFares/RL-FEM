"""Recherche exhaustive sur les L^n actions d'un assemblage (L niveaux de maillage, n plaques).

Une action est un niveau par plaque ; all_actions les range dans l'ordre lexicographique, ce
qui revient à écrire leur rang en base L (action_index). Sert à valider l'oracle à petit n
(T5) : une table garde les termes bruts de chaque action, et la récompense s'en déduit pour
n'importe quels poids.
"""

import itertools

import numpy as np

from problem import env
from problem.assembly import Assembly
from config import load_config
from problem.mesh import level_sizes


def all_actions(n: int, L: int) -> np.ndarray:
    """Les L^n actions, une par ligne, dans l'ordre lexicographique (niveaux 0 à L - 1)."""
    return np.array(list(itertools.product(range(L), repeat=n)), dtype=int).reshape(-1, n)


def action_index(levels, L: int) -> int:
    """Rang d'une action dans all_actions(n, L) (écriture en base L)."""
    idx = 0
    for lv in levels:
        lv = int(lv)
        if not 0 <= lv < L:
            raise ValueError(f"niveau {lv} hors de [0, {L})")
        idx = L * idx + lv
    return idx


def evaluate_all(assembly: Assembly, cfg: dict | None = None, disk: bool = True) -> dict:
    """Termes bruts de chaque action : N, err_K (L^n,), Mg (L^n, m), et l'Info de l'assemblage."""
    cfg = cfg or load_config()
    ref = env.reference(assembly, cfg, disk=disk)
    sizes = level_sizes(cfg)
    acts = all_actions(len(assembly.plates), len(sizes))
    rows = [env.raw_terms(assembly, a, ref, sizes) for a in acts]
    return {"seed": assembly.seed, "actions": acts, "N": np.array([r[0] for r in rows]),
            "err_K": np.array([r[1] for r in rows]), "Mg": np.array([r[2] for r in rows]),
            "info": ref.info(assembly)}


def rewards(table: dict, rc: dict) -> np.ndarray:
    """r de chaque action d'une table de evaluate_all, avec les poids rc (section "recompense")."""
    tps, err, seuil = env.reward_terms(table["N"], table["err_K"], table["Mg"], table["info"], rc)
    return env.combine(tps, err, seuil, rc)


def optimum(assembly: Assembly, cfg: dict | None = None) -> tuple[list[int], float]:
    """Meilleure action et sa récompense."""
    cfg = cfg or load_config()
    table = evaluate_all(assembly, cfg, disk=False)
    r = rewards(table, cfg["recompense"])
    best = int(np.argmax(r))
    return table["actions"][best].tolist(), float(r[best])


def evaluate_all_task(args):
    """Pour un pool : args = (assemblage, cfg)."""
    assembly, cfg = args
    return evaluate_all(assembly, cfg)
