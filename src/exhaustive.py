"""Recherche exhaustive sur les L^n actions d'un assemblage (L niveaux de maillage, n plaques).

Une action est un niveau par plaque ; all_actions les range dans l'ordre lexicographique, ce
qui revient à écrire leur rang en base L (action_index).
"""

import itertools

import numpy as np

import env
from assembly import Assembly
from mesh import level_sizes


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


def evaluate_all(assembly: Assembly, cfg: dict | None = None) -> dict:
    """Termes de la pénalité pour chaque action : tableaux tps, err, seuil (L^n,), Mg (L^n, n)."""
    cfg = cfg or env.load_config()
    ref = env.fine_reference(assembly)
    acts = all_actions(len(assembly.plates), len(level_sizes()))
    rows = [env.components(assembly, a, ref=ref, cfg=cfg) for a in acts]
    return {
        "seed": assembly.seed,
        "actions": acts,
        "tps": np.array([d["tps"] for d in rows]),
        "err": np.array([d["err"] for d in rows]),
        "seuil": np.array([d["seuil"] for d in rows]),
        "Mg": np.array([d["Mg"] for d in rows]),
        "Mf": ref.maxima,
        "N_f": len(ref.nodes),
        "dT_f": float(ref.T.max() - assembly.T_inf),
        "T_crit": assembly.T_crit,
        "T_inf": assembly.T_inf,
    }


def rewards(table: dict, cfg: dict | None = None) -> np.ndarray:
    """r de chaque action d'une table de evaluate_all, avec les poids de cfg."""
    return env.combine(table["tps"], table["err"], table["seuil"], cfg, table.get("dT_f"))


def optimum(assembly: Assembly) -> tuple[list[int], float]:
    """Meilleure action et sa récompense."""
    table = evaluate_all(assembly)
    r = rewards(table)
    best = int(np.argmax(r))
    return table["actions"][best].tolist(), float(r[best])


def evaluate_all_task(args):
    """Pour un pool : args = (n_range, seed)."""
    from generator import generate_assembly
    n_range, seed = args
    return evaluate_all(generate_assembly(tuple(n_range), seed))
