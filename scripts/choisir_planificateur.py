"""Choix du meilleur planificateur et du meilleur uniforme sur les assemblages de calibration.

Critère : r effectif moyen = -(alpha Tps_cumulé + beta Err + gamma Seuil), où Tps_cumulé compte
toutes les résolutions de la méthode (la recherche entière pour le planificateur, une seule pour un
uniforme). Les variantes du planificateur : départ (un nœud, 8 mm) x budget (5, 10, 20, 40). Le
mode sans budget est écarté d'office : sur le test, son Tps cumulé médian dépasse 4 fois le
maillage fin (results/v3/planificateur.json).

Graines "calibration" de config/v3.json (jamais celles du test). Écrit
results/v3/choix_planificateur.json, lu par scripts/figure_comparaison.py.
Lancer avec : uv run python scripts/choisir_planificateur.py [--nombre 100] [--processus 4]
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import parallel  # noqa: E402,F401  (un seul fil BLAS, avant numpy)

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

from comparer_planificateur import STARTS, one_resolution, quality, timed_reference  # noqa: E402
from config import load_config, results_dir  # noqa: E402
from problem.generator import generate_assembly  # noqa: E402
from problem.mesh import REFERENCE_LEVEL, level_names, level_sizes  # noqa: E402
from baselines.planificateur import BUDGETS, plan, start_level  # noqa: E402


def effective_r(e: dict, rc: dict) -> float:
    return -(rc["alpha"] * e["tps_cumule"] + rc["beta"] * e["err"] + rc["gamma"] * e["seuil"])


def calibration_task(args) -> dict:
    """Pour un pool : args = (graine, cfg) -> {variante: r effectif}."""
    seed, cfg = args
    assembly = generate_assembly(seed, cfg["generateur"])
    sizes, rc = level_sizes(cfg), cfg["recompense"]
    ref, _ = timed_reference(assembly, sizes)
    info = ref.info(assembly)
    N_f = len(ref.nodes)
    out, cache = {}, {}
    for start in STARTS:
        for budget in BUDGETS:
            res = plan(assembly, cfg, budget, cache, start=start_level(cfg, start))
            e = quality(assembly, cache[res.action].sol, ref, info, rc)
            e["tps_cumule"] = sum((N / N_f) ** rc["exposant_tps"] for N, _ in res.resolutions.values())
            out[f"planificateur|{start}|{budget}"] = effective_r(e, rc)
    names = level_names(sizes)
    for lv in range(len(sizes)):
        if lv != REFERENCE_LEVEL:
            e = one_resolution(assembly, [lv] * len(assembly.plates), sizes, ref, info, rc)
            out[f"uniforme|{names[lv]}"] = effective_r(e, rc)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nombre", type=int, default=100)
    p.add_argument("--processus", type=int, default=4)
    args = p.parse_args()

    cfg = load_config()
    seeds = list(range(*cfg["graines"]["calibration"]))[:args.nombre]
    rows, t0 = [], time.time()
    with parallel.make_pool(args.processus) as pool:
        for k, row in enumerate(pool.imap_unordered(calibration_task, [(s, cfg) for s in seeds]), 1):
            rows.append(row)
            if k % 20 == 0 or k == len(seeds):
                print(time.strftime("%H:%M:%S"), f"{k}/{len(seeds)} assemblages ({time.time() - t0:.0f} s)", flush=True)
    means = {v: float(np.mean([r[v] for r in rows])) for v in rows[0]}
    best = lambda kind: max((v for v in means if v.startswith(kind)), key=means.get)  # noqa: E731
    _, start, budget = best("planificateur").split("|")
    out = {"graines": [seeds[0], seeds[-1]], "assemblages": len(rows), "critere": "r effectif moyen",
           "r_effectif_moyen": dict(sorted(means.items(), key=lambda kv: -kv[1])),
           "meilleur_planificateur": {"depart": start, "budget": int(budget)},
           "meilleur_uniforme": best("uniforme").split("|")[1]}
    path = results_dir(cfg) / "choix_planificateur.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
