"""Statistiques du générateur v3 sur le jeu d'entraînement : diamètres des graphes de contact
(K >= diamètre max), n, composants, temps de génération. Écrit results/v3/graphes.json.

Lancer avec : uv run python scripts/graphes.py
"""

import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import load_config, physics_hash, results_dir  # noqa: E402
from problem.generator import generate_assembly  # noqa: E402
from learning.graph import adjacency, diameter  # noqa: E402

cfg = load_config()
diam, sizes, comps, times = Counter(), Counter(), Counter(), []
for s in range(*cfg["graines"]["entrainement"]):
    t0 = time.perf_counter()
    asm = generate_assembly(s, cfg["generateur"])
    times.append(time.perf_counter() - t0)
    diam[diameter(adjacency(asm))] += 1
    sizes[len(asm.plates)] += 1
    comps[len(asm.components)] += 1

out = {
    "empreinte_physique": physics_hash(cfg),
    "graines": cfg["graines"]["entrainement"],
    "n_assemblages": len(times),
    "K": cfg["K"],
    "diametre_max": max(diam),
    "repartition_diametres": {str(d): diam[d] for d in sorted(diam)},
    "repartition_n": {str(n): sizes[n] for n in sorted(sizes)},
    "repartition_composants": {str(m): comps[m] for m in sorted(comps)},
    "temps_generation_moyen_s": sum(times) / len(times),
    "temps_generation_max_s": max(times),
}
path = results_dir(cfg) / "graphes.json"
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=2))
