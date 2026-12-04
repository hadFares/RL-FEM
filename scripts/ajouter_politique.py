"""Ajoute une politique à une seule résolution (MLP, ...) à results/v3/planificateur.json.

Mêmes mesures que la ligne « rl » de scripts/comparer_planificateur.py (one_resolution : action
résolue et chronométrée, qualité mesurée avec la référence), sans refaire le planificateur.
Les actions viennent d'un fichier JSON {"graine": [niveau par plaque]}.

Lancer avec : uv run python scripts/ajouter_politique.py --nom mlp --actions fichier.json [--processus 4]
puis : uv run python scripts/figure_comparaison.py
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

from comparer_planificateur import log, one_resolution, summarize, timed_reference  # noqa: E402
from config import load_config, results_dir  # noqa: E402
from problem.generator import generate_assembly  # noqa: E402
from problem.mesh import level_sizes  # noqa: E402


def evaluate_task(args) -> tuple[int, dict]:
    seed, cfg, action = args
    assembly = generate_assembly(seed, cfg["generateur"])
    sizes = level_sizes(cfg)
    ref, _ = timed_reference(assembly, sizes)
    return seed, one_resolution(assembly, action, sizes, ref, ref.info(assembly), cfg["recompense"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nom", required=True, help="clé ajoutée à chaque assemblage (ex. mlp)")
    p.add_argument("--actions", type=Path, required=True)
    p.add_argument("--processus", type=int, default=4)
    args = p.parse_args()

    cfg = load_config()
    path = results_dir(cfg) / "planificateur.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    actions = json.loads(args.actions.read_text(encoding="utf-8"))
    rows = {r["graine"]: r for r in data["assemblages"]}
    missing = [s for s in rows if str(s) not in actions]
    if missing:
        raise SystemExit(f"actions manquantes pour {len(missing)} graines (ex. {missing[:3]})")

    tasks = [(s, cfg, actions[str(s)]) for s in rows]
    t0 = time.time()
    with parallel.make_pool(args.processus) as pool:
        for k, (seed, res) in enumerate(pool.imap_unordered(evaluate_task, tasks), 1):
            rows[seed][args.nom] = res
            if k % 20 == 0 or k == len(tasks):
                log(f"{k}/{len(tasks)} assemblages ({time.time() - t0:.0f} s)")

    resume = summarize(data["assemblages"], level_sizes(cfg))
    resume[args.nom] = summarize([{**r, "rl": r[args.nom]} for r in data["assemblages"]], level_sizes(cfg))["rl"]
    data["resume"] = resume
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    s = resume[args.nom]
    log(f"{args.nom} : r moyen {s['r']:.4f}, Err {s['err_K']:.3f} K, manqués {s['manques']}, écrit dans {path}")


if __name__ == "__main__":
    main()
