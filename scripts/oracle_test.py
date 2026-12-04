"""T8 : références fines des assemblages d'entraînement et de test, puis oracle (départs
uniformes, poids gelés) sur les assemblages de test. Le départ « action de la GNN » est ajouté
en T11 (src/evaluation/evaluate.py), qui relit le cache des termes.

Départs uniformes : --departs 1,2,3 (ND09 : ces trois départs retrouvent l'oracle complet sur 98 %
des assemblages de calibration, perte 0,01 % de la marge ; par défaut, les L départs du plan).

Lancer avec : uv run python scripts/oracle_test.py [--processus 10] [--departs 1,2,3]
Écrit results/v3/oracle_test.json.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import parallel  # noqa: E402,F401  (un seul fil BLAS, avant numpy)

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

from config import load_config, physics_hash, results_dir  # noqa: E402
from problem.generator import generate_assembly  # noqa: E402
from baselines.oracle import Evaluator, run_oracle  # noqa: E402


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processus", type=int)
    ap.add_argument("--departs", default=None, help="niveaux des départs uniformes, ex. 1,2,3")
    args = ap.parse_args()
    starts = [int(x) for x in args.departs.split(",")] if args.departs else None
    cfg = load_config()
    if "gel" not in cfg or cfg["gel"]["empreinte_physique"] != physics_hash(cfg):
        raise SystemExit("la configuration doit être gelée (T7) avant T8")
    g = cfg["graines"]
    out = {"empreinte_physique": physics_hash(cfg), "departs_uniformes": starts}
    with parallel.make_pool(args.processus or cfg["budget"]["processus"]) as pool:
        ev = Evaluator(cfg, pool)
        t0 = time.time()
        ev.add([generate_assembly(s, cfg["generateur"]) for s in range(*g["entrainement"])])
        test = [generate_assembly(s, cfg["generateur"]) for s in range(*g["test"])]
        keys = ev.add(test)
        out["duree_references_s"] = time.time() - t0
        log(f"références : {len(ev.asm)} assemblages, {out['duree_references_s']:.0f} s")
        t0, n0 = time.time(), ev.computed
        res = run_oracle(ev, keys, {"gel": cfg["recompense"]}, log=log, uniform_starts=starts)
        out["duree_oracle_s"], out["resolutions_oracle"] = time.time() - t0, ev.computed - n0
        out["resolutions_moyennes"] = float(np.mean([res[(k, "gel")]["resolutions"] for k in keys]))
        out["oracle"] = {str(a.seed): {"action": list(res[(k, "gel")]["action"]), "r": res[(k, "gel")]["r"],
                                       "depart": list(res[(k, "gel")]["depart"]),
                                       "resolutions": res[(k, "gel")]["resolutions"]}
                         for a, k in zip(test, keys)}
    path = results_dir(cfg) / "oracle_test.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    log(f"oracle sur le test : {out['resolutions_oracle']} résolutions, {out['duree_oracle_s']:.0f} s -> {path}")


if __name__ == "__main__":
    main()
