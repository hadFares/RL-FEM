"""Tables exhaustives (3^n actions) d'assemblages du jeu d'entraînement, pour l'analyse de la v2.

Les tables gardent Tps, Err, Seuil et M_g de chaque action, et M_f, Delta T_f, T_crit de chaque
assemblage : on peut donc recalculer la récompense pour d'autres poids (ou un autre T_crit) sans
nouvelle résolution. Les références fines sont lues dans results/cache/fine/ quand elles existent.

Lancer avec : uv run python scripts/tables_entrainement.py [--debut 0] [--fin 240] [--processus 8]
Écrit results/cache/tables_train.pkl (repris là où il s'était arrêté).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import parallel  # noqa: E402,F401  (un seul fil BLAS, avant numpy)

import argparse  # noqa: E402
import pickle  # noqa: E402

import env  # noqa: E402
from exhaustive import evaluate_all  # noqa: E402
from generator import generate_assembly  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "cache" / "tables_train.pkl"
FINE_DIR = ROOT / "results" / "cache" / "fine"


def task(args):
    n_range, seed = args
    asm = generate_assembly(tuple(n_range), seed)
    env._FINE_CACHE[env._key(asm)] = env.fine_reference_disk(asm, FINE_DIR)
    return evaluate_all(asm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--debut", type=int, default=0)
    ap.add_argument("--fin", type=int, default=240)
    ap.add_argument("--processus", type=int, default=8)
    args = ap.parse_args()
    cfg = env.load_config()
    tables = pickle.loads(TABLES.read_bytes()) if TABLES.exists() else {}
    todo = [s for s in range(args.debut, args.fin) if s not in tables]
    with parallel.make_pool(args.processus) as pool:
        for k, t in enumerate(pool.imap_unordered(task, [(cfg["n_range"], s) for s in todo]), 1):
            tables[t["seed"]] = t
            if k % 10 == 0 or k == len(todo):
                TABLES.write_bytes(pickle.dumps(tables))
                print(f"tables d'entraînement : {len(tables)} ({k}/{len(todo)} de cette passe)", flush=True)


if __name__ == "__main__":
    main()
