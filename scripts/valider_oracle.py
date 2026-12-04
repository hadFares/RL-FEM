"""T5 : validation de l'oracle contre la recherche exhaustive à petit n, et coût à n = 12.

1. 20 assemblages à n = 5 (graines validation_oracle, générateur v3 avec n = 5), L niveaux :
   les L^5 actions de chacun sont résolues (tables exhaustives, dans le cache des termes), puis
   l'oracle est lancé pour chaque réglage de la grille de poids de T7, sans nouvelle résolution.
   Critères (réglage de départ de config/v3.json) : au moins 90 % de la marge exhaustive au-dessus
   du meilleur uniforme, optimum exact dans au moins 70 % des cas.
2. Coût de l'oracle à n = 12 : 16 assemblages hors des plages v3 (graines 9 000 000 et
   suivantes), réglage de départ ; part des cas où un seul départ uniforme suffirait.

Écrit results/v3/validation_oracle.json (et .log).
Lancer avec : uv run python scripts/valider_oracle.py [--processus 7] [--sans-n12]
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

from config import load_config, physics_hash, results_dir, with_n_range  # noqa: E402
from baselines.exhaustive import all_actions  # noqa: E402
from problem.generator import generate_assembly  # noqa: E402
from baselines.oracle import Evaluator, run_oracle, weight_name, weight_settings  # noqa: E402


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def validate(cfg, pool):
    cfg5 = with_n_range(cfg, (5, 5))
    seeds = range(*cfg["graines"]["validation_oracle"])
    ev = Evaluator(cfg5, pool)
    keys = ev.add([generate_assembly(s, cfg5["generateur"]) for s in seeds])
    acts = [tuple(a) for a in all_actions(5, ev.L)]
    t0 = time.time()
    n_new = ev.ensure((k, a) for k in keys for a in acts)
    ev.save()
    log(f"tables exhaustives : {len(keys)} x {len(acts)} actions, {n_new} résolutions, {time.time() - t0:.0f} s")
    settings = weight_settings(cfg["recompense"])
    res = run_oracle(ev, keys, settings)
    out = {}
    for name, rc in settings.items():
        r_all = {k: ev.rewards(k, acts, rc) for k in keys}
        r_opt = np.array([r_all[k].max() for k in keys])
        unif = np.array([[r_all[k][acts.index(tuple([lv] * 5))] for lv in range(ev.L)] for k in keys])
        best = int(unif.mean(0).argmax())
        r_orc = np.array([res[(k, name)]["r"] for k in keys])
        gap = r_opt.mean() - unif[:, best].mean()
        out[name] = {
            "beta": rc["beta"], "gamma": rc["gamma"], "meilleur_uniforme": best,
            "r_optimum": float(r_opt.mean()), "r_meilleur_uniforme": float(unif[:, best].mean()),
            "r_oracle": float(r_orc.mean()),
            "part_de_la_marge": float((r_orc.mean() - unif[:, best].mean()) / gap) if gap > 0 else 1.0,
            "optimum_exact": float(np.mean(r_orc >= r_opt - 1e-12)),
            "ecart_max_a_l_optimum": float((r_opt - r_orc).max()),
            "resolutions_moyennes": float(np.mean([res[(k, name)]["resolutions"] for k in keys])),
            "pas_moyens": float(np.mean([np.mean(res[(k, name)]["pas"]) for k in keys])),
        }
        log(f"{name} : part de la marge {out[name]['part_de_la_marge']:.1%}, optimum exact "
            f"{out[name]['optimum_exact']:.0%}, {out[name]['resolutions_moyennes']:.0f} résolutions")
    return {"graines": cfg["graines"]["validation_oracle"], "n": 5, "L": ev.L, "actions_par_assemblage": len(acts),
            "empreinte_physique": physics_hash(cfg5), "reglages": out}


def cost_n12(cfg, pool):
    """Oracle au réglage de départ sur 16 assemblages à n = 10–12 : résolutions, pas, départs."""
    ev = Evaluator(cfg, pool)
    keys = ev.add([generate_assembly(s, cfg["generateur"]) for s in range(9_000_000, 9_000_016)])
    rc = cfg["recompense"]
    name = weight_name(rc["beta"], rc["gamma"])
    t0, n0 = time.time(), ev.computed
    res = run_oracle(ev, keys, {name: rc}, log=log)
    per = [res[(k, name)]["resolutions"] for k in keys]
    L = ev.L
    alone = {}
    for lv in range(L):
        finals = [res[(k, name)]["finals"][tuple([lv] * len(ev.asm[k].plates))] for k in keys]
        r_alone = np.array([ev.rewards(k, [f], rc)[0] for k, f in zip(keys, finals)])
        r_orc = np.array([res[(k, name)]["r"] for k in keys])
        alone[str(lv)] = {"egal_oracle": float(np.mean(np.isclose(r_alone, r_orc, atol=1e-12))),
                          "perte_moyenne_r": float(np.mean(r_orc - r_alone))}
    return {"graines": [9_000_000, 9_000_016], "reglage": name,
            "resolutions_moyennes": float(np.mean(per)), "resolutions_min_max": [int(min(per)), int(max(per))],
            "pas_moyens": float(np.mean([np.mean(res[(k, name)]["pas"]) for k in keys])),
            "pas_max": int(max(max(res[(k, name)]["pas"]) for k in keys)),
            "optima_locaux_distincts_moyens": float(np.mean([len(set(res[(k, name)]["finals"].values())) for k in keys])),
            "depart_gagnant": {str(lv): int(sum(res[(k, name)]["depart"][0] == lv for k in keys)) for lv in range(L)},
            "depart_seul": alone,
            "resolutions_nouvelles_ce_lancement": ev.computed - n0, "duree_s_ce_lancement": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processus", type=int)
    ap.add_argument("--sans-n12", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    path = results_dir(cfg) / "validation_oracle.json"
    out = {}
    if args.sans_n12 and path.exists():          # garder la mesure à n = 12 et l'ancienne validation
        old = json.loads(path.read_text(encoding="utf-8"))
        out = {k: v for k, v in old.items() if k != "validation_n5"}
        if old["validation_n5"]["empreinte_physique"] != physics_hash(with_n_range(cfg, (5, 5))):
            out.setdefault("validations_precedentes", []).append(old["validation_n5"])
    with parallel.make_pool(args.processus or cfg["budget"]["processus"]) as pool:
        out["validation_n5"] = validate(cfg, pool)
        if not args.sans_n12:
            out["cout_n12"] = cost_n12(cfg, pool)
            log(json.dumps(out["cout_n12"], indent=1))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    log(f"écrit {path}")


if __name__ == "__main__":
    main()
