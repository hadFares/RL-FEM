"""Calibration et critère de passage, sur les assemblages de calibration uniquement. Le jeu
de test n'est jamais lu ici.

1. Plausibilité physique (100 assemblages, références fines seulement) : ΔT_f médian dans
   [15, 80] K et 95e centile sous 200 K ; 20 à 50 % des composants au-dessus de leur T_crit ;
   au moins 15 % des composants à moins de 5 K de leur T_crit. Sinon, ajuster la plage de
   puissance, puis celle de ΔT_crit, au plus 3 fois. L'échauffement est linéaire en puissance et
   ces plages ne décalent aucun autre tirage : l'effet d'un ajustement se calcule exactement à
   partir des références, puis il est vérifié en les recalculant.
2. Poids (50 premiers assemblages) : grille β x γ ; pour chaque réglage, oracle (départs
   uniformes) et meilleur uniforme. Admissible si chaque niveau sert dans au moins 3 % des choix
   de l'oracle et si le terme de seuil porte au moins un tiers de la marge. On retient l'admissible
   de plus grande marge relative (à égalité, le plus proche de (30, 2)) ; sans admissible, on
   retire la contrainte sur les niveaux.
3. Critère de passage (mêmes 50 assemblages, poids retenus, H1 et H2 réglés dessus) :
   (a) marge relative >= 0,40 ; (b) la meilleure base prend moins de 50 % de la marge.
   Sinon, ajuster le générateur : plus de composants (jusqu'à 12), puis puissances plus étalées
   (jusqu'à [0,02 ; 5] W), puis s0 plus petit (jusqu'à [2, 20] mm), au plus 3 tours, en refaisant
   l'étape 2 ; puis continuer quoi qu'il arrive.
Gel : config/v3.json reçoit la configuration finale et son empreinte physique.

Lancer avec : uv run python src/baselines/calibration.py [--processus 7]
Écrit results/v3/calibration.json ; les résolutions sont en cache (relancer reprend vite).
"""

if __name__ in ("__main__", "__mp_main__"):  # lancé directement : rendre src/ importable
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import parallel  # noqa: F401  (un seul fil BLAS, avant numpy)

import argparse
import copy
import json
import math
import time

import numpy as np

from baselines import baselines
from config import config_path, load_config, physics_hash, results_dir
from problem.generator import generate_assembly
from baselines.oracle import Evaluator, run_oracle, weight_name, weight_settings

N_PLAUSIBILITY, N_WEIGHTS = 100, 50
ROUND_CHANGES = [  # modifications du générateur, cumulées tour après tour (étape 3)
    ("composants.nombre", [2, 12]),
    ("composants.puissance_W", [0.02, 5.0]),
    ("convection.s0_mm", [2.0, 20.0]),
]


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def set_gen(cfg: dict, path: str, value) -> dict:
    c = copy.deepcopy(cfg)
    node = c["generateur"]
    *parents, last = path.split(".")
    for p in parents:
        node = node[p]
    node[last] = value
    return c


# Étape 1
def plausibility_stats(infos, T_inf, power_scale=1.0, dtc_map=None) -> dict:
    """Critères de plausibilité ; power_scale multiplie les puissances, dtc_map transforme ΔT_crit."""
    dT_f = np.array([i.dT_f for i in infos]) * power_scale
    rise = np.concatenate([(i.Mf - t) * power_scale for i, t in zip(infos, T_inf)])
    dtc = np.concatenate([i.T_crit - t for i, t in zip(infos, T_inf)])
    if dtc_map is not None:
        dtc = dtc_map(dtc)
    s = {"dT_f_mediane_K": float(np.median(dT_f)), "dT_f_p95_K": float(np.percentile(dT_f, 95)),
         "part_composants_au_dessus": float(np.mean(rise > dtc)),
         "part_composants_a_5K": float(np.mean(np.abs(rise - dtc) < 5.0)), "n_composants": int(len(rise))}
    s["ok_dT_f"] = 15 <= s["dT_f_mediane_K"] <= 80 and s["dT_f_p95_K"] < 200
    s["ok_depassements"] = 0.20 <= s["part_composants_au_dessus"] <= 0.50
    s["ok_proches"] = s["part_composants_a_5K"] >= 0.15
    s["ok"] = s["ok_dT_f"] and s["ok_depassements"] and s["ok_proches"]
    return s


def propose_adjustment(infos, T_inf, gen) -> tuple[str, list, dict] | None:
    """Ajustement le plus petit qui satisfait les trois critères : d'abord une mise à l'échelle de
    la plage de puissance, sinon (puissance réglée sur ΔT_f) une nouvelle plage de ΔT_crit."""
    lo, hi = gen["dT_crit_K"]
    scales = np.exp(np.linspace(np.log(0.2), np.log(5.0), 81))
    ok = [c for c in scales if plausibility_stats(infos, T_inf, c)["ok"]]
    if ok:
        c = min(ok, key=lambda x: abs(math.log(x)))
        rng = [float(f"{v * c:.3g}") for v in gen["composants"]["puissance_W"]]
        return "composants.puissance_W", rng, plausibility_stats(infos, T_inf, c)
    dt_ok = [c for c in scales if plausibility_stats(infos, T_inf, c)["ok_dT_f"]]
    c = min(dt_ok, key=lambda x: abs(math.log(x))) if dt_ok else 1.0
    if abs(math.log(c)) > 1e-9:
        rng = [float(f"{v * c:.3g}") for v in gen["composants"]["puissance_W"]]
        return "composants.puissance_W", rng, plausibility_stats(infos, T_inf, c)
    best = None
    for d1 in (5.0, 10.0, 15.0, 20.0, 25.0, 30.0):
        for d2 in (30.0, 40.0, 50.0, 60.0, 80.0, 100.0, 150.0):
            if d2 <= d1:
                continue
            m = lambda x, d1=d1, d2=d2: d1 + (d2 - d1) * (x - lo) / (hi - lo)  # noqa: E731
            st = plausibility_stats(infos, T_inf, 1.0, m)
            dist = abs(math.log(d1 / lo)) + abs(math.log(d2 / hi))
            if st["ok"] and (best is None or dist < best[0]):
                best = (dist, [d1, d2], st)
    return ("dT_crit_K", best[1], best[2]) if best else None


# Étape 2
def weight_step(ev, keys, cfg) -> dict:
    settings = weight_settings(cfg["recompense"])
    t0, n0 = time.time(), ev.computed
    res = run_oracle(ev, keys, settings, log=log)
    log(f"oracle, 9 réglages : {ev.computed - n0} résolutions, {time.time() - t0:.0f} s")
    L = ev.L
    out = {}
    for name, rc in settings.items():
        unif = np.array([[ev.rewards(k, [tuple([lv] * len(ev.asm[k].plates))], rc)[0] for lv in range(L)]
                         for k in keys])
        best = int(unif.mean(0).argmax())
        U = [ev.details(k, [tuple([best] * len(ev.asm[k].plates))], rc) for k in keys]
        O = [ev.details(k, [res[(k, name)]["action"]], rc) for k in keys]
        mean = lambda rows, f: float(np.mean([r[f][0] for r in rows]))  # noqa: E731
        margin = mean(O, "r") - mean(U, "r")
        levels = np.concatenate([res[(k, name)]["action"] for k in keys])
        usage = [float(np.mean(levels == lv)) for lv in range(L)]
        parts = {"tps": rc["alpha"] * (mean(U, "tps") - mean(O, "tps")),
                 "err": rc["beta"] * (mean(U, "err") - mean(O, "err")),
                 "seuil": rc["gamma"] * (mean(U, "seuil") - mean(O, "seuil"))}
        out[name] = {
            "beta": rc["beta"], "gamma": rc["gamma"], "meilleur_uniforme": best,
            "r_uniformes": [float(x) for x in unif.mean(0)], "r_oracle": mean(O, "r"), "r_meilleur_uniforme": mean(U, "r"),
            "marge": margin, "marge_relative": margin / abs(mean(U, "r")),
            "contributions_a_la_marge": parts, "part_seuil": parts["seuil"] / margin if margin > 0 else 0.0,
            "usage_niveaux_oracle": usage,
            "ok_niveaux": min(usage) >= 0.03, "ok_seuil": parts["seuil"] >= margin / 3,
            "resolutions_oracle_moyennes": float(np.mean([res[(k, name)]["resolutions"] for k in keys])),
            "actions_oracle": {str(ev.asm[k].seed): list(res[(k, name)]["action"]) for k in keys},
        }
        out[name]["admissible"] = out[name]["ok_niveaux"] and out[name]["ok_seuil"]
        log(f"{name} : marge relative {out[name]['marge_relative']:.3f}, part du seuil {out[name]['part_seuil']:.2f}, "
            f"niveaux {np.round(usage, 3).tolist()}, meilleur uniforme {best}")
    return out


def choose_weights(table: dict) -> tuple[str, bool]:
    """Réglage retenu, et vrai si la contrainte sur l'usage des niveaux a dû être retirée."""
    def closeness(v):
        return abs(math.log(v["beta"] / 30.0)) + abs(math.log(v["gamma"] / 2.0))
    for relaxed in (False, True):
        ok = {k: v for k, v in table.items() if v["ok_seuil"] and (relaxed or v["ok_niveaux"])}
        if ok:
            top = max(v["marge_relative"] for v in ok.values())
            tied = [k for k, v in ok.items() if v["marge_relative"] >= top - 1e-9]
            return min(tied, key=lambda k: closeness(table[k])), relaxed
    return max(table, key=lambda k: table[k]["marge_relative"]), True


# Étape 3
def baseline_step(ev, keys, rc, best_uniform, r_oracle, pool) -> dict:
    L = ev.L
    asms = [ev.asm[k] for k in keys]
    r_unif = float(np.mean([ev.rewards(k, [baselines.uniform_action(a, best_uniform)], rc)[0]
                            for k, a in zip(keys, asms)]))
    margin = float(r_oracle - r_unif)

    def mean_r(actions):
        ev.ensure(zip(keys, actions))
        return float(np.mean([ev.rewards(k, [a], rc)[0] for k, a in zip(keys, actions)]))

    h1 = {s: [baselines.h1_action(a, *s) for a in asms] for s in baselines.h1_grid(L)}
    ev.ensure((k, a) for acts in h1.values() for k, a in zip(keys, acts))
    h1_r = {s: mean_r(acts) for s, acts in h1.items()}
    h1_best = max(h1_r, key=h1_r.get)

    est = pool.map(baselines.h2_estimates_task, [(a, ev.cfg) for a in asms], chunksize=1)
    T_hat = [e[0] for e in est]
    dens = np.concatenate([baselines.plate_scores(a, t)[1] for a, t in zip(asms, T_hat)])
    thresholds = [float(np.percentile(dens[dens > 0], q)) for q in (25, 50, 75)]
    h2 = {s: [baselines.h2_action(a, t, *s) for a, t in zip(asms, T_hat)] for s in baselines.h2_grid(L, thresholds)}
    ev.ensure((k, a) for acts in h2.values() for k, a in zip(keys, acts))
    h2_r = {s: mean_r(acts) for s, acts in h2.items()}
    h2_best = max(h2_r, key=h2_r.get)
    ev.save()
    N_f = np.array([ev.info[k].N_f for k in keys])
    share = lambda r: (r - r_unif) / margin if margin > 0 else 0.0  # noqa: E731
    return {
        "H1": {"reglage": list(h1_best), "r": h1_r[h1_best], "part_de_la_marge": share(h1_r[h1_best]),
               "n_reglages": len(h1_r)},
        "H2": {"reglage": list(h2_best), "r": h2_r[h2_best], "part_de_la_marge": share(h2_r[h2_best]),
               "n_reglages": len(h2_r), "seuils_densite_W_m2": thresholds,
               "tps_resolution_grossiere": float(np.mean((np.array([e[1] for e in est]) / N_f) ** 1.5))},
        "meilleure_base": "H1" if h1_r[h1_best] >= h2_r[h2_best] else "H2",
        "part_meilleure_base": share(max(h1_r[h1_best], h2_r[h2_best])),
    }


def run_round(cfg, pool, index, adjust_plausibility: bool) -> dict:
    out = {"tour": index, "generateur": copy.deepcopy(cfg["generateur"]), "ajustements_plausibilite": []}
    seeds = list(range(*cfg["graines"]["calibration"]))[:N_PLAUSIBILITY]
    while True:
        ev = Evaluator(cfg, pool)
        asms = [generate_assembly(s, cfg["generateur"]) for s in seeds]
        keys = ev.add(asms)
        infos, T_inf = [ev.info[k] for k in keys], [a.T_inf for a in asms]
        stats = plausibility_stats(infos, T_inf)
        log(f"tour {index}, plausibilité : {json.dumps(stats)}")
        if stats["ok"] or not adjust_plausibility or len(out["ajustements_plausibilite"]) >= 3:
            break
        prop = propose_adjustment(infos, T_inf, cfg["generateur"])
        if prop is None:
            log("aucun ajustement de plausibilité ne satisfait les critères")
            break
        path, value, predicted = prop
        out["ajustements_plausibilite"].append({"parametre": path, "avant": None, "apres": value, "prevu": predicted})
        node = cfg["generateur"]
        for p in path.split(".")[:-1]:
            node = node[p]
        out["ajustements_plausibilite"][-1]["avant"] = node[path.split(".")[-1]]
        cfg = set_gen(cfg, path, value)
        log(f"ajustement : {path} = {value} (prévu : {json.dumps(predicted)})")
    out["plausibilite"] = stats
    out["empreinte_physique"] = physics_hash(cfg)
    out["generateur"] = copy.deepcopy(cfg["generateur"])
    keys50 = keys[:N_WEIGHTS]
    out["poids"] = weight_step(ev, keys50, cfg)
    name, relaxed = choose_weights(out["poids"])
    w = out["poids"][name]
    out["poids_retenus"] = {"nom": name, "beta": w["beta"], "gamma": w["gamma"], "contrainte_niveaux_retiree": relaxed}
    rc = {**cfg["recompense"], "beta": w["beta"], "gamma": w["gamma"]}
    out["bases"] = baseline_step(ev, keys50, rc, w["meilleur_uniforme"], w["r_oracle"], pool)
    out["critere"] = {"marge_relative": float(w["marge_relative"]), "a": bool(w["marge_relative"] >= 0.40),
                      "part_meilleure_base": float(out["bases"]["part_meilleure_base"]),
                      "b": bool(out["bases"]["part_meilleure_base"] < 0.50)}
    out["critere"]["reussi"] = out["critere"]["a"] and out["critere"]["b"]
    log(f"tour {index} : poids {name}, critère {json.dumps(out['critere'])}, bases "
        f"H1 {out['bases']['H1']['part_de_la_marge']:.2f} H2 {out['bases']['H2']['part_de_la_marge']:.2f}")
    return out, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processus", type=int)
    args = ap.parse_args()
    cfg = load_config()
    if "gel" in cfg:
        raise SystemExit(f"configuration déjà gelée ({cfg['gel']}) : la calibration ne se refait pas")
    path = results_dir(cfg) / "calibration.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    report = {"graines": cfg["graines"]["calibration"], "n_plausibilite": N_PLAUSIBILITY, "n_poids": N_WEIGHTS,
              "tours": []}
    with parallel.make_pool(args.processus or cfg["budget"]["processus"]) as pool:
        for index in range(len(ROUND_CHANGES) + 1):
            if index > 0:
                cfg = set_gen(cfg, *ROUND_CHANGES[index - 1])
                log(f"tour {index} : {ROUND_CHANGES[index - 1]}")
            result, cfg = run_round(cfg, pool, index, adjust_plausibility=(index == 0))
            report["tours"].append(result)
            path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            if result["critere"]["reussi"]:
                break
    last = report["tours"][-1]
    report["final"] = {"tour": last["tour"], "critere_reussi": last["critere"]["reussi"],
                       "poids": last["poids_retenus"], "empreinte_physique": last["empreinte_physique"],
                       "meilleur_uniforme": last["poids"][last["poids_retenus"]["nom"]]["meilleur_uniforme"],
                       "usage_niveaux_oracle": last["poids"][last["poids_retenus"]["nom"]]["usage_niveaux_oracle"],
                       "H1": last["bases"]["H1"]["reglage"], "H2": last["bases"]["H2"]["reglage"],
                       "H2_seuils_densite_W_m2": last["bases"]["H2"]["seuils_densite_W_m2"]}
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Gel de la configuration
    cfg["recompense"]["beta"] = last["poids_retenus"]["beta"]
    cfg["recompense"]["gamma"] = last["poids_retenus"]["gamma"]
    cfg["gel"] = {"apres": "T7", "date": time.strftime("%Y-%m-%d %H:%M"), "empreinte_physique": physics_hash(cfg),
                  "critere_de_passage_reussi": last["critere"]["reussi"]}
    config_path().write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log(f"configuration gelée : {json.dumps(cfg['gel'])}")


if __name__ == "__main__":
    main()
