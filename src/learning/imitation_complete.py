"""T9 complète : imitation de l'oracle sur les assemblages d'entraînement (suite du rapport v3).

Deux étapes, lancées séparément.

1. cibles. Pour chaque assemblage d'entraînement (graines 0 à n - 1) : descente plaque par plaque
   depuis un seul départ uniforme, le niveau 1 : la règle « auto » (le départ qui retrouve le plus
   souvent l'oracle complet sur les assemblages de calibration) l'a choisi le 2 décembre ; --depart auto refait ce choix (sans le cache : ~95 000 résolutions de plus). On garde
   l'action finale a*, son r, le r du meilleur uniforme et les coûts par plaque (oracle.plate_costs)
       C[l, i] = r(a*) - r(a* avec la plaque i au niveau l)     (>= 0, nul au niveau de a*),
   tous déjà dans le cache : la descente a essayé ces voisins avant de s'arrêter. Incrémental :
   relancer avec un n plus grand ne calcule que les graines manquantes.
   Avec --un-pas (professeur « un pas ») : pas de descente.
   Depuis le meilleur uniforme b de la calibration, C[l, i] = r(b) - r(b avec la plaque i au
   niveau l), puis a* = argmin_l C (chaque plaque prend son meilleur changement, tous appliqués
   ensemble) ; on garde C - min_l C (>= 0, nul au niveau de a*). n (L - 1) + 2 résolutions par
   assemblage au lieu de ~430.

2. apprentissage. La GNN résiduelle (mêmes entrées, K = 3 par défaut, 64 neurones) apprend à prédire, plaque par
   plaque, le niveau de a*, avec l'une des pertes :
     dure     entropie croisée vers le niveau de a* ;
     douce:T  entropie croisée vers q(l) ∝ exp(-C[l, i] / T) : deux niveaux presque aussi bons
              l'un que l'autre ne sont pas départagés de force ;
     regret   regret moyen sous la politique, Σ_l P(l) C[l, i] : les erreurs coûteuses pèsent plus.
   Rôle des assemblages :
     - graines 0 à 49 : arrêt précoce et choix de la perte, sur le r de l'argmax ;
     - graines 50 et plus : apprentissage ;
     - les 50 assemblages de calibration de T7 : tenus à l'écart, comparés à l'oracle complet
       (5 départs, actions lues dans results/v3/calibration.json), au meilleur uniforme, à H1 et
       à H2 (réglés sur ces mêmes assemblages : la comparaison leur est favorable).
   Déroulé : chaque perte sur tous les assemblages d'apprentissage ; puis, avec la perte retenue,
   la courbe d'apprentissage (125, 250, 500, ... assemblages) et l'ablation sans graphe. Le jeu
   de test ne sert à aucun choix : il est évalué ensuite par src/evaluation/evaluate.py.

Lancer avec (professeur « un pas », celui de la GNN pré-entraînée) :
    uv run python src/learning/imitation_complete.py cibles --un-pas --n 2000 --dossier results/v3/professeur_un_pas
    uv run python src/learning/imitation_complete.py apprentissage --dossier results/v3/professeur_un_pas
                                  --pertes dure,douce:0.003,regret --tailles 250,500,1000
Écrit dans le dossier donné : cibles.json, cibles.log, imitation.json, apprentissage.log,
model.pt (perte retenue, tous les assemblages d'apprentissage) et model_sans_graphe.pt.

Sur une machine sans le cache (results/cache/, hors de git), les deux étapes recalculent seulement
les références fines (~0,3 s chacune) ; src/evaluation/evaluate.py, lui, refait l'oracle du test
(~105 000 résolutions) : l'évaluer sur la machine qui a le cache est bien plus rapide.
"""

if __name__ in ("__main__", "__mp_main__"):  # lancé directement : rendre src/ importable
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import parallel  # noqa: F401  (un seul fil BLAS, avant numpy)

import argparse
import json
import os
import time

import numpy as np

from baselines import baselines
from config import ROOT, load_config, physics_hash, results_dir
from problem.generator import generate_assembly
from learning.graph import FEATURES, build_graph
from problem.mesh import level_sizes
from baselines.oracle import Evaluator, neighbors, plate_costs, run_oracle

if __name__ != "__mp_main__":     # les processus de calcul (spawn) n'ont pas besoin de torch
    import torch

    from evaluation.evaluate import paired
    from learning.policy import ARCHITECTURES, make_policy
    from learning.train import Data, model_record

N_ARRET = 50          # graines 0 à 49 : arrêt précoce et choix de la perte
N_AJUSTEMENT = 200    # assemblages d'apprentissage où l'on mesure r (la GNN reproduit-elle ses cibles ?)
PAQUET = 100          # assemblages par paquet dans l'étape des cibles (cibles.json écrit après chacun)
EPOCHS, EVAL_EVERY, PATIENCE, LR, BATCH = 300, 5, 10, 1e-3, 16   # PATIENCE : en mesures, pas en époques
PERTES = ["dure", "douce:0.001", "douce:0.003", "regret"]
TAILLES = [125, 250, 500, 1000, 2000]


def best_single_start(cfg, pool):
    """Départ uniforme dont la descente seule retrouve le plus souvent l'action de l'oracle, sur les
    50 assemblages de calibration de T7 (poids gelés, tout est dans le cache des termes)."""
    rc = cfg["recompense"]
    ev = Evaluator(cfg, pool)
    seeds = list(range(*cfg["graines"]["calibration"]))[:50]
    keys = ev.add([generate_assembly(s, cfg["generateur"]) for s in seeds])
    n0 = ev.computed
    res = run_oracle(ev, keys, {"gel": rc})
    stats = {}
    for lv in range(ev.L):
        finals = [res[(k, "gel")]["finals"][tuple([lv] * len(ev.asm[k].plates))] for k in keys]
        r_alone = np.array([ev.rewards(k, [f], rc)[0] for k, f in zip(keys, finals)])
        r_orc = np.array([res[(k, "gel")]["r"] for k in keys])
        stats[str(lv)] = {"egal_oracle": float(np.mean(np.isclose(r_alone, r_orc, atol=1e-12))),
                          "perte_moyenne_r": float(np.mean(r_orc - r_alone))}
    best = max(stats, key=lambda lv: (stats[lv]["egal_oracle"], -stats[lv]["perte_moyenne_r"]))
    return int(best), stats, ev.computed - n0


def make_log(path):
    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    return log


def write_json(path, obj, indent=None):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=indent), encoding="utf-8")
    os.replace(tmp, path)


def read_calibration(cfg):
    return json.loads((results_dir(cfg) / "calibration.json").read_text(encoding="utf-8"))


# Étape 1 : cibles
def one_step_targets(ev, keys, assemblies, base_level, rc):
    """Professeur « un pas » : coûts par plaque autour de l'action uniforme au niveau base_level,
    et l'action où chaque plaque prend son meilleur niveau (les autres restant à la base)."""
    bases = [baselines.uniform_action(a, base_level) for a in assemblies]
    # un seul appel pour tout le paquet : par assemblage, ~2 tâches seulement occuperaient les processus
    ev.ensure((k, a) for k, b in zip(keys, bases) for a in [b] + neighbors(b, ev.L))
    costs = [plate_costs(ev, k, b, rc) for k, b in zip(keys, bases)]
    actions = [tuple(int(v) for v in C.argmin(0)) for C in costs]
    ev.ensure(zip(keys, actions))
    out = []
    for k, b, C, a in zip(keys, bases, costs, actions):
        r_a, r_b = ev.rewards(k, [a, b], rc)
        out.append({"action": list(a), "r": float(r_a), "r_meilleur_uniforme": float(r_b),
                    "resolutions": len({b, a, *neighbors(b, ev.L)}), "couts": (C - C.min(0)).tolist()})
    return out


def main_cibles(cfg, args, out):
    log = make_log(out / "cibles.log")
    rc = cfg["recompense"]
    path = out / "cibles.json"
    best_uniform = read_calibration(cfg)["final"]["meilleur_uniforme"]
    weights = {"beta": rc["beta"], "gamma": rc["gamma"]}
    lo, hi = cfg["graines"]["entrainement"]
    if args.n > hi - lo:
        raise SystemExit(f"--n au plus {hi - lo} (jeu d'entraînement)")
    mode = "un_pas" if args.un_pas else "descente"
    t0 = time.time()
    with parallel.make_pool(args.processus or cfg["budget"]["processus"]) as pool:
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            if data["empreinte_physique"] != physics_hash(cfg) or data["poids"] != weights:
                raise SystemExit(f"{path} vient d'une autre configuration : changer de --dossier")
            if data.get("mode", "descente") != mode:
                raise SystemExit(f"{path} contient des cibles du mode {data.get('mode', 'descente')} : changer de --dossier")
        else:
            start, stats = (best_uniform, None) if args.un_pas else (args.depart, None)
            if start == "auto":
                start, stats, _ = best_single_start(cfg, pool)
            data = {"empreinte_physique": physics_hash(cfg), "poids": weights, "mode": mode,
                    "depart_unique": int(start), "choix_du_depart": stats, "meilleur_uniforme": best_uniform,
                    "assemblages": {}}
        start = data["depart_unique"]
        todo = [s for s in range(lo, lo + args.n) if str(s) not in data["assemblages"]]
        log(f"mode {mode}, départ : niveau {start} ; {len(data['assemblages'])} assemblages déjà faits, "
            f"{len(todo)} à faire")
        for c in range(0, len(todo), PAQUET):
            seeds = todo[c:c + PAQUET]
            ev = Evaluator(cfg, pool)
            assemblies = [generate_assembly(s, cfg["generateur"]) for s in seeds]
            keys = ev.add(assemblies)
            if args.un_pas:
                for a, rec in zip(assemblies, one_step_targets(ev, keys, assemblies, start, rc)):
                    data["assemblages"][str(a.seed)] = rec
            else:
                res = run_oracle(ev, keys, {"gel": rc}, uniform_starts=[start])
                uniforms = [baselines.uniform_action(a, best_uniform) for a in assemblies]
                ev.ensure(zip(keys, uniforms))
                for a, k, u in zip(assemblies, keys, uniforms):
                    o = res[(k, "gel")]
                    data["assemblages"][str(a.seed)] = {
                        "action": list(o["action"]), "r": o["r"],
                        "r_meilleur_uniforme": float(ev.rewards(k, [u], rc)[0]),
                        "resolutions": o["resolutions"], "couts": plate_costs(ev, k, o["action"], rc).tolist()}
            ev.save()
            write_json(path, data)
            done, minutes = c + len(seeds), (time.time() - t0) / 60
            gain = np.mean([data["assemblages"][str(s)]["r"] - data["assemblages"][str(s)]["r_meilleur_uniforme"]
                            for s in seeds])
            log(f"{done}/{len(todo)} assemblages ({ev.computed} résolutions pour ce paquet, gain moyen sur le "
                f"meilleur uniforme {gain:+.4f}), {minutes:.0f} min, reste ~{minutes / done * (len(todo) - done):.0f} min")
    log(f"{len(data['assemblages'])} assemblages dans {path}")


# Étape 2 : apprentissage
def loss_fn(policy, graphs, targets, seeds, perte):
    """Perte moyenne par plaque sur les assemblages `seeds` (traités ensemble, A diagonale par blocs)."""
    logP = policy.log_probs(torch.block_diag(*[graphs[s][0] for s in seeds]),
                            torch.cat([graphs[s][1] for s in seeds]))               # (L, n_tot)
    if perte == "dure":
        y = torch.cat([targets[s][0] for s in seeds])
        return -logP.gather(0, y[None, :]).mean()
    C = torch.cat([targets[s][1] for s in seeds], dim=1)                           # (L, n_tot)
    if perte == "regret":
        return (logP.exp() * C).sum(0).mean()
    T = float(perte.split(":")[1])                                                 # douce:T
    return -(torch.softmax(-C / T, dim=0) * logP).sum(0).mean()


def argmax_actions(policy, graphs, seeds):
    with torch.no_grad():
        return [tuple(int(v) for v in policy.log_probs(*graphs[s]).argmax(0)) for s in seeds]


def fit(cfg, norm, graphs, targets, learn, perte, valider, seed=0, architecture="residuelle", K=3):
    """Adam sur la perte. Toutes les EVAL_EVERY époques, valider(policy) donne le r moyen de
    l'argmax sur les assemblages d'arrêt ; on garde l'état au meilleur r et on s'arrête après
    PATIENCE mesures sans progrès."""
    torch.manual_seed(seed)
    policy = make_policy(len(FEATURES), K, cfg["politique"]["cachee"],
                         len(level_sizes(cfg)), architecture)
    policy.set_normalization(*norm)
    opt = torch.optim.Adam(policy.parameters(), lr=LR)
    rng = np.random.default_rng(seed)
    best, best_state, best_epoch, history, losses = -np.inf, None, 0, [], []
    for epoch in range(1, EPOCHS + 1):
        for b in np.array_split(rng.permutation(learn), max(1, len(learn) // BATCH)):
            loss = loss_fn(policy, graphs, targets, [int(s) for s in b], perte)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        if epoch % EVAL_EVERY:
            continue
        r = valider(policy)
        history.append({"epoque": epoch, "perte": float(np.mean(losses)), "r_arret": r})
        losses = []
        if r > best + 1e-9:
            best, best_epoch = r, epoch
            best_state = {k: t.clone() for k, t in policy.state_dict().items()}
        elif epoch - best_epoch >= PATIENCE * EVAL_EVERY:
            break
    policy.load_state_dict(best_state)
    return policy, {"epoques": epoch, "meilleure_epoque": best_epoch, "r_arret": best, "historique": history}


def summary(r, actions, ref_actions, r_ref, r_unif, L):
    """r moyen, part de la marge (meilleur uniforme 0, référence 1), accord avec la référence, niveaux."""
    plates = np.concatenate([np.asarray(a) for a in actions])
    return {"r": float(r.mean()),
            "part_de_la_marge": float((r.mean() - r_unif.mean()) / (r_ref.mean() - r_unif.mean())),
            "egal_reference": float(np.mean([tuple(a) == tuple(o) for a, o in zip(actions, ref_actions)])),
            "plaques_egales": float(np.mean(plates == np.concatenate([np.asarray(o) for o in ref_actions]))),
            "niveaux": [float(np.mean(plates == lv)) for lv in range(L)]}


def main_apprentissage(cfg, args, out):
    log = make_log(out / "apprentissage.log")
    rc, L = cfg["recompense"], len(level_sizes(cfg))
    cal_file = read_calibration(cfg)
    cal, tour = cal_file["final"], cal_file["tours"][-1]
    if (tour["poids_retenus"]["beta"], tour["poids_retenus"]["gamma"]) != (rc["beta"], rc["gamma"]):
        raise SystemExit("calibration.json : les poids retenus ne sont pas ceux de la configuration")
    oracle_cal = tour["poids"][tour["poids_retenus"]["nom"]]["actions_oracle"]    # oracle complet de T7
    seeds_cal = sorted(int(s) for s in oracle_cal)
    cibles_file = json.loads((out / "cibles.json").read_text(encoding="utf-8"))
    cibles = {int(s): v for s, v in cibles_file["assemblages"].items()}
    lo, hi = cfg["graines"]["entrainement"]
    arret = list(range(lo, lo + N_ARRET))
    if any(s not in cibles for s in arret):
        raise SystemExit(f"il faut d'abord les cibles des graines {lo} à {lo + N_ARRET - 1} (étape cibles)")
    learn_all = sorted(s for s in cibles if s >= lo + N_ARRET)
    n_max = len(learn_all)
    if n_max == 0:
        raise SystemExit("aucun assemblage d'apprentissage : relancer l'étape cibles avec un n plus grand")
    tailles = sorted({t for t in args.tailles if t < n_max} | {n_max})
    t0 = time.time()

    data = Data(cfg)                    # normalisation des entrées : les 2 000 assemblages d'entraînement
    asm = {s: data.assemblies[s - lo] for s in arret + learn_all}
    asm.update({s: generate_assembly(s, cfg["generateur"]) for s in seeds_cal})
    graphs = {}
    for adjacency in (True, False):
        graphs[adjacency] = {}
        for s, a in asm.items():
            if lo <= s < hi:
                A, X = data.A[s - lo], data.X[s - lo]
            else:
                A, X = (torch.tensor(v, dtype=torch.float32) for v in build_graph(a))
            graphs[adjacency][s] = (A if adjacency else torch.zeros_like(A), X)
    targets = {s: (torch.tensor(cibles[s]["action"], dtype=torch.long),
                   torch.tensor(cibles[s]["couts"], dtype=torch.float32)) for s in learn_all}
    target_levels = np.concatenate([cibles[s]["action"] for s in learn_all])
    report = {"cibles": {"mode": cibles_file.get("mode", "descente"), "depart_unique": cibles_file["depart_unique"],
                         "apprentissage": n_max, "arret": N_ARRET,
                         "niveaux": [float(np.mean(target_levels == lv)) for lv in range(L)],
                         "resolutions_moyennes": float(np.mean([cibles[s]["resolutions"] for s in cibles]))},
              "calibration_tenus_a_l_ecart": len(seeds_cal), "tailles": tailles, "pertes": {},
              "architecture": args.architecture, "K": args.K}
    log(f"{n_max} assemblages d'apprentissage, {N_ARRET} d'arrêt, {len(seeds_cal)} de calibration tenus à l'écart ; "
        f"niveaux des cibles {' / '.join(f'{100 * u:.0f}' for u in report['cibles']['niveaux'])} %")

    with parallel.make_pool(args.processus or cfg["budget"]["processus"]) as pool:
        ev = Evaluator(cfg, pool)
        used = arret + learn_all[:N_AJUSTEMENT] + seeds_cal
        keys = dict(zip(used, ev.add([asm[s] for s in used])))

        def rewards(seeds, actions):
            ev.ensure((keys[s], a) for s, a in zip(seeds, actions))
            return np.array([ev.rewards(keys[s], [a], rc)[0] for s, a in zip(seeds, actions)])

        # Références sur les assemblages de calibration : oracle complet, meilleur uniforme, H1 et H2 (réglages de T7)
        est = pool.map(baselines.h2_estimates_task, [(asm[s], cfg) for s in seeds_cal], chunksize=1)
        ref = {"oracle": [tuple(oracle_cal[str(s)]) for s in seeds_cal],
               "meilleur_uniforme": [baselines.uniform_action(asm[s], cal["meilleur_uniforme"]) for s in seeds_cal],
               "H1": [baselines.h1_action(asm[s], *cal["H1"]) for s in seeds_cal],
               "H2": [baselines.h2_action(asm[s], e[0], *cal["H2"]) for s, e in zip(seeds_cal, est)]}
        r_ref = {name: rewards(seeds_cal, acts) for name, acts in ref.items()}

        def on_calibration(actions):
            r = rewards(seeds_cal, actions)
            return r, summary(r, actions, ref["oracle"], r_ref["oracle"], r_ref["meilleur_uniforme"], L)

        report["references_calibration"] = {name: on_calibration(acts)[1] for name, acts in ref.items()}
        log("calibration : " + " ; ".join(f"{name} r = {v['r']:.4f} ({100 * v['part_de_la_marge']:.0f} %)"
                                          for name, v in report["references_calibration"].items()))

        def run(perte, taille, adjacency):
            learn, g, t = learn_all[:taille], graphs[adjacency], time.time()
            policy, info = fit(cfg, (data.x_mean, data.x_std, data.a_scale if adjacency else 1.0), g, targets,
                               np.array(learn), perte, lambda p: float(rewards(arret, argmax_actions(p, g, arret)).mean()),
                               architecture=args.architecture, K=args.K)
            r_c, rec_cal = on_calibration(argmax_actions(policy, g, seeds_cal))
            # Ajustement : sur des assemblages d'apprentissage, par rapport à leurs cibles
            fs = learn[:N_AJUSTEMENT]
            acts = argmax_actions(policy, g, fs)
            rec_fit = summary(rewards(fs, acts), acts, [cibles[s]["action"] for s in fs],
                              np.array([cibles[s]["r"] for s in fs]),
                              np.array([cibles[s]["r_meilleur_uniforme"] for s in fs]), L)
            rec_fit["regret_additif"] = float(np.mean([np.asarray(cibles[s]["couts"])[list(a), np.arange(len(a))].sum()
                                                       for s, a in zip(fs, acts)]))
            rec = {"perte": perte, "assemblages": taille, "graphe": adjacency, "entrainement": info,
                   "calibration": rec_cal, "apprentissage": rec_fit, "duree_s": time.time() - t}
            log(f"{perte}, {taille} assemblages{'' if adjacency else ', sans graphe'} : r arrêt {info['r_arret']:.4f} "
                f"(époque {info['meilleure_epoque']}) | calibration r {rec_cal['r']:.4f}, "
                f"{100 * rec_cal['part_de_la_marge']:.0f} % de la marge | ajustement "
                f"{100 * rec_fit['part_de_la_marge']:.0f} % | {rec['duree_s'] / 60:.1f} min")
            return policy, rec, r_c

        # Pertes, sur tous les assemblages d'apprentissage ; on retient le meilleur r sur l'arrêt
        models, r_cal = {}, {}
        for perte in args.pertes:
            models[perte], report["pertes"][perte], r_cal[perte] = run(perte, n_max, True)
        best = max(args.pertes, key=lambda p: report["pertes"][p]["entrainement"]["r_arret"])
        report["perte_retenue"] = best
        torch.save(model_record(models[best], cfg, L, {"sans_graphe": False, "methode": "imitation", "perte": best,
                                                        "assemblages": n_max}), out / "model.pt")
        log(f"perte retenue : {best}")

        # Courbe d'apprentissage et ablation sans graphe, avec la perte retenue
        curve = {n_max: report["pertes"][best]}
        for t in tailles[:-1]:
            curve[t] = run(best, t, True)[1]
        report["courbe"] = {str(t): curve[t] for t in tailles}
        policy_ng, report["sans_graphe"], r_ng = run(best, n_max, False)
        torch.save(model_record(policy_ng, cfg, L, {"sans_graphe": True, "methode": "imitation", "perte": best,
                                                     "assemblages": n_max}), out / "model_sans_graphe.pt")
        pairs = {f"imitation - {name}": paired(r_cal[best], r_ref[name]) for name in ("meilleur_uniforme", "H1", "H2")}
        pairs["imitation - sans graphe"] = paired(r_cal[best], r_ng)
        report["ecarts_apparies_calibration"] = pairs
        ev.save()

    report["duree_totale_s"] = time.time() - t0
    write_json(out / "imitation.json", report, indent=2)
    log("courbe (" + best + ") : " + " | ".join(
        f"{t} : {100 * curve[t]['calibration']['part_de_la_marge']:.0f} % calibration, "
        f"{100 * curve[t]['apprentissage']['part_de_la_marge']:.0f} % ajustement" for t in tailles))
    log("écarts appariés sur la calibration : " + " ; ".join(
        f"{k} {v['ecart']:+.4f} ± {v['erreur_type']:.4f} ({v['meilleur']} mieux / {v['moins_bon']} moins bien)"
        for k, v in pairs.items()))
    if curve[n_max]["calibration"]["part_de_la_marge"] < 0.30:
        log("règle de T9 : moins de 30 % de la marge sur les assemblages tenus à l'écart -> revoir les entrées (T6)")
    log(f"écrit {out / 'imitation.json'} ({report['duree_totale_s'] / 60:.0f} min)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("etape", choices=["cibles", "apprentissage"])
    ap.add_argument("--n", type=int, default=500, help="cibles : graines d'entraînement 0 à n - 1")
    ap.add_argument("--depart", default="1", help="cibles : niveau du départ unique (1 : choisi par la règle auto), ou auto")
    ap.add_argument("--un-pas", action="store_true",
                    help="cibles : professeur « un pas » depuis le meilleur uniforme, sans descente (--depart ignoré)")
    ap.add_argument("--pertes", default=",".join(PERTES), help="apprentissage : pertes essayées")
    ap.add_argument("--tailles", default=",".join(map(str, TAILLES)), help="apprentissage : points de la courbe")
    ap.add_argument("--dossier", default="results/v3/imitation_complete")
    ap.add_argument("--processus", type=int)
    ap.add_argument("--architecture", choices=ARCHITECTURES, default="residuelle",
                    help="apprentissage : architecture de la GNN")
    ap.add_argument("--K", type=int, default=3, help="apprentissage : couches de passage de messages")
    args = ap.parse_args()
    args.pertes = args.pertes.split(",")
    for p in args.pertes:
        if p not in ("dure", "regret") and not (p.startswith("douce:") and float(p[len("douce:"):]) > 0):
            ap.error(f"perte inconnue : {p}")
    args.tailles = [int(t) for t in args.tailles.split(",")]
    cfg = load_config()
    if "gel" not in cfg or cfg["gel"]["empreinte_physique"] != physics_hash(cfg):
        raise SystemExit("la configuration doit être gelée (T7)")
    out = ROOT / args.dossier
    out.mkdir(parents=True, exist_ok=True)
    (main_cibles if args.etape == "cibles" else main_apprentissage)(cfg, args, out)


if __name__ == "__main__":
    main()
