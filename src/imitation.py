"""T9 : imitation de l'oracle (référence supervisée et plafond de représentation).

Assemblages d'entraînement (graines 0 à n - 1) : les n - 50 premiers pour l'apprentissage (dont 40
pour l'arrêt précoce), les 50 derniers tenus à l'écart. Sur les assemblages tenus à l'écart, oracle
complet (L départs uniformes, poids gelés). Cibles d'apprentissage : l'oracle complet, ou, avec
--depart-unique, la descente depuis un seul départ uniforme (5 fois moins chère) ; « auto » choisit
le départ qui retrouve le plus souvent l'oracle sur les assemblages de calibration (lu dans le
cache, sans résolution). La GNN est entraînée par entropie croisée plaque par plaque ; même
protocole avec l'adjacence mise à zéro (ablation sans graphe). Mesures : part de la marge
(au-dessus du meilleur uniforme de la calibration, l'oracle valant 100 %) et part des assemblages
où l'argmax égale l'oracle, sur les assemblages tenus à l'écart et sur ceux d'apprentissage.

Lancer avec : uv run python src/imitation.py [--n 350] [--depart-unique auto] [--processus 10]
          ou     uv run python src/imitation.py --source calibration   (version réduite, ND07)
Le mode complet n'a jamais été lancé : il est remplacé par src/imitation_complete.py (cibles
gardées sur disque, coûts par plaque, courbe d'apprentissage).
Écrit results/v3/imitation/ : model.pt, model_sans_graphe.pt, imitation.json.
"""

import parallel  # noqa: F401  (un seul fil BLAS, avant numpy)

import argparse
import json
import time

import numpy as np

import baselines
from config import load_config, results_dir
from generator import generate_assembly
from graph import FEATURES, build_graph
from mesh import level_sizes
from oracle import Evaluator, run_oracle

if __name__ != "__mp_main__":
    import torch

    from policy import make_policy
    from train import Data, model_record

N_HELD_OUT, N_VALID = 50, 40
EPOCHS, PATIENCE, LR, BATCH = 400, 40, 1e-3, 16


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def tensors(assemblies, adjacency: bool):
    out = []
    for a in assemblies:
        A, X = build_graph(a)
        out.append((torch.tensor(A if adjacency else np.zeros_like(A), dtype=torch.float32),
                    torch.tensor(X, dtype=torch.float32)))
    return out


def cross_entropy(policy, graphs, targets, idx):
    A = torch.block_diag(*[graphs[i][0] for i in idx])
    X = torch.cat([graphs[i][1] for i in idx])
    y = torch.cat([targets[i] for i in idx])
    return -policy.log_probs(A, X).gather(0, y[None, :]).mean()


def fit(cfg, norm, graphs, targets, learn, valid, seed):
    """Entraînement par entropie croisée ; on garde l'état de plus faible perte de validation."""
    torch.manual_seed(seed)
    L = len(level_sizes(cfg))
    policy = make_policy(len(FEATURES), cfg["K"], cfg["politique"]["cachee"], L)
    policy.set_normalization(*norm)
    opt = torch.optim.Adam(policy.parameters(), lr=LR)
    rng = np.random.default_rng(seed)
    best, best_state, best_epoch, history = np.inf, None, 0, []
    for epoch in range(EPOCHS):
        policy.train()
        for b in np.array_split(rng.permutation(learn), max(1, len(learn) // BATCH)):
            loss = cross_entropy(policy, graphs, targets, b)
            opt.zero_grad()
            loss.backward()
            opt.step()
        policy.eval()
        with torch.no_grad():
            v = float(cross_entropy(policy, graphs, targets, valid))
        history.append(v)
        if v < best - 1e-6:
            best, best_epoch = v, epoch
            best_state = {k: t.clone() for k, t in policy.state_dict().items()}
        elif epoch - best_epoch >= PATIENCE:
            break
    policy.load_state_dict(best_state)
    return policy.eval(), {"epoques": len(history), "meilleure_epoque": best_epoch, "perte_validation": best}


def argmax_actions(policy, graphs, idx):
    with torch.no_grad():
        return [tuple(int(v) for v in policy(*graphs[i]).argmax(0)) for i in idx]


def score(ev, keys, actions, oracle_actions, rc, best_uniform):
    ev.ensure(zip(keys, actions))
    r = np.array([ev.rewards(k, [a], rc)[0] for k, a in zip(keys, actions)])
    r_o = np.array([ev.rewards(k, [a], rc)[0] for k, a in zip(keys, oracle_actions)])
    r_u = np.array([ev.rewards(k, [baselines.uniform_action(ev.asm[k], best_uniform)], rc)[0] for k in keys])
    return {"r": float(r.mean()), "r_oracle": float(r_o.mean()), "r_meilleur_uniforme": float(r_u.mean()),
            "part_de_la_marge": float((r.mean() - r_u.mean()) / (r_o.mean() - r_u.mean())),
            "egal_oracle": float(np.mean([a == o for a, o in zip(actions, oracle_actions)])),
            "plaques_egales": float(np.mean(np.concatenate([np.equal(a, o) for a, o in zip(actions, oracle_actions)])))}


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


def main_calibration(cfg):
    """Version réduite (ND07) : les 50 assemblages de calibration de T7, dont l'action de l'oracle
    aux poids gelés est déjà dans calibration.json ; 35 pour l'apprentissage, 5 pour l'arrêt
    précoce, 10 tenus à l'écart. Aucune nouvelle résolution d'oracle."""
    rc = cfg["recompense"]
    cal_all = json.loads((results_dir(cfg) / "calibration.json").read_text(encoding="utf-8"))
    tour = cal_all["tours"][-1]
    acts = tour["poids"][tour["poids_retenus"]["nom"]]["actions_oracle"]
    seeds = sorted(int(x) for x in acts)
    assemblies = [generate_assembly(x, cfg["generateur"]) for x in seeds]
    oracle_actions = [tuple(acts[str(x)]) for x in seeds]
    best_uniform = cal_all["final"]["meilleur_uniforme"]
    out_dir = results_dir(cfg) / "imitation"
    out_dir.mkdir(parents=True, exist_ok=True)
    learn, valid, held = np.arange(35), np.arange(35, 40), np.arange(40, 50)
    report = {"source": "calibration (T7)", "graines": [seeds[0], seeds[-1] + 1], "apprentissage": 35,
              "validation": 5, "tenus_a_l_ecart": 10, "meilleur_uniforme": best_uniform}
    t0 = time.time()
    ev = Evaluator(cfg, None)
    keys = ev.add(assemblies)
    targets = [torch.tensor(a, dtype=torch.long) for a in oracle_actions]
    data = Data(cfg)
    for name, adjacency in (("avec_graphe", True), ("sans_graphe", False)):
        graphs = tensors(assemblies, adjacency)
        policy, info = fit(cfg, (data.x_mean, data.x_std, data.a_scale if adjacency else 1.0), graphs, targets,
                           learn, valid, seed=0)
        report[name] = {"entrainement": info}
        for part, idx in (("tenus_a_l_ecart", held), ("apprentissage", np.concatenate([learn, valid]))):
            a = argmax_actions(policy, graphs, idx)
            report[name][part] = score(ev, [keys[i] for i in idx], a, [oracle_actions[i] for i in idx], rc,
                                       best_uniform)
        torch.save(model_record(policy, cfg, len(level_sizes(cfg)), {"sans_graphe": not adjacency,
                                                                      "methode": "imitation"}),
                   out_dir / ("model.pt" if adjacency else "model_sans_graphe.pt"))
        log(f"{name} : {json.dumps(report[name])}")
    ev.save()
    report["duree_totale_s"] = time.time() - t0
    (out_dir / "imitation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log("écrit " + str(out_dir / "imitation.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=350)
    ap.add_argument("--depart-unique", default=None, help="niveau du départ unique des cibles, ou auto")
    ap.add_argument("--source", choices=["entrainement", "calibration"], default="entrainement")
    ap.add_argument("--processus", type=int)
    args = ap.parse_args()
    cfg = load_config()
    if args.source == "calibration":
        return main_calibration(cfg)
    rc = cfg["recompense"]
    cal = json.loads((results_dir(cfg) / "calibration.json").read_text(encoding="utf-8"))["final"]
    out_dir = results_dir(cfg) / "imitation"
    out_dir.mkdir(parents=True, exist_ok=True)
    lo = cfg["graines"]["entrainement"][0]
    assemblies = [generate_assembly(s, cfg["generateur"]) for s in range(lo, lo + args.n)]
    report = {"n": args.n, "graines": [lo, lo + args.n], "tenus_a_l_ecart": N_HELD_OUT, "validation": N_VALID,
              "meilleur_uniforme": cal["meilleur_uniforme"]}
    t0 = time.time()
    with parallel.make_pool(args.processus or cfg["budget"]["processus"]) as pool:
        start = args.depart_unique
        if start == "auto":
            start, stats, extra = best_single_start(cfg, pool)
            report["choix_du_depart_unique"] = {"depart": start, "par_depart": stats, "resolutions": extra}
            log(f"départ unique des cibles : niveau {start} ({json.dumps(stats)})")
        elif start is not None:
            start = int(start)
        report["depart_unique_des_cibles"] = start
        report["note"] = ("sur les assemblages d'apprentissage, r_oracle et egal_oracle se rapportent à la cible "
                          "(descente à départ unique si depart_unique_des_cibles n'est pas nul)")
        ev = Evaluator(cfg, pool)
        keys = ev.add(assemblies)
        n_learn = args.n - N_HELD_OUT
        n0 = ev.computed
        res = run_oracle(ev, keys[n_learn:], {"gel": rc}, log=log)
        report["oracle_tenus_a_l_ecart"] = {"duree_s": time.time() - t0, "resolutions": ev.computed - n0,
                                            "resolutions_moyennes": float(np.mean([res[(k, "gel")]["resolutions"]
                                                                                   for k in keys[n_learn:]]))}
        log(f"oracle (tenus à l'écart) : {json.dumps(report['oracle_tenus_a_l_ecart'])}")
        t1, n1 = time.time(), ev.computed
        res.update(run_oracle(ev, keys[:n_learn], {"gel": rc}, log=log,
                              uniform_starts=None if start is None else [start]))
        report["cibles_apprentissage"] = {"duree_s": time.time() - t1, "resolutions": ev.computed - n1,
                                          "resolutions_moyennes": float(np.mean([res[(k, "gel")]["resolutions"]
                                                                                 for k in keys[:n_learn]]))}
        log(f"cibles d'apprentissage : {json.dumps(report['cibles_apprentissage'])}")
        oracle_actions = [res[(k, "gel")]["action"] for k in keys]
        targets = [torch.tensor(a, dtype=torch.long) for a in oracle_actions]
        data = Data(cfg)                        # normalisation : les 2 000 assemblages d'entraînement
        learn, valid = np.arange(n_learn - N_VALID), np.arange(n_learn - N_VALID, n_learn)
        held = np.arange(n_learn, args.n)
        for name, adjacency in (("avec_graphe", True), ("sans_graphe", False)):
            graphs = tensors(assemblies, adjacency)
            a_scale = data.a_scale if adjacency else 1.0
            policy, info = fit(cfg, (data.x_mean, data.x_std, a_scale), graphs, targets, learn, valid, seed=0)
            report[name] = {"entrainement": info}
            for part, idx in (("tenus_a_l_ecart", held), ("apprentissage", np.concatenate([learn, valid]))):
                acts = argmax_actions(policy, graphs, idx)
                report[name][part] = score(ev, [keys[i] for i in idx], acts, [oracle_actions[i] for i in idx], rc,
                                           cal["meilleur_uniforme"])
            torch.save(model_record(policy, cfg, len(level_sizes(cfg)), {"sans_graphe": not adjacency,
                                                                          "methode": "imitation"}),
                       out_dir / ("model.pt" if adjacency else "model_sans_graphe.pt"))
            log(f"{name} : {json.dumps(report[name])}")
        ev.save()
    level_use = np.concatenate(oracle_actions)
    report["usage_niveaux_oracle"] = [float(np.mean(level_use == lv)) for lv in range(len(level_sizes(cfg)))]
    report["duree_totale_s"] = time.time() - t0
    report["actions_oracle"] = {str(a.seed): list(o) for a, o in zip(assemblies, oracle_actions)}
    (out_dir / "imitation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log("écrit " + str(out_dir / "imitation.json"))


if __name__ == "__main__":
    main()
