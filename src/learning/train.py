"""Entraînement PPO de la politique GNN, v3.

Une itération : B assemblages du jeu d'entraînement fixe (2 000), G actions tirées par assemblage
avec la politique courante (loi produit sur les plaques), termes calculés en parallèle (cache en
mémoire), avantages leave-one-out normalisés par assemblage, puis `epochs` passes de PPO en
mini-lots, avec un bonus sur l'entropie de la loi jointe.

Journal : une ligne par itération (train_log.csv), avec la part des échantillons écrêtés et le KL
approché de la dernière passe ; toutes les 100 itérations, politique déterministe sur les 50
assemblages de suivi (graines d'entraînement 0 à 49), entropie par plaque, fraction de chaque niveau
dans les tirages, résolutions nouvelles par itération, P(niveau <= 1) moyen sur les plaques avec et
sans composant, part des argmax non uniformes (train_eval.csv). La meilleure politique déterministe
du suivi est gardée dans model_meilleur.pt.

Règles de relance (au plus 2 en tout ; la politique repart de zéro, ou de --init, les minutes
s'accumulent ; désactivées par --sans-relance) :
  - effondrement : un niveau qui sert dans au moins 5 % des choix de l'oracle en calibration tombe
    sous 1 % des tirages pendant 500 itérations -> bonus d'entropie doublé ;
  - pas d'apprentissage : après 1 500 itérations, r déterministe sur le suivi n'est pas meilleur
    que le meilleur uniforme -> lr = 1e-3.

Par tranches : un lancement s'arrête après --minutes (la tranche de la configuration au plus) avec
un point de reprise ; --resume repart de ce point (mêmes options). Fin à budget.iterations
itérations ou budget.minutes_entrainement minutes cumulées ; --iterations et --budget-minutes les
remplacent (--budget-minutes remplace aussi la tranche : un seul lancement). Le PID est écrit dans
results/v3/train.pid.

Politique : GNN résiduelle (src/learning/policy.py), K = 3 par défaut.

Lancer avec : uv run python src/learning/train.py [--resume] [--minutes 55] [--dossier results/v3/ppo] [--graine 0]
              [--K 3] [--init chemin/model.pt] [--ecart-init 0.1] [--sans-relance]
              [--lr 1e-4] [--entropie 0.01] [--iterations 2000] [--budget-minutes 70]
Commandes des deux GNN du projet (professeur + PPO, PPO de zéro) : docs/rapport_reparation.md, section 8.
"""

if __name__ in ("__main__", "__mp_main__"):  # lancé directement : rendre src/ importable
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import parallel  # noqa: F401  (un seul fil BLAS, avant numpy)

import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from baselines import baselines
from config import ROOT, load_config, results_dir
from problem.generator import generate_assembly
from learning.graph import FEATURES, build_graph
from problem.mesh import level_sizes
from baselines.oracle import Evaluator

if __name__ != "__mp_main__":   # les processus de calcul (spawn) n'ont pas besoin de torch
    import torch

    from learning import ppo
    from learning.policy import ARCHITECTURES, make_policy

N_SUIVI = 50          # assemblages d'entraînement suivis (graines 0 à 49)
EVAL_EVERY = 100      # itérations entre deux mesures de la politique déterministe
SAVE_EVERY = 25       # itérations entre deux points de reprise
N_RANDOM_SUIVI = 16   # tirages de la politique aléatoire par assemblage de suivi (bilan final)
COLLAPSE_FRAC, COLLAPSE_ITERS, COLLAPSE_ORACLE = 0.01, 500, 0.05
NO_LEARNING_AT = 1500


class Data:
    """Jeu d'entraînement fixe : assemblages, graphes en tenseurs, statistiques de normalisation."""

    def __init__(self, cfg, adjacency: bool = True):
        self.assemblies = [generate_assembly(s, cfg["generateur"]) for s in range(*cfg["graines"]["entrainement"])]
        graphs = [build_graph(a) for a in self.assemblies]
        if not adjacency:
            graphs = [(np.zeros_like(A), X) for A, X in graphs]
        self.A = [torch.tensor(A, dtype=torch.float32) for A, _ in graphs]
        self.X = [torch.tensor(X, dtype=torch.float32) for _, X in graphs]
        X_all = np.vstack([X for _, X in graphs])
        self.x_mean, self.x_std = X_all.mean(0), X_all.std(0)
        pos = np.concatenate([A[A > 0] for A, _ in graphs])
        self.a_scale = 1.0 / pos.mean() if len(pos) else 1.0
        self.keys = None

    def batch(self, idx):
        """Graphes idx traités ensemble : A diagonale par blocs, X empilé, appartenance (B, n_tot)."""
        sizes = [len(self.A[i]) for i in idx]
        member = torch.zeros(len(idx), sum(sizes))
        for b, start in enumerate(np.cumsum([0] + sizes[:-1])):
            member[b, start:start + sizes[b]] = 1
        return torch.block_diag(*[self.A[i] for i in idx]), torch.cat([self.X[i] for i in idx]), member, sizes


def split(acts_row, sizes):
    """Découpe un vecteur d'actions (n_tot,) en un tuple par assemblage."""
    out, start = [], 0
    for n in sizes:
        out.append(tuple(int(v) for v in acts_row[start:start + n]))
        start += n
    return out


def greedy(policy, data, idx):
    """Action la plus probable, plaque par plaque, et entropie moyenne par plaque."""
    A, X, _, sizes = data.batch(idx)
    with torch.no_grad():
        logP = policy.log_probs(A, X)
    return split(logP.argmax(0).tolist(), sizes), float(-(logP.exp() * logP).sum(0).mean())


def plate_split(policy, data, idx, has):
    """P(niveau <= 1) moyen sur les plaques avec et sans composant, part des argmax non uniformes :
    une politique qui ne voit pas les composants donne deux valeurs égales et des argmax uniformes."""
    A, X, _, sizes = data.batch(idx)
    with torch.no_grad():
        P = policy(A, X)
    p01 = (P[0] + P[1]).numpy()
    acts = split(P.argmax(0).tolist(), sizes)
    return float(p01[has].mean()), float(p01[~has].mean()), float(np.mean([len(set(a)) > 1 for a in acts]))


def mean_reward(ev, data, idx, actions, rc):
    keys = [data.keys[i] for i in idx]
    ev.ensure(zip(keys, actions))
    return float(np.mean([ev.rewards(k, [a], rc)[0] for k, a in zip(keys, actions)]))


def ppo_iteration(policy, opt, data, ev, idx, p, gen, rc, L):
    """Une itération de PPO ; renvoie les mesures du journal."""
    B, G = len(idx), p["G"]
    A, X, member, sizes = data.batch(idx)
    with torch.no_grad():
        logP = policy.log_probs(A, X)                                   # (L, n_tot)
        acts = torch.multinomial(logP.exp().T, G, replacement=True, generator=gen).T   # (G, n_tot)
        logp_old = (logP.gather(0, acts) @ member.T).T                 # (B, G)
        entropy = float(-(logP.exp() * logP).sum(0).mean())
    per_asm = [split(acts[g].tolist(), sizes) for g in range(G)]       # per_asm[g][b]
    keys = [data.keys[i] for i in idx]
    n_new = ev.ensure((keys[b], per_asm[g][b]) for b in range(B) for g in range(G))
    det = [ev.details(keys[b], [per_asm[g][b] for g in range(G)], rc) for b in range(B)]
    R = torch.tensor(np.array([d["r"] for d in det]), dtype=torch.float32)          # (B, G)
    adv = ppo.advantages(R, eps=p.get("eps_avantages", 1e-8), norm=p.get("normalisation_avantages", "lot"))

    flat_b, flat_g = torch.arange(B).repeat_interleave(G), torch.arange(G).repeat(B)
    for _ in range(p["epochs"]):
        clipped, kl = [], []                  # sur la dernière passe seulement (remis à zéro à chaque passe)
        for mb in torch.randperm(B * G, generator=gen).split(p["minibatch"]):
            logP = policy.log_probs(A, X)
            logp = (logP.gather(0, acts) @ member.T).T
            # entropie de la loi jointe = somme des entropies des plaques, moyenne sur les assemblages
            ent = (-(logP.exp() * logP).sum(0) @ member.T).mean()
            b, g = flat_b[mb], flat_g[mb]
            with torch.no_grad():
                d = logp[b, g] - logp_old[b, g]
                clipped.append(float(((d.exp() - 1).abs() > p["clip"]).float().mean()))
                kl.append(float(-d.mean()))
            loss = ppo.ppo_loss(logp[b, g], logp_old[b, g], adv[b, g], p["clip"]) - p["entropie"] * ent
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), p["grad_clip"])
            opt.step()

    mean = lambda f: float(np.mean([d[f] for d in det]))  # noqa: E731
    return {"r_moy": float(R.mean()), "tps": mean("tps"), "err": mean("err"), "seuil": mean("seuil"),
            "entropie": entropy, **{f"frac_{lv}": float((acts == lv).float().mean()) for lv in range(L)},
            "nouvelles_resolutions": n_new, "frac_ecretee": float(np.mean(clipped)), "kl": float(np.mean(kl))}


def append_csv(path, columns, row):
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        if new:
            w.writeheader()
        w.writerow({k: row[k] for k in columns})


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def set_exploration(policy, data, idx, target):
    """Divise les scores par une température tau (dernière couche de rho) choisie par bissection pour
    que, sur les plaques des assemblages idx, la probabilité moyenne de s'écarter de l'argmax vaille
    target. L'argmax ne change pas. Sert au départ d'une politique pré-entraînée presque
    déterministe : sans écart, les G tirages d'un assemblage sont identiques et l'avantage est nul."""
    A, X, _, _ = data.batch(idx)
    with torch.no_grad():
        logits = policy.logits(A, X)
        deviation = lambda tau: float(1 - torch.softmax(logits / tau, dim=1).max(dim=1).values.mean())  # noqa: E731
        lo, hi = math.log(0.05), math.log(1e3)
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if deviation(math.exp(mid)) < target else (lo, mid)
        tau = math.exp((lo + hi) / 2)
        policy.rho[-1].weight.div_(tau)
        policy.rho[-1].bias.div_(tau)
    return tau, deviation(tau)


def new_policy(cfg, data, seed, L, architecture="residuelle", K=3):
    torch.manual_seed(seed)
    policy = make_policy(len(FEATURES), K, cfg["politique"]["cachee"], L, architecture)
    policy.set_normalization(data.x_mean, data.x_std, data.a_scale)
    return policy


def model_record(policy, cfg, L, extra=None):
    return {"state_dict": policy.state_dict(), "in_dim": len(FEATURES), "K": policy.K,
            "architecture": policy.architecture, "hidden": cfg["politique"]["cachee"], "L": L,
            "features": FEATURES, **(extra or {})}


def calibration_targets(cfg):
    """Meilleur uniforme et niveaux surveillés (>= 5 % des choix de l'oracle), lus dans T7."""
    cal = json.loads((results_dir(cfg) / "calibration.json").read_text(encoding="utf-8"))["final"]
    watched = [lv for lv, u in enumerate(cal["usage_niveaux_oracle"]) if u >= COLLAPSE_ORACLE]
    return cal["meilleur_uniforme"], watched


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--minutes", type=float, default=None, help="durée de ce lancement (défaut et maximum : la tranche)")
    ap.add_argument("--dossier", default="results/v3/ppo")
    ap.add_argument("--graine", type=int, default=0)
    ap.add_argument("--sans-graphe", action="store_true", help="adjacence nulle (ablation)")
    ap.add_argument("--architecture", choices=ARCHITECTURES, default="residuelle")
    ap.add_argument("--K", type=int, default=3, help="couches de passage de messages")
    ap.add_argument("--init", default=None, help="model.pt de départ (pré-entraînement) : même architecture et même K")
    ap.add_argument("--ecart-init", type=float, default=None,
                    help="avec --init : probabilité moyenne qu'une plaque s'écarte de l'argmax au départ (ex. 0.1)")
    ap.add_argument("--sans-relance", action="store_true", help="désactive les deux règles de relance")
    ap.add_argument("--lr", type=float, default=None, help="remplace ppo.lr de la configuration")
    ap.add_argument("--entropie", type=float, default=None, help="remplace ppo.entropie de la configuration")
    ap.add_argument("--iterations", type=int, default=None, help="remplace budget.iterations")
    ap.add_argument("--budget-minutes", type=float, default=None,
                    help="remplace budget.minutes_entrainement et la tranche (un seul lancement)")
    args = ap.parse_args()
    t0 = time.time()
    torch.set_num_threads(1)
    cfg = load_config()
    K = args.K
    out = ROOT / args.dossier
    out.mkdir(parents=True, exist_ok=True)
    (results_dir(cfg) / "train.pid").write_text(str(os.getpid()), encoding="utf-8")
    files = {"checkpoint": out / "checkpoint.pt", "model": out / "model.pt", "log": out / "train_log.csv",
             "eval": out / "train_eval.csv", "summary": out / "train_summary.json", "best": out / "model_meilleur.pt"}
    L = len(level_sizes(cfg))
    rc, p, budget = cfg["recompense"], dict(cfg["ppo"]), dict(cfg["budget"])
    p.update({k: v for k, v in (("lr", args.lr), ("entropie", args.entropie)) if v is not None})
    if args.iterations is not None:
        budget["iterations"] = args.iterations
    if args.budget_minutes is not None:
        budget["minutes_entrainement"] = budget["tranche_minutes"] = args.budget_minutes
    launch_minutes = min(args.minutes or budget["tranche_minutes"], budget["tranche_minutes"])
    columns = (["iter", "relance", "r_moy", "tps", "err", "seuil", "entropie"] + [f"frac_{lv}" for lv in range(L)]
               + ["nouvelles_resolutions", "frac_ecretee", "kl", "duree_s", "minutes_cumulees", "lr", "coef_entropie"])
    eval_columns = ["iter", "relance", "r_deterministe", "entropie", "nouvelles_resolutions_moy"] + \
        [f"frac_{lv}" for lv in range(L)] + ["p01_composant", "p01_sans", "argmax_non_uniforme"]
    best_uniform, watched = calibration_targets(cfg)
    data = Data(cfg, adjacency=not args.sans_graphe)
    init = None
    if args.ecart_init is not None and not (args.init and 0 < args.ecart_init < 1 - 1 / L):
        raise SystemExit(f"--ecart-init demande --init et une valeur dans ]0, {1 - 1 / L:.2f}[")
    if args.init:
        init = torch.load(ROOT / args.init, weights_only=False)
        if (init.get("architecture"), init["K"]) != (args.architecture, K):
            raise SystemExit(f"--init : {args.init} est une politique {init.get('architecture')} "
                             f"K = {init['K']}, pas {args.architecture} K = {K}")

    if args.resume:
        state = torch.load(files["checkpoint"], weights_only=False)
        if state.get("termine"):
            print("Entraînement déjà terminé.")
            return
        if (state.get("architecture"), state.get("K")) != (args.architecture, K):
            raise SystemExit("--resume : reprendre avec les mêmes --architecture et --K que le lancement")
        state.setdefault("meilleur_r", -np.inf)
        state.setdefault("meilleur_iteration", None)
    else:
        for f in files.values():
            f.unlink(missing_ok=True)
        state = {"iteration": 0, "minutes": 0.0, "relances": 0, "changements": [], "lr": p["lr"],
                 "entropie": p["entropie"], "termine": False, "sous_1pc": {str(lv): 0 for lv in watched},
                 "architecture": args.architecture, "K": K, "init": args.init, "meilleur_r": -np.inf,
                 "meilleur_iteration": None}
    p["lr"], p["entropie"] = state["lr"], state["entropie"]

    def fresh(relances):
        pol = new_policy(cfg, data, 1000 * args.graine + relances, L, args.architecture, K)
        if init is not None:              # la politique pré-entraînée, poids et normalisation compris
            pol.load_state_dict(init["state_dict"])
            if args.ecart_init is not None:
                tau, dev = set_exploration(pol, data, list(range(N_SUIVI)), args.ecart_init)
                state.setdefault("temperature_init", tau)     # en reprise, les poids viennent du point de reprise
                print(f"départ : {args.init}, température {tau:.3f} -> écart moyen à l'argmax {dev:.3f} "
                      f"par plaque (suivi)", flush=True)
        return (pol, torch.optim.Adam(pol.parameters(), lr=p["lr"]),
                torch.Generator().manual_seed(10_000 + 1000 * args.graine + relances),
                np.random.default_rng(20_000 + 1000 * args.graine + relances))

    policy, opt, gen, rng = fresh(state["relances"])
    if args.resume:
        policy.load_state_dict(state["policy"])
        opt.load_state_dict(state["opt"])
        gen.set_state(state["gen"])
        rng.bit_generator.state = state["rng"]
    minutes_before = state["minutes"]

    def minutes():
        return minutes_before + (time.time() - t0) / 60

    def checkpoint():
        state.update(policy=policy.state_dict(), opt=opt.state_dict(), gen=gen.get_state(),
                     rng=rng.bit_generator.state, minutes=minutes())
        save(files["checkpoint"], state)
        save(files["model"], model_record(policy, cfg, L, {"sans_graphe": args.sans_graphe, "graine": args.graine,
                                                           "init": args.init}))

    arret = None
    with parallel.make_pool(budget["processus"]) as pool:
        ev = Evaluator(cfg, pool, persist=False)
        data.keys = ev.add(data.assemblies)
        suivi = list(range(N_SUIVI))
        has_comp = np.concatenate([[any(c.plate == i for c in data.assemblies[s].components)
                                    for i in range(len(data.assemblies[s].plates))] for s in suivi])
        r_best_uniform = mean_reward(ev, data, suivi, [baselines.uniform_action(data.assemblies[i], best_uniform)
                                                        for i in suivi], rc)
        print(f"meilleur uniforme (niveau {best_uniform}) sur le suivi : r = {r_best_uniform:.4f} ; "
              f"niveaux surveillés {watched}", flush=True)
        recent = []                       # lignes du journal depuis la dernière mesure
        while True:
            if state["iteration"] >= budget["iterations"]:
                arret = "fin"
                break
            if minutes() >= budget["minutes_entrainement"]:
                arret = "budget"
                break
            if (time.time() - t0) / 60 >= launch_minutes:
                break
            t_it = time.time()
            idx = rng.choice(len(data.A), size=p["B"], replace=False)
            row = ppo_iteration(policy, opt, data, ev, idx, p, gen, rc, L)
            state["iteration"] += 1
            row.update(iter=state["iteration"], relance=state["relances"], duree_s=time.time() - t_it,
                       minutes_cumulees=minutes(), lr=p["lr"], coef_entropie=p["entropie"])
            append_csv(files["log"], columns, row)
            recent.append(row)
            for lv in watched:
                c = state["sous_1pc"]
                c[str(lv)] = c[str(lv)] + 1 if row[f"frac_{lv}"] < COLLAPSE_FRAC else 0

            relaunch = None
            if state["iteration"] % EVAL_EVERY == 0 or state["iteration"] == 1:
                acts, ent = greedy(policy, data, suivi)
                r_det = mean_reward(ev, data, suivi, acts, rc)
                avg = {f: float(np.mean([r[f] for r in recent])) for f in
                       ["nouvelles_resolutions"] + [f"frac_{lv}" for lv in range(L)]}
                p_comp, p_sans, non_unif = plate_split(policy, data, suivi, has_comp)
                append_csv(files["eval"], eval_columns,
                           {"iter": state["iteration"], "relance": state["relances"], "r_deterministe": r_det,
                            "entropie": ent, "nouvelles_resolutions_moy": avg["nouvelles_resolutions"],
                            **{f"frac_{lv}": avg[f"frac_{lv}"] for lv in range(L)},
                            "p01_composant": p_comp, "p01_sans": p_sans, "argmax_non_uniforme": non_unif})
                print(f"it {state['iteration']:5d} | r {row['r_moy']:.4f} | r_det(50) {r_det:.4f} "
                      f"(unif {r_best_uniform:.4f}) | tps {row['tps']:.4f} err {row['err']:.4f} "
                      f"seuil {row['seuil']:.4f} | H {ent:.3f} | niveaux "
                      f"{'/'.join(f'{avg[f"frac_{lv}"]:.2f}' for lv in range(L))} | P(<=1) comp/sans "
                      f"{p_comp:.2f}/{p_sans:.2f} | non unif {non_unif:.2f} | écrêté {row['frac_ecretee']:.2f} "
                      f"kl {row['kl']:.4f} | nouvelles {avg['nouvelles_resolutions']:.0f} | {row['duree_s']:.1f} s | "
                      f"{row['minutes_cumulees']:.1f} min", flush=True)
                recent = []
                if r_det > state["meilleur_r"]:
                    state.update(meilleur_r=r_det, meilleur_iteration=state["iteration"])
                    save(files["best"], model_record(policy, cfg, L, {
                        "sans_graphe": args.sans_graphe, "graine": args.graine, "init": args.init,
                        "iteration": state["iteration"], "relance": state["relances"], "r_suivi": r_det}))
                # une seule fois : la relance passe lr à 1e-3, la refaire ne changerait rien (ND11)
                if state["iteration"] == NO_LEARNING_AT and r_det <= r_best_uniform and p["lr"] != 1e-3:
                    relaunch = ("pas d'apprentissage", {"lr": 1e-3})
            collapsed = [lv for lv in watched if state["sous_1pc"][str(lv)] >= COLLAPSE_ITERS]
            if collapsed and relaunch is None:
                relaunch = (f"effondrement des niveaux {collapsed}", {"entropie": 2 * p["entropie"]})
            if relaunch is not None and state["relances"] < 2 and not args.sans_relance:
                reason, change = relaunch
                state["relances"] += 1
                state["changements"].append({"relance": state["relances"], "raison": reason,
                                             "apres_iterations": state["iteration"], "minutes": minutes(),
                                             "avant": {"lr": p["lr"], "entropie": p["entropie"]}, "apres": change})
                p.update(change)
                state.update(iteration=0, lr=p["lr"], entropie=p["entropie"],
                             sous_1pc={str(lv): 0 for lv in watched})
                policy, opt, gen, rng = fresh(state["relances"])
                print(f"RELANCE {state['relances']} : {reason} -> {change}", flush=True)
                checkpoint()
                continue
            if state["iteration"] % SAVE_EVERY == 0:
                checkpoint()

        if arret is not None:
            state["termine"] = True
            checkpoint()
            acts, ent = greedy(policy, data, suivi)
            r_pol = mean_reward(ev, data, suivi, acts, rc)
            rand_idx = [i for i in suivi for _ in range(N_RANDOM_SUIVI)]
            rand_acts = [a for i in suivi for a in baselines.random_actions(data.assemblies[i], L, N_RANDOM_SUIVI)]
            r_rand = mean_reward(ev, data, rand_idx, rand_acts, rc)
            summary = {"iterations": state["iteration"], "minutes": minutes(), "arret": arret,
                       "relances": state["relances"], "changements": state["changements"],
                       "r_politique_suivi": r_pol, "r_aleatoire_suivi": r_rand, "r_meilleur_uniforme_suivi": r_best_uniform,
                       "meilleur_que_aleatoire": r_pol > r_rand, "meilleur_que_uniforme": r_pol > r_best_uniform,
                       "entropie_fin": ent, "n_suivi": N_SUIVI, "tirages_aleatoires_par_assemblage": N_RANDOM_SUIVI,
                       "G": p["G"], "lr": p["lr"], "entropie": p["entropie"], "graine": args.graine,
                       "sans_graphe": args.sans_graphe, "architecture": args.architecture, "K": K, "init": args.init,
                       "sans_relance": args.sans_relance, "ecart_init": args.ecart_init,
                       "temperature_init": state.get("temperature_init"), "meilleur_r_suivi": state["meilleur_r"],
                       "meilleur_iteration": state["meilleur_iteration"]}
            files["summary"].write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print("Terminé :", json.dumps(summary, indent=2), flush=True)
        else:
            checkpoint()
            print(f"Tranche finie à l'itération {state['iteration']} ({state['minutes']:.1f} min cumulées) : "
                  f"reprendre avec --resume.", flush=True)


if __name__ == "__main__":
    main()
