"""T11 : évaluation sur le jeu de test (docs/plan_complexification.md, T11). Relançable : les
termes de chaque (assemblage, action) sont relus dans le cache, seules les actions nouvelles sont
résolues.

Méthodes : oracle (départs uniformes + action de la GNN PPO), meilleur uniforme (niveau choisi en
calibration), chaque uniforme, H1 et H2 (réglages de la calibration), aléatoire (64 tirages par
assemblage), GNN PPO (argmax), GNN PPO stochastique (16 tirages), GNN par imitation, GNN par
imitation sans graphe.

Mesures, en moyenne sur les assemblages (moyenne des tirages pour les méthodes stochastiques) :
r, Tps, Err (relatif et en K), Seuil, part de la marge, niveaux utilisés ; par composant, taux de
dépassements manqués (M_f > T_crit >= M_g, rapporté aux composants avec M_f > T_crit) et de
fausses alertes (M_f <= T_crit < M_g, rapporté aux composants avec M_f <= T_crit) ; justesse du
verdict par assemblage (« au moins un composant dépasse » comme en référence). Écarts appariés
avec erreurs types ; ventilation par n.

GNN supplémentaires (docs/plan_reparation_gnn.md, T8) : --gnn nom=chemin/model.pt, répétable ;
l'argmax de chacune est évalué (méthode gnn_<nom>, sans graphe si le modèle l'indique) et sert de
départ supplémentaire à l'oracle, comme l'action de la GNN PPO (ND09) ; écarts appariés contre le
meilleur uniforme, H1, H2 et la GNN PPO.

Lancer avec : uv run python src/evaluate.py [--processus 7] [--ppo results/v3/ppo] [--gnn nom=chemin/model.pt ...]
Écrit results/v3/eval.json et figures/v3/{erreur_cout, courbes_entrainement, niveaux}.png.
"""

import parallel  # noqa: F401  (un seul fil BLAS, avant numpy)

import argparse
import csv
import json

import numpy as np

import baselines
from config import ROOT, figures_dir, load_config, physics_hash, results_dir
from generator import generate_assembly
from graph import build_graph
from mesh import level_sizes
from oracle import Evaluator, run_oracle

if __name__ != "__mp_main__":
    import torch

    from policy import make_policy

N_STOCHASTIC = 16


def load_policy(path):
    m = torch.load(path, weights_only=False)
    policy = make_policy(m["in_dim"], m["K"], m["hidden"], m["L"], m.get("architecture", "profonde"))
    policy.load_state_dict(m["state_dict"])
    return policy.eval(), m


def gnn_probs(policy, assemblies, adjacency=True):
    out = []
    with torch.no_grad():
        for a in assemblies:
            A, X = build_graph(a)
            A = A if adjacency else np.zeros_like(A)
            out.append(policy(torch.tensor(A, dtype=torch.float32), torch.tensor(X, dtype=torch.float32)).numpy())
    return out


def sample(P, count, seed):
    rng = np.random.default_rng(seed)
    cum = P.cumsum(0)                                       # (L, n)
    u = rng.random((count, P.shape[1]))
    return [tuple(int(v) for v in (u[c][None, :] > cum).sum(0).clip(0, P.shape[0] - 1)) for c in range(count)]


def metrics(ev, keys, actions, rc, L):
    """actions[i] : liste d'actions de l'assemblage keys[i] (une seule pour une méthode déterministe)."""
    per = {f: [] for f in ("r", "tps", "err", "err_K", "seuil", "verdict")}
    missed = exceed = false = safe = 0.0
    levels = np.zeros(L)
    for k, acts in zip(keys, actions):
        d = ev.details(k, acts, rc)
        info = ev.info[k]
        for f in ("r", "tps", "err", "err_K", "seuil"):
            per[f].append(float(np.mean(d[f])))
        hot_f = info.Mf > info.T_crit
        hot_g = d["Mg"] > info.T_crit                       # (tirages, m)
        missed += float(np.mean((hot_f & ~hot_g).sum(1)))
        false += float(np.mean((~hot_f & hot_g).sum(1)))
        exceed += hot_f.sum()
        safe += (~hot_f).sum()
        per["verdict"].append(float(np.mean(hot_g.any(1) == hot_f.any())))
        levels += np.bincount(np.concatenate([np.asarray(a) for a in acts]), minlength=L) / len(acts)
    out = {f: float(np.mean(v)) for f, v in per.items()}
    out.update(taux_depassements_manques=missed / exceed if exceed else 0.0,
               taux_fausses_alertes=false / safe if safe else 0.0,
               justesse_verdict=out.pop("verdict"), niveaux=[float(x) for x in levels / levels.sum()])
    return out, np.array(per["r"])


def paired(a, b):
    d = a - b
    return {"ecart": float(d.mean()), "erreur_type": float(d.std(ddof=1) / np.sqrt(len(d))),
            "z": float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))) if d.std() > 0 else 0.0,
            "meilleur": int((d > 1e-12).sum()), "moins_bon": int((d < -1e-12).sum())}


def plot_error_cost(results, figures, best_uniform, L):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, key, label in ((axes[0], "err", "Err relatif (Err / ΔT_f)"), (axes[1], "err_K", "Err [K]")):
        u = [results[f"uniforme_{lv}"] for lv in range(L)]
        ax.plot([v["tps"] for v in u], [v[key] for v in u], "-", color="0.6", lw=1, zorder=1)
        for i, (name, v) in enumerate(results.items()):
            marker = "D" if name.startswith("uniforme") else "*" if "gnn" in name else "o"
            ax.scatter(v["tps"], v[key], s=120 if marker == "*" else 60, marker=marker, color=f"C{i % 10}", zorder=3,
                       label=f"{name} (r = {v['r']:.3f})")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Tps = (N / N_f)^1.5, moyenne sur le test")
        ax.set_ylabel(f"{label}, moyenne sur le test")
        ax.grid(alpha=0.3, which="both")
    axes[0].legend(fontsize=7, loc="upper right")
    axes[0].set_title(f"Front erreur–coût (gris : actions uniformes ; meilleur uniforme = niveau {best_uniform})")
    axes[1].set_title("Même chose, erreur en kelvins")
    fig.tight_layout()
    fig.savefig(figures / "erreur_cout.png", dpi=120)
    plt.close(fig)


def plot_levels(results, figures, names, L):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4.5))
    width = 0.8 / len(names)
    for i, name in enumerate(names):
        ax.bar(np.arange(L) + i * width, results[name]["niveaux"], width, label=name)
    ax.set_xticks(np.arange(L) + 0.4 - width / 2, [f"niveau {lv}" for lv in range(L)])
    ax.set_ylabel("part des plaques")
    ax.set_title("Usage des niveaux sur le test")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "niveaux.png", dpi=120)
    plt.close(fig)


def plot_training(run_dir, figures, L):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(run_dir / "train_log.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with open(run_dir / "train_eval.csv", newline="", encoding="utf-8") as f:
        ev = list(csv.DictReader(f))
    last = max(int(r["relance"]) for r in rows)
    rows = [r for r in rows if int(r["relance"]) == last]
    ev = [r for r in ev if int(r["relance"]) == last]
    it = np.array([int(r["iter"]) for r in rows])
    col = lambda k: np.array([float(r[k]) for r in rows])  # noqa: E731
    w = 50
    smooth = lambda x: np.convolve(x, np.ones(w) / w, mode="valid")  # noqa: E731
    its = it[w - 1:]
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    ax[0, 0].plot(it, col("r_moy"), color="0.8", lw=0.5, label="r moyen du lot (tirages)")
    ax[0, 0].plot(its, smooth(col("r_moy")), color="C0", label=f"moyenne glissante ({w} it.)")
    ax[0, 0].plot([int(r["iter"]) for r in ev], [float(r["r_deterministe"]) for r in ev], "o-", color="C3", ms=3,
                  label="politique déterministe, 50 assemblages de suivi")
    ax[0, 0].set_title("Récompense")
    ax[0, 0].legend(fontsize=8)
    for k, c in (("tps", "C0"), ("err", "C1"), ("seuil", "C2")):
        ax[0, 1].plot(its, smooth(col(k)), color=c, label=k)
    ax[0, 1].set_yscale("log")
    ax[0, 1].set_title("Termes de la pénalité (moyenne glissante, tirages)")
    ax[0, 1].legend(fontsize=8)
    ax[1, 0].plot(it, col("entropie"), color="C4")
    ax[1, 0].set_title(f"Entropie moyenne par plaque (max ln {L} = {np.log(L):.2f})")
    for lv in range(L):
        ax[1, 1].plot(its, smooth(col(f"frac_{lv}")), color=f"C{lv}", label=f"niveau {lv}")
    ax[1, 1].set_title("Fraction de chaque niveau dans les tirages")
    ax[1, 1].legend(fontsize=8)
    for a in ax.flat:
        a.set_xlabel("itération")
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures / "courbes_entrainement.png", dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processus", type=int)
    ap.add_argument("--ppo", default="results/v3/ppo", help="dossier de l'entraînement PPO évalué")
    ap.add_argument("--imitation", default="results/v3/imitation")
    ap.add_argument("--sortie", default=None, help="fichier de résultats (défaut : results/v3/eval.json)")
    ap.add_argument("--figures", default=None, help="dossier des figures (défaut : figures/v3)")
    ap.add_argument("--departs", default=None, help="départs uniformes de l'oracle, ex. 1,2,3 (ND09)")
    ap.add_argument("--aleatoire", type=int, default=baselines.N_RANDOM, help="tirages de la politique aléatoire")
    ap.add_argument("--gnn", action="append", default=[], metavar="NOM=CHEMIN",
                    help="GNN supplémentaire (model.pt), évaluée en argmax et donnée comme départ à l'oracle ; répétable")
    args = ap.parse_args()
    pieces = [s.split("=", 1) for s in args.gnn]
    specs = dict(p for p in pieces if len(p) == 2)
    if len(specs) != len(args.gnn) or any(not n or not p for n, p in specs.items()):
        ap.error("--gnn attend nom=chemin, avec des noms distincts")
    starts = [int(x) for x in args.departs.split(",")] if args.departs else None
    cfg = load_config()
    if "gel" not in cfg or cfg["gel"]["empreinte_physique"] != physics_hash(cfg):
        raise SystemExit("la configuration doit être gelée (T7) avant l'évaluation")
    rc, L = cfg["recompense"], len(level_sizes(cfg))
    cal = json.loads((results_dir(cfg) / "calibration.json").read_text(encoding="utf-8"))["final"]
    best = cal["meilleur_uniforme"]
    test = [generate_assembly(s, cfg["generateur"]) for s in range(*cfg["graines"]["test"])]

    ppo_policy, _ = load_policy(ROOT / args.ppo / "model.pt")
    P_ppo = gnn_probs(ppo_policy, test)
    gnn = [tuple(int(v) for v in P.argmax(0)) for P in P_ppo]
    imit, _ = load_policy(ROOT / args.imitation / "model.pt")
    imit_ng, _ = load_policy(ROOT / args.imitation / "model_sans_graphe.pt")
    extra = {}
    for name, path in specs.items():
        pol, rec = load_policy(ROOT / path)
        extra[name] = [tuple(int(v) for v in P.argmax(0))
                       for P in gnn_probs(pol, test, adjacency=not rec.get("sans_graphe", False))]

    with parallel.make_pool(args.processus or cfg["budget"]["processus"]) as pool:
        ev = Evaluator(cfg, pool)
        keys = ev.add(test)
        res = run_oracle(ev, keys, {"gel": rc}, uniform_starts=starts,
                         extra_starts={k: [a] + [acts[j] for acts in extra.values()]
                                       for j, (k, a) in enumerate(zip(keys, gnn))})
        est = pool.map(baselines.h2_estimates_task, [(a, cfg) for a in test], chunksize=1)
        methods = {
            "oracle": [[res[(k, "gel")]["action"]] for k in keys],
            "meilleur_uniforme": [[baselines.uniform_action(a, best)] for a in test],
            **{f"uniforme_{lv}": [[baselines.uniform_action(a, lv)] for a in test] for lv in range(L)},
            "H1": [[baselines.h1_action(a, *cal["H1"])] for a in test],
            "H2": [[baselines.h2_action(a, e[0], *cal["H2"])] for a, e in zip(test, est)],
            "aleatoire": [baselines.random_actions(a, L, args.aleatoire) for a in test],
            "gnn_ppo": [[a] for a in gnn],
            "gnn_ppo_stochastique": [sample(P, N_STOCHASTIC, a.seed) for P, a in zip(P_ppo, test)],
            "gnn_imitation": [[tuple(int(v) for v in P.argmax(0))] for P in gnn_probs(imit, test)],
            "gnn_imitation_sans_graphe": [[tuple(int(v) for v in P.argmax(0))]
                                          for P in gnn_probs(imit_ng, test, adjacency=False)],
            **{f"gnn_{name}": [[a] for a in acts] for name, acts in extra.items()},
        }
        ev.ensure((k, a) for acts in methods.values() for k, al in zip(keys, acts) for a in al)
        ev.save()

    results, per_asm = {}, {}
    for name, acts in methods.items():
        results[name], per_asm[name] = metrics(ev, keys, acts, rc, L)
    margin = results["oracle"]["r"] - results["meilleur_uniforme"]["r"]
    for name, v in results.items():
        v["part_de_la_marge"] = (v["r"] - results["meilleur_uniforme"]["r"]) / margin
    sizes = np.array([len(a.plates) for a in test])
    by_n = {}
    for n in sorted(set(sizes)):
        m = sizes == n
        mu, mo = per_asm["meilleur_uniforme"][m].mean(), per_asm["oracle"][m].mean()
        by_n[str(n)] = {"n_assemblages": int(m.sum()),
                        **{name: {"r": float(r[m].mean()), "part_de_la_marge": float((r[m].mean() - mu) / (mo - mu))}
                           for name, r in per_asm.items()}}
    pairs = {f"gnn_ppo - {other}": paired(per_asm["gnn_ppo"], per_asm[other])
             for other in ("meilleur_uniforme", "H1", "H2", "gnn_imitation", "gnn_ppo_stochastique", "aleatoire")}
    pairs["gnn_imitation - gnn_imitation_sans_graphe"] = paired(per_asm["gnn_imitation"],
                                                                per_asm["gnn_imitation_sans_graphe"])
    for name in extra:
        for other in ("meilleur_uniforme", "H1", "H2", "gnn_ppo"):
            pairs[f"gnn_{name} - {other}"] = paired(per_asm[f"gnn_{name}"], per_asm[other])
    out = {
        "empreinte_physique": physics_hash(cfg), "graines_test": cfg["graines"]["test"], "n_assemblages": len(test),
        "poids": {"beta": rc["beta"], "gamma": rc["gamma"]}, "meilleur_uniforme": best,
        "departs_uniformes_oracle": starts, "tirages_aleatoire": args.aleatoire, "gnn_supplementaires": specs,
        "marge_relative": margin / abs(results["meilleur_uniforme"]["r"]),
        "methodes": results, "ecarts_apparies": pairs, "par_n": by_n,
        "oracle_depart_gnn_gagnant": int(sum(res[(k, "gel")]["depart"] == g for k, g in zip(keys, gnn))),
        "oracle_resolutions_moyennes": float(np.mean([res[(k, "gel")]["resolutions"] for k in keys])),
        "gnn_egal_oracle": float(np.mean([g == res[(k, "gel")]["action"] for k, g in zip(keys, gnn)])),
        "H2_tps_resolution_grossiere": float(np.mean([(e[1] / ev.info[k].N_f) ** 1.5 for e, k in zip(est, keys)])),
        "actions": {name: {str(a.seed): [list(x) for x in al] for a, al in zip(test, acts)}
                    for name, acts in methods.items() if name not in ("aleatoire", "gnn_ppo_stochastique")},
    }
    path = ROOT / args.sortie if args.sortie else results_dir(cfg) / "eval.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    figures = ROOT / args.figures if args.figures else figures_dir(cfg)
    figures.mkdir(parents=True, exist_ok=True)
    plot_error_cost(results, figures, best, L)
    plot_levels(results, figures, ["oracle", "gnn_ppo", "gnn_imitation", "H2", "meilleur_uniforme"]
                + [f"gnn_{name}" for name in extra], L)
    plot_training(ROOT / args.ppo, figures, L)
    print(json.dumps({k: v for k, v in out.items() if k != "actions"}, indent=1))


if __name__ == "__main__":
    main()
