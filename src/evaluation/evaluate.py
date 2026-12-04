"""Évaluation sur le jeu de test. Relançable : les termes de chaque (assemblage, action) sont relus
dans le cache, seules les actions nouvelles sont résolues.

Méthodes : oracle (départs uniformes + action de chaque GNN évaluée), meilleur uniforme (niveau
choisi en calibration), chaque uniforme, H1 et H2 (réglages de la calibration), aléatoire (64
tirages par assemblage), et chaque GNN donnée par --gnn nom=chemin/model.pt (répétable) : son argmax
est évalué (méthode gnn_<nom>, sans graphe si le modèle l'indique) et sert de départ supplémentaire
à l'oracle.

Mesures, en moyenne sur les assemblages (moyenne des tirages pour les méthodes stochastiques) :
r, Tps, Err (relatif et en K), Seuil, part de la marge, niveaux utilisés ; par composant, taux de
dépassements manqués (M_f > T_crit >= M_g, rapporté aux composants avec M_f > T_crit) et de
fausses alertes (M_f <= T_crit < M_g, rapporté aux composants avec M_f <= T_crit) ; justesse du
verdict par assemblage (« au moins un composant dépasse » comme en référence). Écarts appariés
(chaque GNN contre le meilleur uniforme, H1 et H2) avec erreurs types ; ventilation par n.

Lancer avec : uv run python src/evaluation/evaluate.py [--processus 7] [--departs 1,2,3] --gnn nom=chemin/model.pt ...
Écrit results/v3/eval.json (ou --sortie) et figures/v3/{erreur_cout, niveaux}.png (ou --figures).
Commande de l'évaluation des deux GNN du projet : docs/rapport_reparation.md, section 8.
"""

if __name__ in ("__main__", "__mp_main__"):  # lancé directement : rendre src/ importable
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import parallel  # noqa: F401  (un seul fil BLAS, avant numpy)

import argparse
import json

import numpy as np

from baselines import baselines
from config import ROOT, figures_dir, load_config, physics_hash, results_dir
from problem.generator import generate_assembly
from learning.graph import build_graph
from problem.mesh import level_sizes
from baselines.oracle import Evaluator, run_oracle

if __name__ != "__mp_main__":
    import torch

    from learning.policy import make_policy

def load_policy(path):
    m = torch.load(path, weights_only=False)
    policy = make_policy(m["in_dim"], m["K"], m["hidden"], m["L"], m.get("architecture"))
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processus", type=int)
    ap.add_argument("--sortie", default=None, help="fichier de résultats (défaut : results/v3/eval.json)")
    ap.add_argument("--figures", default=None, help="dossier des figures (défaut : figures/v3)")
    ap.add_argument("--departs", default=None, help="départs uniformes de l'oracle, ex. 1,2,3 (ND09)")
    ap.add_argument("--aleatoire", type=int, default=baselines.N_RANDOM, help="tirages de la politique aléatoire")
    ap.add_argument("--gnn", action="append", default=[], metavar="NOM=CHEMIN",
                    help="GNN supplémentaire (model.pt), évaluée en argmax et donnée comme départ à l'oracle ; répétable")
    args = ap.parse_args()
    pieces = [s.split("=", 1) for s in args.gnn]
    specs = dict(p for p in pieces if len(p) == 2)
    if not specs or len(specs) != len(args.gnn) or any(not n or not p for n, p in specs.items()):
        ap.error("--gnn attend nom=chemin (au moins une), avec des noms distincts")
    starts = [int(x) for x in args.departs.split(",")] if args.departs else None
    cfg = load_config()
    if "gel" not in cfg or cfg["gel"]["empreinte_physique"] != physics_hash(cfg):
        raise SystemExit("la configuration doit être gelée (T7) avant l'évaluation")
    rc, L = cfg["recompense"], len(level_sizes(cfg))
    cal = json.loads((results_dir(cfg) / "calibration.json").read_text(encoding="utf-8"))["final"]
    best = cal["meilleur_uniforme"]
    test = [generate_assembly(s, cfg["generateur"]) for s in range(*cfg["graines"]["test"])]

    extra = {}
    for name, path in specs.items():
        pol, rec = load_policy(ROOT / path)
        extra[name] = [tuple(int(v) for v in P.argmax(0))
                       for P in gnn_probs(pol, test, adjacency=not rec.get("sans_graphe", False))]

    with parallel.make_pool(args.processus or cfg["budget"]["processus"]) as pool:
        ev = Evaluator(cfg, pool)
        keys = ev.add(test)
        res = run_oracle(ev, keys, {"gel": rc}, uniform_starts=starts,
                         extra_starts={k: [acts[j] for acts in extra.values()] for j, k in enumerate(keys)})
        est = pool.map(baselines.h2_estimates_task, [(a, cfg) for a in test], chunksize=1)
        methods = {
            "oracle": [[res[(k, "gel")]["action"]] for k in keys],
            "meilleur_uniforme": [[baselines.uniform_action(a, best)] for a in test],
            **{f"uniforme_{lv}": [[baselines.uniform_action(a, lv)] for a in test] for lv in range(L)},
            "H1": [[baselines.h1_action(a, *cal["H1"])] for a in test],
            "H2": [[baselines.h2_action(a, e[0], *cal["H2"])] for a, e in zip(test, est)],
            "aleatoire": [baselines.random_actions(a, L, args.aleatoire) for a in test],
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
    pairs = {}
    for name in extra:
        for other in ("meilleur_uniforme", "H1", "H2"):
            pairs[f"gnn_{name} - {other}"] = paired(per_asm[f"gnn_{name}"], per_asm[other])
    out = {
        "empreinte_physique": physics_hash(cfg), "graines_test": cfg["graines"]["test"], "n_assemblages": len(test),
        "poids": {"beta": rc["beta"], "gamma": rc["gamma"]}, "meilleur_uniforme": best,
        "departs_uniformes_oracle": starts, "tirages_aleatoire": args.aleatoire, "gnn_supplementaires": specs,
        "marge_relative": margin / abs(results["meilleur_uniforme"]["r"]),
        "methodes": results, "ecarts_apparies": pairs, "par_n": by_n,
        "oracle_resolutions_moyennes": float(np.mean([res[(k, "gel")]["resolutions"] for k in keys])),
        "H2_tps_resolution_grossiere": float(np.mean([(e[1] / ev.info[k].N_f) ** 1.5 for e, k in zip(est, keys)])),
        "actions": {name: {str(a.seed): [list(x) for x in al] for a, al in zip(test, acts)}
                    for name, acts in methods.items() if name != "aleatoire"},
    }
    path = ROOT / args.sortie if args.sortie else results_dir(cfg) / "eval.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    figures = ROOT / args.figures if args.figures else figures_dir(cfg)
    figures.mkdir(parents=True, exist_ok=True)
    plot_error_cost(results, figures, best, L)
    plot_levels(results, figures, ["oracle", "H2", "meilleur_uniforme"] + [f"gnn_{name}" for name in extra], L)
    print(json.dumps({k: v for k, v in out.items() if k != "actions"}, indent=1))


if __name__ == "__main__":
    main()
