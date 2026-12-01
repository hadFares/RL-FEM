"""Évaluation sur le jeu de test (docs/consignes_nuit.md §7).

Méthodes : politique GNN déterministe (argmax plaque par plaque), tout F, tout G, tout U,
politique aléatoire uniforme et optimum exhaustif. Toutes les actions des assemblages de test
(n <= n_max_exhaustif) sont résolues une fois (tables exhaustives, gardées en cache) ; chaque
méthode est ensuite lue dans ces tables. Pour la politique aléatoire, on prend l'espérance exacte
(moyenne sur les 3^n actions).

Mesures, moyennes sur les assemblages : r, Tps, Err, Seuil ; taux de dépassements manqués =
plaques avec M_f > T_crit et M_g <= T_crit, rapportées aux plaques avec M_f > T_crit ; taux de
fausses alertes = plaques avec M_f <= T_crit et M_g > T_crit, rapportées aux plaques avec
M_f <= T_crit ; justesse du verdict = part des assemblages où « au moins une pièce dépasse »
reçoit la même réponse qu'en tout fin ; écart à l'optimum = r(optimum) - r(méthode).

Lancer avec : uv run python src/evaluate.py [--tables-seulement] [--processus 5]
Écrit results/eval.json, figures/courbes_entrainement.png et figures/erreur_cout.png.
v2 : NUIT_CONFIG=config/v2.json -> dossiers "dossier_resultats" et "dossier_figures" de la
configuration, récompense de la v2 (lue dans les mêmes tables, sans nouvelle résolution).
"""

import parallel  # noqa: F401  (un seul fil BLAS, avant numpy)

import argparse
import csv
import json
import pickle
from pathlib import Path

import numpy as np

import env
from exhaustive import action_index, all_actions, evaluate_all_task, rewards
from generator import generate_assembly
from graph import build_graph, u_features
from mesh import COARSE, FINE, ONE_NODE

if __name__ != "__mp_main__":   # les processus de calcul (spawn) n'ont pas besoin de torch
    import torch

    from policy import make_policy

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
TABLES = RESULTS / "cache" / "tables_test.pkl"
METHODS = ["gnn", "gnn_stochastique", "tout_F", "tout_G", "tout_U", "aleatoire", "optimum"]


def test_tables(cfg, processes):
    """Tables exhaustives des assemblages de test, calculées une fois puis lues dans le cache."""
    seeds = list(range(*cfg["graines"]["test"]))
    tables = pickle.loads(TABLES.read_bytes()) if TABLES.exists() else {}
    todo = [s for s in seeds if s not in tables]
    if todo:
        TABLES.parent.mkdir(parents=True, exist_ok=True)
        with parallel.make_pool(processes) as pool:
            tasks = [(cfg["n_range"], s) for s in todo]
            for k, t in enumerate(pool.imap_unordered(evaluate_all_task, tasks), 1):
                tables[t["seed"]] = t
                if k % 10 == 0 or k == len(todo):
                    TABLES.write_bytes(pickle.dumps(tables))
                    print(f"tables exhaustives : {len(tables)}/{len(seeds)}", flush=True)
    return [tables[s] for s in seeds]


def set_output(cfg):
    global RESULTS, FIGURES
    RESULTS = ROOT / cfg.get("dossier_resultats", "results")
    FIGURES = ROOT / cfg.get("dossier_figures", "figures")


def load_policy(path=None):
    m = torch.load(path or RESULTS / "model.pt", weights_only=False)
    policy = make_policy(m["in_dim"], m["K"], m["hidden"])
    policy.load_state_dict(m["state_dict"])
    policy.entrees = m.get("entrees", "base")
    return policy.eval()


def gnn_probs(policy, assemblies):
    """Matrices P (3, n) de la politique pour chaque assemblage."""
    out = []
    with torch.no_grad():
        for asm in assemblies:
            A, X = build_graph(asm)
            if getattr(policy, "entrees", "base") == "plus_U":
                X = np.hstack([X, u_features(asm)])
            P = policy(torch.tensor(A, dtype=torch.float32), torch.tensor(X, dtype=torch.float32))
            out.append(P.numpy().astype(float))
    return out


def product_law(P, actions):
    """pi(a | s) = prod_i P[a_i, i] pour chaque ligne de actions (m, n) : loi produit (F4)."""
    return np.prod(P[actions, np.arange(P.shape[1])], axis=1)


def metrics(tables, choice, cfg):
    """choice[k] pour tables[k] : indice de l'action choisie, None pour la loi uniforme, ou un
    vecteur de probabilités sur les 3^n actions (espérance exacte d'une politique stochastique)."""
    r, tps, err, err_rel, seuil, gap, verdict = [], [], [], [], [], [], []
    missed = exceed = false_alarm = safe = 0.0
    for t, c in zip(tables, choice):
        rr = rewards(t, cfg)
        if c is None:
            w = np.full(len(rr), 1 / len(rr))
        elif np.ndim(c) == 0:
            w = np.zeros(len(rr))
            w[c] = 1.0
        else:
            w = np.asarray(c, dtype=float)
        hot_f = t["Mf"] > t["T_crit"]
        hot_g = t["Mg"] > t["T_crit"]                               # (3^n, n)
        missed += w @ (hot_f & ~hot_g).sum(1)
        false_alarm += w @ (~hot_f & hot_g).sum(1)
        exceed += hot_f.sum()
        safe += (~hot_f).sum()
        verdict.append(w @ (hot_g.any(1) == hot_f.any()))
        r.append(w @ rr)
        tps.append(w @ t["tps"])
        err.append(w @ t["err"])
        err_rel.append(w @ (t["err"] / t["dT_f"]))
        seuil.append(w @ t["seuil"])
        gap.append(rr.max() - w @ rr)
    return {"r": float(np.mean(r)), "tps": float(np.mean(tps)), "err": float(np.mean(err)),
            "err_relatif": float(np.mean(err_rel)),
            "seuil": float(np.mean(seuil)),
            "taux_depassements_manques": float(missed / exceed) if exceed else 0.0,
            "taux_fausses_alertes": float(false_alarm / safe) if safe else 0.0,
            "justesse_verdict": float(np.mean(verdict)), "ecart_optimum": float(np.mean(gap)),
            "r_par_assemblage": [float(x) for x in r]}


def pareto_front(tables, n_points=60, relative=False):
    """Front (Tps, Err) moyen : pour chaque poids lam, chaque assemblage prend l'action qui
    minimise Tps + lam Err, puis on moyenne sur les assemblages. relative : Err / Delta T_f."""
    front = []
    for lam in np.logspace(-4, 6, n_points):
        errs = [t["err"] / t["dT_f"] if relative else t["err"] for t in tables]
        picks = [int(np.argmin(t["tps"] + lam * e)) for t, e in zip(tables, errs)]
        front.append((float(np.mean([t["tps"][i] for t, i in zip(tables, picks)])),
                      float(np.mean([e[i] for e, i in zip(errs, picks)]))))
    return sorted(set(front))


def plot_training():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(RESULTS / "train_log.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    last = max(int(r["relance"]) for r in rows)
    rows = [r for r in rows if int(r["relance"]) == last]
    it = np.array([int(r["iter"]) for r in rows])
    col = lambda k: np.array([float(r[k]) for r in rows])  # noqa: E731
    smooth = lambda x, w=25: np.convolve(x, np.ones(w) / w, mode="valid")  # noqa: E731
    its = it[len(it) - len(smooth(col("r_moy"))):]
    with open(RESULTS / "train_eval.csv", newline="", encoding="utf-8") as f:
        ev = [r for r in csv.DictReader(f) if int(r["relance"]) == last]

    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    ax[0, 0].plot(it, col("r_moy"), color="0.8", lw=0.6, label="r moyen du lot (tirages)")
    ax[0, 0].plot(its, smooth(col("r_moy")), color="C0", label="moyenne glissante (25 it.)")
    ax[0, 0].plot([int(r["iter"]) for r in ev], [float(r["r_deterministe"]) for r in ev], "o-", color="C3",
                  ms=3, label="politique déterministe, 50 assemblages d'entraînement")
    ax[0, 0].set_title("Récompense")
    ax[0, 0].legend(fontsize=8)
    for k, c in (("tps", "C0"), ("err", "C1"), ("seuil", "C2")):
        ax[0, 1].plot(its, smooth(col(k)), color=c, label=k)
    ax[0, 1].set_yscale("log")
    ax[0, 1].set_title("Termes de la pénalité (moyenne glissante, tirages)")
    ax[0, 1].legend(fontsize=8)
    ax[1, 0].plot(it, col("entropie"), color="C4")
    ax[1, 0].set_title("Entropie moyenne par plaque (max ln 3 = 1,10)")
    for k, c in (("frac_F", "C3"), ("frac_G", "C0"), ("frac_U", "C2")):
        ax[1, 1].plot(its, smooth(col(k)), color=c, label=k[-1])
    ax[1, 1].set_title("Fraction de chaque niveau dans les tirages")
    ax[1, 1].legend(fontsize=8)
    for a in ax.flat:
        a.set_xlabel("itération")
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "courbes_entrainement.png", dpi=120)
    plt.close(fig)


def plot_error_cost(results, fronts):
    """fronts : {"err": front en K, "err_relatif": front en erreur relative}."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    styles = {"gnn": ("*", "C3", 220), "gnn_stochastique": ("P", "C3", 90), "gnn_nuit1": ("*", "C4", 120), "gnn_v2": ("*", "C5", 120), "gnn_ablation": ("*", "C9", 120),
              "tout_F": ("s", "k", 70), "tout_G": ("D", "C0", 70), "tout_U": ("v", "C2", 80),
              "aleatoire": ("x", "C7", 80), "optimum": ("o", "C1", 80)}
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, key, label, lin in ((axes[0], "err", "Err [K]", 1e-3), (axes[1], "err_relatif", "Err / ΔT_f", 1e-5)):
        ax.plot(*zip(*fronts[key]), "-", color="0.5", lw=1.5, label="front de Pareto exhaustif (moyenne)")
        for name, (m, c, s) in styles.items():
            if name not in results:
                continue
            v = results[name]
            ax.scatter(v["tps"], v[key], marker=m, color=c, s=s, zorder=3, label=f"{name} (r = {v['r']:.3f})")
        ax.set_xscale("log")
        ax.set_yscale("symlog", linthresh=lin)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Tps = (N / N_f)^1.5, moyenne sur le jeu de test")
        ax.set_ylabel(f"{label}, moyenne sur le jeu de test")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
    axes[0].set_title("Courbe erreur–coût, erreur en kelvins (jeu de test)")
    axes[1].set_title("Courbe erreur–coût, erreur relative (jeu de test)")
    fig.tight_layout()
    fig.savefig(FIGURES / "erreur_cout.png", dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables-seulement", action="store_true")
    ap.add_argument("--processus", type=int)
    ap.add_argument("--autre-modele", action="append", default=[], metavar="NOM=CHEMIN",
                    help="politique supplémentaire évaluée en argmax (ex. gnn_nuit1=results/model.pt)")
    args = ap.parse_args()
    cfg = env.load_config()
    set_output(cfg)
    tables = test_tables(cfg, args.processus or cfg["budget"]["processus"])
    if args.tables_seulement:
        return

    n_range = tuple(cfg["n_range"])
    assemblies = [generate_assembly(n_range, t["seed"]) for t in tables]
    policy = load_policy()
    probs = gnn_probs(policy, assemblies)
    gnn = [P.argmax(0).tolist() for P in probs]
    choices = {
        "gnn": [action_index(a) for a in gnn],
        "gnn_stochastique": [product_law(P, t["actions"]) for P, t in zip(probs, tables)],
        "tout_F": [action_index([FINE] * len(t["Mf"])) for t in tables],
        "tout_G": [action_index([COARSE] * len(t["Mf"])) for t in tables],
        "tout_U": [action_index([ONE_NODE] * len(t["Mf"])) for t in tables],
        "aleatoire": [None] * len(tables),
        "optimum": [int(np.argmax(rewards(t, cfg))) for t in tables],
    }
    methods = list(METHODS)
    for spec in args.autre_modele:
        name, path = spec.split("=", 1)
        other = [P.argmax(0).tolist() for P in gnn_probs(load_policy(ROOT / path), assemblies)]
        choices[name] = [action_index(a) for a in other]
        methods.insert(2, name)
    results = {name: metrics(tables, choices[name], cfg) for name in methods}

    levels = np.concatenate(gnn)
    opt_levels = np.concatenate([all_actions(len(t["Mf"]))[i] for t, i in zip(tables, choices["optimum"])])
    sizes = np.array([len(t["Mf"]) for t in tables])
    par_n = {str(n): {name: float(np.mean([r for r, s in zip(results[name]["r_par_assemblage"], sizes) if s == n]))
                      for name in methods} for n in sorted(set(sizes))}
    front = pareto_front(tables)
    fronts = {"err": front, "err_relatif": pareto_front(tables, relative=True)}
    out = {
        "graines_test": cfg["graines"]["test"],
        "n_range": list(n_range),
        "n_assemblages": len(tables),
        "n_max_exhaustif": cfg["n_max_exhaustif"],
        "n_exhaustif": len(tables),
        "methodes": {k: {m: v for m, v in d.items() if m != "r_par_assemblage"} for k, d in results.items()},
        "ecart_optimum": {k: d["ecart_optimum"] for k, d in results.items()},
        "r_par_n": par_n,
        "repartition_niveaux": {
            "gnn": {name: float(np.mean(levels == lv)) for name, lv in (("F", FINE), ("G", COARSE), ("U", ONE_NODE))},
            "optimum": {name: float(np.mean(opt_levels == lv)) for name, lv in (("F", FINE), ("G", COARSE), ("U", ONE_NODE))},
        },
        "gnn_egal_optimum": float(np.mean([g == o for g, o in zip(choices["gnn"], choices["optimum"])])),
        "gnn_egal_tout_G": float(np.mean([g == o for g, o in zip(choices["gnn"], choices["tout_G"])])),
        "front_pareto": front,
        "actions_gnn": {str(t["seed"]): a for t, a in zip(tables, gnn)},
    }
    (RESULTS / "eval.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    FIGURES.mkdir(parents=True, exist_ok=True)
    plot_training()
    plot_error_cost(results, fronts)
    print(json.dumps({k: v for k, v in out.items() if k not in ("actions_gnn", "front_pareto")}, indent=2))


if __name__ == "__main__":
    main()
