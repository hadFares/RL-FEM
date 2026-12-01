"""Analyse de la récompense sur des tables exhaustives (v2) : ce qu'il y a à apprendre, et à quel point
le signal de PPO est bruité, pour plusieurs variantes de la récompense.

Variantes : beta, et la forme de Err (« K » : Err en kelvins comme la nuit 1 ; « relatif » : Err
divisé par l'échauffement Delta T_f de l'assemblage, sans unité).

Pour chaque variante, sur les tables données :
- r de l'optimum, de chaque action uniforme et de la meilleure action uniforme (une seule pour tout
  le jeu, comme une base fixe) ; marge à gagner = r(optimum) - r(meilleure uniforme) ;
- répartition des niveaux dans les actions optimales ; part des assemblages où tout G est optimal ;
- concentration : part de la marge portée par les 10 % d'assemblages où elle est la plus grande ;
- signal par plaque pour une politique non informée pi_0 (F, G, U) = (0,05 ; 0,65 ; 0,30) :
  s_i = écart-type, sous pi_0, de E[r | a_i] (ce que la plaque i explique), sigma = écart-type de r sous
  pi_0 (le bruit) ; on rapporte la médiane de s_i / sigma, et la part de sum(sigma) portée par les
  10 % d'assemblages les plus bruités (poids effectif d'un assemblage quand les avantages sont
  normalisés sur le lot entier).

Lancer avec : uv run python scripts/analyse_v2.py results/cache/tables_train.pkl
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import json  # noqa: E402
import pickle  # noqa: E402

import numpy as np  # noqa: E402

import env  # noqa: E402
from exhaustive import action_index  # noqa: E402

PI0 = np.array([0.05, 0.65, 0.30])


def reward(t, alpha, beta, gamma, err_mode="K"):
    err = t["err"] / t["dT_f"] if err_mode == "relatif" else t["err"]
    return -(alpha * t["tps"] + beta * err + gamma * t["seuil"])


def plate_signal(t, r):
    """s_i / sigma sous pi_0, pour chaque plaque, et sigma."""
    acts = t["actions"]
    prob = np.prod(PI0[acts], axis=1)
    mean = prob @ r
    sigma = np.sqrt(prob @ (r - mean) ** 2)
    ratios = []
    for i in range(acts.shape[1]):
        cond = np.array([prob[acts[:, i] == c] @ r[acts[:, i] == c] / PI0[c] for c in range(3)])
        ratios.append(np.sqrt(PI0 @ (cond - mean) ** 2) / sigma if sigma > 0 else 0.0)
    return ratios, sigma


def analyse(tables, alpha, beta, gamma, err_mode="K"):
    R = [reward(t, alpha, beta, gamma, err_mode) for t in tables]
    best = np.array([r.max() for r in R])
    unif = {name: np.array([r[action_index([lv] * len(t["Mf"]))] for t, r in zip(tables, R)])
            for name, lv in (("tout_F", 0), ("tout_G", 1), ("tout_U", 2))}
    best_unif = max(unif, key=lambda k: unif[k].mean())
    marge = best - unif[best_unif]
    opt_levels = np.concatenate([t["actions"][int(np.argmax(r))] for t, r in zip(tables, R)])
    ratios, sigmas = [], []
    for t, r in zip(tables, R):
        rat, s = plate_signal(t, r)
        ratios += rat
        sigmas.append(s)
    sigmas = np.sort(sigmas)
    top = max(1, len(tables) // 10)
    return {
        "beta": beta, "err": err_mode,
        "r_optimum": float(best.mean()),
        **{f"r_{k}": float(v.mean()) for k, v in unif.items()},
        "meilleure_uniforme": best_unif,
        "marge": float(marge.mean()),
        "marge_relative": float(marge.mean() / abs(unif[best_unif].mean())),
        "part_tout_G_optimal": float(np.mean(np.isclose(best, unif["tout_G"]))),
        "niveaux_optimaux": {c: float(np.mean(opt_levels == lv)) for c, lv in (("F", 0), ("G", 1), ("U", 2))},
        "concentration_marge_top10": float(np.sort(marge)[-top:].sum() / marge.sum()) if marge.sum() > 0 else 0.0,
        "signal_par_plaque_median": float(np.median(ratios)),
        "poids_bruit_top10": float(sigmas[-top:].sum() / sigmas.sum()),
    }


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "results/cache/tables_train.pkl"
    tables = list(pickle.loads(Path(path).read_bytes()).values())
    w = env.load_config()["recompense"]
    out = []
    for err_mode, betas in (("K", (0.1, 0.3, 1.0, 3.0)), ("relatif", (1.0, 3.0, 10.0, 30.0, 100.0))):
        for beta in betas:
            out.append(analyse(tables, w["alpha"], beta, w["gamma"], err_mode))
    print(f"{len(tables)} tables ({path})")
    print(f"{'Err':8s} {'beta':>6s} {'r_opt':>8s} {'r_G':>8s} {'r_U':>8s} {'unif*':>7s} {'marge':>7s} {'m_rel':>6s} "
          f"{'G_opt':>6s} {'F%':>5s} {'G%':>5s} {'U%':>5s} {'conc':>5s} {'s/sig':>6s} {'bruit10':>7s}")
    for a in out:
        lv = a["niveaux_optimaux"]
        print(f"{a['err']:8s} {a['beta']:6.1f} {a['r_optimum']:8.4f} {a['r_tout_G']:8.4f} {a['r_tout_U']:8.4f} "
              f"{a['meilleure_uniforme'][5:]:>7s} {a['marge']:7.4f} {a['marge_relative']:6.2f} {a['part_tout_G_optimal']:6.2f} "
              f"{100 * lv['F']:5.1f} {100 * lv['G']:5.1f} {100 * lv['U']:5.1f} {a['concentration_marge_top10']:5.2f} "
              f"{a['signal_par_plaque_median']:6.3f} {a['poids_bruit_top10']:7.2f}")
    out_path = Path(path).with_name(Path(path).stem + "_analyse.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
