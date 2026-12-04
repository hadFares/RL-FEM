"""Comparaison finale sur le jeu de test : maillage fin, meilleur planificateur, meilleur uniforme,
politique RL.

Le meilleur planificateur et le meilleur uniforme sont ceux de results/v3/choix_planificateur.json
(choisis sur les graines de calibration, scripts/choisir_planificateur.py). Les mesures viennent
de results/v3/planificateur.json (jeu de test, scripts/comparer_planificateur.py). La politique RL
apparaît quand ce fichier en contient (comparer_planificateur.py lancé avec --actions-rl).

Le MLP par plaque apparaît quand chaque assemblage a une ligne « mlp » (scripts/ajouter_politique.py).

Écrit figures/v3/comparaison_finale.png et results/v3/comparaison_finale.json.
Lancer avec : uv run python scripts/figure_comparaison.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import json  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from comparer_planificateur import AQUA, GRID, INK, INK2, NEUTRAL, ORANGE, _style  # noqa: E402
from config import figures_dir, load_config, results_dir  # noqa: E402

DARK = "#4d4d4d"   # maillage fin : gris foncé (référence, pas une série de couleur)
VIOLET = "#8e5bd6"  # MLP par plaque (scripts/ajouter_politique.py --nom mlp)


def collect(rows, choice, rc) -> list[dict]:
    """Une entrée par méthode : listes des mesures par assemblage."""
    start, budget = choice["meilleur_planificateur"]["depart"], str(choice["meilleur_planificateur"]["budget"])
    uni_name = choice["meilleur_uniforme"]
    uni_key = next(k for k, v in rows[0]["uniformes"].items() if _level_name(k) == uni_name)

    def entries(get):
        return [get(r) for r in rows]

    methods = [
        ("maillage fin (1 mm partout)", DARK, entries(lambda r: {**r["reference"], "err_K": 0.0, "err": 0.0,
                                                                "seuil": 0.0, "manques": 0, "verdict_juste": True})),
        (f"meilleur planificateur\n(départ {start}, budget {budget})", AQUA,
         entries(lambda r: r["planificateur"][start][budget])),
        (f"meilleur uniforme ({uni_name} partout)", NEUTRAL, entries(lambda r: r["uniformes"][uni_key])),
    ]
    if all("rl" in r for r in rows):
        methods.append(("politique RL (GNN)", ORANGE, entries(lambda r: r["rl"])))
    if all("mlp" in r for r in rows):
        methods.append(("politique RL (MLP par plaque)", VIOLET, entries(lambda r: r["mlp"])))
    out = []
    for name, color, es in methods:
        pen = [rc["alpha"] * e["tps_cumule"] + rc["beta"] * e["err"] + rc["gamma"] * e["seuil"] for e in es]
        out.append({"methode": name, "couleur": color,
                    "resolutions": float(np.median([e["resolutions"] for e in es])),
                    "tps_cumule_q": np.percentile([e["tps_cumule"] for e in es], [25, 50, 75]).tolist(),
                    "secondes_q": np.percentile([e["secondes"] for e in es], [25, 50, 75]).tolist(),
                    "err_K": float(np.mean([e["err_K"] for e in es])),
                    "manques": int(sum(e["manques"] for e in es)),
                    "verdict_juste": float(np.mean([e["verdict_juste"] for e in es])),
                    "penalite_effective": float(np.mean(pen))})
    return out


def _level_name(key: str) -> str:
    from problem.mesh import level_names, level_sizes
    return level_names(level_sizes(load_config()))[int(key)]


def plot(methods, n_assemblies, n_above, has_rl, path: Path):
    labels = [m["methode"] for m in methods] + ([] if has_rl else ["politique RL (GNN)"])
    y = np.arange(len(labels))[::-1]
    fig, axes = plt.subplots(1, 5, figsize=(19, 4.6), sharey=True)
    panels = [
        ("tps_cumule_q", "Coût Tps cumulé\n(médiane, quartiles ; 1 = maillage fin)", True, "{:.3g}"),
        ("secondes_q", "Temps réel cumulé [s]\n(médiane, quartiles ; Gmsh compris)", True, "{:.2f} s"),
        ("err_K", "Erreur moyenne |T_f − T_g| [K]\n(moyenne)", False, "{:.2f} K"),
        ("manques", f"Dépassements de T_crit manqués\n(sur {n_above} réels)", False, "{:d}"),
        ("penalite_effective", "Pénalité effective −r (plus bas = mieux)\n(coût de toute la recherche)", False, "{:.3f}"),
    ]
    for ax, (key, title, log, fmt) in zip(axes, panels):
        _style(ax)
        ax.grid(True, axis="x", color=GRID)
        ax.grid(False, axis="y")
        for yi, m in zip(y, methods):
            v = m[key]
            if isinstance(v, list):
                lo, med, hi = v
                ax.barh(yi, med, height=0.55, color=m["couleur"], edgecolor="white", linewidth=2)
                ax.errorbar(med, yi, xerr=[[med - lo], [hi - med]], color=INK, lw=1.2, capsize=3)
                text = fmt.format(med)
            else:
                med = v
                ax.barh(yi, med, height=0.55, color=m["couleur"], edgecolor="white", linewidth=2)
                text = fmt.format(v)
            ax.annotate(text, (med, yi), xytext=(4, 9), textcoords="offset points", fontsize=8.5, color=INK)
        if not has_rl:
            ax.text(0.02, y[-1], "pas encore disponible", transform=ax.get_yaxis_transform(), va="center",
                    fontsize=8.5, color=ORANGE, style="italic")
        if log:
            ax.set_xscale("log")
        else:
            ax.set_xlim(left=0)
        ax.margins(x=0.25)
        ax.set_ylim(-0.7, len(labels) - 0.3)
        ax.set_title(title, color=INK, fontsize=10, loc="left")
    axes[0].set_yticks(y, labels, fontsize=9.5, color=INK)
    note = "" if has_rl else " — politique RL v3 pas encore entraînée"
    fig.suptitle(f"Comparaison sur {n_assemblies} assemblages de test (meilleurs réglages choisis sur la calibration){note}",
                 color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    cfg = load_config()
    rdir = results_dir(cfg)
    data = json.loads((rdir / "planificateur.json").read_text(encoding="utf-8"))
    choice = json.loads((rdir / "choix_planificateur.json").read_text(encoding="utf-8"))
    rows = data["assemblages"]
    methods = collect(rows, choice, cfg["recompense"])
    has_rl = any(m["couleur"] == ORANGE for m in methods)
    n_above = data["resume"]["composants_au_dessus_de_T_crit"]
    plot(methods, len(rows), n_above, has_rl, figures_dir(cfg) / "comparaison_finale.png")
    out = {"choix (calibration)": choice["meilleur_planificateur"] | {"uniforme": choice["meilleur_uniforme"]},
           "assemblages_test": len(rows), "depassements_reels": n_above,
           "methodes": [{k: v for k, v in m.items() if k != "couleur"} for m in methods]}
    (rdir / "comparaison_finale.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    for m in methods:
        print(f"{m['methode'].replace(chr(10), ' '):45s} rés. {m['resolutions']:4.0f}  Tps {m['tps_cumule_q'][1]:.4f}  "
              f"{m['secondes_q'][1]:.3f} s  err {m['err_K']:.3f} K  manqués {m['manques']:3d}  "
              f"verdicts {m['verdict_juste']:.0%}  −r eff {m['penalite_effective']:.3f}")


if __name__ == "__main__":
    main()
