"""Figure de synthèse du test (T9) : part de la marge par méthode, lue dans results/v3/eval_reparation.json.

Part de la marge = (r - r(meilleur uniforme)) / (r(oracle) - r(meilleur uniforme)) : 0 % pour « tout à
2 mm », 100 % pour l'oracle (qui a besoin de la solution fine).

Lancer avec : uv run python scripts/figure_marge.py [--eval results/v3/eval_reparation.json]
Écrit figures/v3/reparation/part_de_la_marge.png.
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODES = [("oracle", "oracle (solution fine, ~1 750 résolutions)"),
            ("gnn_ppo_ft", "GNN professeur + PPO"),
            ("gnn_ppo_residuelle", "GNN réparée, PPO de zéro"),
            ("gnn_professeur", "GNN professeur"),
            ("gnn_professeur_sans_graphe", "GNN professeur, sans graphe"),
            ("H1", "H1 (règle sur les composants)"),
            ("H2", "H2 (une résolution grossière)"),
            ("meilleur_uniforme", "meilleur uniforme (tout à 2 mm)"),
            ("gnn_ppo", "GNN v3 (PPO, réseau mort)")]
NOUVELLES = {"gnn_ppo_ft", "gnn_ppo_residuelle", "gnn_professeur", "gnn_professeur_sans_graphe"}
ACCENT, NEUTRE, TEXT, TEXT_2, GRID = "#257de0", "#9c9c9c", "#191919", "#666666", "#e6e6e6"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="results/v3/eval_reparation.json")
    e = json.loads((ROOT / ap.parse_args().eval).read_text(encoding="utf-8"))
    rows = [(k, label, e["methodes"][k]["part_de_la_marge"]) for k, label in METHODES if k in e["methodes"]]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT, "axes.edgecolor": TEXT_2,
                         "xtick.color": TEXT_2, "ytick.color": TEXT})
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(rows) + 1.4))
    y = list(range(len(rows)))[::-1]
    for yi, (k, label, v) in zip(y, rows):
        ax.barh(yi, 100 * v, height=0.62, color=ACCENT if k in NOUVELLES else NEUTRE, zorder=2)
        ax.annotate(f"{100 * v:.0f} %", xy=(100 * v, yi), xytext=(4 if v >= 0 else -4, 0), textcoords="offset points",
                    ha="left" if v >= 0 else "right", va="center", color=TEXT, fontsize=10,
                    fontweight="bold" if k in NOUVELLES else "normal")
    ax.set_yticks(y, [label for _, label, _ in rows])
    ax.axvline(0, color=TEXT_2, lw=0.8, zorder=3)
    lo = min(-10, 100 * min(v for *_, v in rows) - 25)
    ax.set_xlim(lo, 118)
    ax.set_xlabel("part de la marge sur le test (0 % : tout à 2 mm ; 100 % : oracle)")
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.suptitle(f"Part de la marge sur le test ({e['n_assemblages']} assemblages de 10 à 12 plaques)\n"
                 "en bleu : les GNN de ce travail, qui décident sans aucune résolution", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = ROOT / "figures/v3/reparation/part_de_la_marge.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white")
    print(f"écrit {out}")


if __name__ == "__main__":
    main()
