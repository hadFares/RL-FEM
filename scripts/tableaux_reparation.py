"""Tableaux Markdown du test pour docs/rapport_reparation.md (T9), lus dans results/v3/eval_reparation.json.

Lancer avec : uv run python scripts/tableaux_reparation.py [--eval results/v3/eval_reparation.json]
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORDRE = ["oracle", "gnn_ppo_ft", "gnn_professeur", "gnn_ppo_residuelle", "gnn_professeur_sans_graphe", "H1", "H2",
         "gnn_imitation_h1", "meilleur_uniforme", "gnn_ppo", "aleatoire"]
NOMS = {"oracle": "oracle", "gnn_ppo_ft": "**GNN professeur + PPO (réglage fin)**", "gnn_professeur": "**GNN professeur**",
        "gnn_ppo_residuelle": "GNN résiduelle, PPO de zéro", "gnn_professeur_sans_graphe": "GNN professeur, sans graphe",
        "H1": "H1", "H2": "H2", "gnn_imitation_h1": "GNN imitation de H1", "meilleur_uniforme": "meilleur uniforme (2 mm)",
        "gnn_ppo": "ancienne GNN PPO (v3)", "aleatoire": "aléatoire"}


def pct(x):
    return f"{100 * x:.0f} %".replace("-", "−")


def num(x, d=3):
    return f"{x:.{d}f}".replace("-", "−").replace(".", ",")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="results/v3/eval_reparation.json")
    e = json.loads((ROOT / ap.parse_args().eval).read_text(encoding="utf-8"))
    m = e["methodes"]
    rows = [k for k in ORDRE if k in m]
    print(f"Test : {e['n_assemblages']} assemblages ; oracle (départs uniformes {e['departs_uniformes_oracle']} + actions "
          f"des GNN) ; marge relative {num(e['marge_relative'], 2)}\n")
    print("| méthode | r | part de la marge | Tps | Err [K] | Seuil | dépassements manqués | verdict juste | niveaux 0/1/2/3/4 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for k in rows:
        v = m[k]
        print(f"| {NOMS[k]} | {num(v['r'])} | {pct(v['part_de_la_marge'])} | {num(v['tps'])} | {num(v['err_K'])} | "
              f"{num(v['seuil'])} | {pct(v['taux_depassements_manques'])} | {pct(v['justesse_verdict'])} | "
              + " / ".join(f"{100 * x:.0f}" for x in v["niveaux"]) + " % |")
    print("\n| écart apparié | écart de r | z | mieux / moins bien |")
    print("|---|---|---|---|")
    for key, p in e["ecarts_apparies"].items():
        if key.startswith("gnn_ppo -") or key.startswith("gnn_imitation -"):
            continue
        print(f"| {key} | {num(p['ecart'])} ± {num(p['erreur_type'])} | {num(p['z'], 1)} | {p['meilleur']} / {p['moins_bon']} |")
    print("\n| n | assemblages | " + " | ".join(NOMS[k] for k in rows if k not in ("oracle", "aleatoire")) + " |")
    print("|---|---|" + "---|" * len([k for k in rows if k not in ("oracle", "aleatoire")]))
    for n, v in e["par_n"].items():
        print(f"| {n} | {v['n_assemblages']} | " + " | ".join(pct(v[k]["part_de_la_marge"]) for k in rows
                                                         if k not in ("oracle", "aleatoire")) + " |")


if __name__ == "__main__":
    main()
