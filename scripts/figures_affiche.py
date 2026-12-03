"""Figures de comparaison pour l'affiche et la présentation (jeu de test v3, 100 assemblages).

Méthodes retenues : maillage fin (référence), tout à 2 mm (meilleur uniforme, choisi en
calibration), H1 (règle sur les composants, réglage de la calibration), planificateur (meilleur
réglage de la calibration), MLP par plaque (graine 1), GNN réparée par PPO de zéro, GNN
professeur + PPO, oracle (estimation de la borne supérieure).

Toutes les mesures viennent de results/v3/planificateur.json : chaque action est résolue sur cette
machine avec le même code (scripts/comparer_planificateur.py, scripts/ajouter_politique.py).
Pour les méthodes à une résolution, la pénalité vaut −r ; pour le planificateur, elle compte le Tps
de toutes ses résolutions (pénalité effective).

Figures (PNG et PDF, dans figures/v3/affiche/) :
  1. part_de_la_marge : part du gain possible entre « tout à 2 mm » (0 %) et l'oracle (100 %) ;
  2. cout_erreur_securite : coût de calcul, erreur moyenne, surchauffes ratées ;
  3. exemple_maillages : niveaux choisis par H1, la GNN et l'oracle sur un assemblage de test.
Écrit aussi results/v3/affiche/tableau.csv (une ligne par méthode).

Lancer avec : uv run python scripts/figures_affiche.py [--graine 6000xx]
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from config import figures_dir, load_config, results_dir  # noqa: E402
from generator import generate_assembly  # noqa: E402

# Palette de référence (skill dataviz) : une couleur par famille de méthodes, pas par méthode ;
# chaque méthode est nommée directement sur l'axe, la couleur n'est jamais seule à l'identifier.
RL, SANS_APPR, REF, REF_FONCE = "#257de0", "#00b894", "#9c9c9c", "#4d4d4d"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COMPOSANT = "#f47230"
# Niveaux de maillage : rampe bleue ordinale, du plus fin (foncé) au plus grossier (clair) ;
# « 1 nœud » (pas de maillage) en blanc hachuré. Chaque plaque porte aussi son niveau en texte.
NIVEAUX = ["#0e3d7e", "#1b64be", "#338ced", "#84b9f3", "#ffffff"]
NOMS_NIVEAUX = ["1 mm", "2 mm", "4 mm", "8 mm", "1 nœud"]

FAMILLES = [(RL, "apprise par RL"), (SANS_APPR, "sans apprentissage"), (REF, "référence")]

# (clé, libellé, couleur, accès à la mesure d'un assemblage)
METHODES = [
    ("oracle", "Oracle\n(borne sup. estimée)", REF_FONCE, lambda r: r["oracle"]),
    ("gnn_ppo_ft", "GNN : professeur + PPO", RL, lambda r: r["gnn_ppo_ft"]),
    ("gnn_ppo_residuelle", "GNN : PPO seul", RL, lambda r: r["gnn_ppo_residuelle"]),
    ("mlp", "MLP par plaque : PPO", RL, lambda r: r["mlp"]),
    ("H1", "Heuristique H1", SANS_APPR, lambda r: r["H1"]),
    ("uniforme_2mm", "Tout à 2 mm\n(meilleur uniforme)", REF, lambda r: r["uniformes"]["1"]),
    ("planificateur", "Planificateur\n(20 résolutions)", SANS_APPR, lambda r: r["planificateur"]["8 mm"]["20"]),
    ("fin", "Maillage fin\n(1 mm partout)", REF_FONCE, lambda r: r["reference"]),
]


def style(ax):
    ax.set_facecolor("white")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(REF)
    ax.tick_params(colors=INK2, labelsize=12, length=0)
    ax.grid(True, axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def mesures(rows, rc) -> list[dict]:
    """Une entrée par méthode : moyennes sur les assemblages (pénalité effective = −r à une résolution)."""
    out = []
    for key, label, color, get in METHODES:
        es = [get(r) for r in rows]
        if key == "fin":
            es = [{**e, "err": 0.0, "err_K": 0.0, "seuil": 0.0, "manques": 0, "fausses_alertes": 0,
                   "verdict_juste": True} for e in es]
        pen = [rc["alpha"] * e["tps_cumule"] + rc["beta"] * e["err"] + rc["gamma"] * e["seuil"] for e in es]
        out.append({"cle": key, "methode": label, "couleur": color, "par_assemblage": pen,
                    "penalite": float(np.mean(pen)), "tps": float(np.mean([e["tps_cumule"] for e in es])),
                    "resolutions": float(np.mean([e["resolutions"] for e in es])),
                    "err_K": float(np.mean([e["err_K"] for e in es])),
                    "manques": int(sum(e["manques"] for e in es)),
                    "fausses_alertes": int(sum(e["fausses_alertes"] for e in es)),
                    "verdict_juste": float(np.mean([e["verdict_juste"] for e in es])),
                    "secondes_mediane": float(np.median([e["secondes"] for e in es]))})
    m = {e["cle"]: e for e in out}
    lo, hi = m["uniforme_2mm"]["penalite"], m["oracle"]["penalite"]
    for e in out:
        e["part_marge"] = (lo - e["penalite"]) / (lo - hi)
        e["mieux_que_H1"] = int(sum(a < b for a, b in zip(e["par_assemblage"], m["H1"]["par_assemblage"])))
        e["mieux_que_2mm"] = int(sum(a < b for a, b in zip(e["par_assemblage"], m["uniforme_2mm"]["par_assemblage"])))
    return out


def legende_familles(fig, y=0.005):
    handles = [Patch(facecolor=c, label=lab) for c, lab in FAMILLES]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.01, y), ncol=3, frameon=False,
               fontsize=12, labelcolor=INK, handlelength=1.2)


def save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=200, facecolor="white")
    fig.savefig(path.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


def figure_marge(ms, n, path):
    """Barres horizontales : part de la marge. Le maillage fin, hors échelle, est cité en note."""
    rows = [m for m in ms if m["cle"] != "fin"]
    fin = next(m for m in ms if m["cle"] == "fin")
    y = np.arange(len(rows))[::-1]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    style(ax)
    for yi, m in zip(y, rows):
        v = 100 * m["part_marge"]
        ax.barh(yi, v, height=0.62, color=m["couleur"], edgecolor="white", linewidth=2)
        if v >= 0:
            ax.text(v + 2.5, yi, f"{v:.0f} %", va="center", ha="left", fontsize=13, color=INK,
                    fontweight="bold" if m["couleur"] == RL else "normal")
        else:  # barre négative : valeur dans la barre, pour ne pas toucher le nom de la méthode
            ax.text(v + 4, yi, f"{v:.0f} %", va="center", ha="left", fontsize=13, color="white")
    ax.axvline(0, color=INK2, lw=1)
    ax.axvline(100, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.set_yticks(y, [m["methode"] for m in rows], fontsize=12.5, color=INK)
    ax.set_xlim(-175, 125)
    ax.set_xticks([-150, -100, -50, 0, 50, 100])
    ax.set_xticklabels([f"{t} %" for t in (-150, -100, -50, 0, 50, 100)])
    ax.set_title("Quelle part du gain possible chaque méthode récupère-t-elle ?", loc="left",
                 fontsize=16, color=INK, pad=44)
    ax.text(0, 1.02, f"0 % = tout à 2 mm, 100 % = oracle ; moyenne sur {n} assemblages de test.\n"
            f"Maillage fin : {100 * fin['part_marge']:.0f} % (hors échelle). Planificateur : coût de ses 20 "
            "résolutions compté.", transform=ax.transAxes, fontsize=11, color=INK2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    legende_familles(fig)
    save(fig, path)


def figure_cout_erreur_securite(ms, n_above, path):
    """Trois panneaux côte à côte, mêmes lignes : coût, erreur, surchauffes ratées."""
    y = np.arange(len(ms))[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.8), sharey=True)
    panels = [
        ("tps", "Coût de calcul\n(% du maillage fin, échelle log)", lambda v: f"{100 * v:.1f} %" if v < 1 else "100 %"),
        ("err_K", "Erreur moyenne de température\n(K)", lambda v: f"{v:.2f} K"),
        ("manques", f"Surchauffes ratées\n(composants au-dessus de T_crit : {n_above})", lambda v: f"{v:d}"),
    ]
    for ax, (key, title, fmt) in zip(axes, panels):
        style(ax)
        for yi, m in zip(y, ms):
            v = m[key]
            ax.barh(yi, v, height=0.62, color=m["couleur"], edgecolor="white", linewidth=2)
            ax.annotate(fmt(v), (v, yi), xytext=(5, 0), textcoords="offset points", va="center",
                        fontsize=12, color=INK)
        if key == "tps":
            ax.set_xscale("log")
            ax.set_xlim(0.02, 4)
            ax.set_xticks([0.03, 0.1, 0.3, 1], ["3 %", "10 %", "30 %", "100 %"])
        else:
            ax.set_xlim(0, max(m[key] for m in ms) * 1.35 or 1)
        if key == "manques":
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.set_title(title, loc="left", fontsize=13, color=INK)
    axes[0].set_yticks(y, [m["methode"] for m in ms], fontsize=12.5, color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    legende_familles(fig)
    save(fig, path)


def choisir_graine(rows) -> int:
    """Assemblage d'exemple lisible : 10 plaques, oracle >= GNN > H1, GNN différente de H1 sur au
    moins 3 plaques ; parmi ceux-là, gain de la GNN sur H1 médian (ni le meilleur ni le pire cas)."""
    cands = [r for r in rows if r["n"] == 10
             and r["oracle"]["r"] >= r["gnn_ppo_ft"]["r"] > r["H1"]["r"]
             and sum(a != b for a, b in zip(r["gnn_ppo_ft"]["action"], r["H1"]["action"])) >= 3]
    gains = sorted(cands, key=lambda r: r["gnn_ppo_ft"]["r"] - r["H1"]["r"])
    return gains[len(gains) // 2]["graine"]


def _position_etiquette(p, comps):
    """Point de la plaque où écrire son niveau sans recouvrir un composant (centre si possible)."""
    m = 1.5
    cands = [(p.x + p.width / 2, p.y + p.height / 2, "center", "center"),
             (p.x + m, p.y + p.height - m, "left", "top"), (p.x + p.width - m, p.y + m, "right", "bottom"),
             (p.x + p.width - m, p.y + p.height - m, "right", "top"), (p.x + m, p.y + m, "left", "bottom")]
    def libre(x, y, ha, va):
        w, h = 12.0, 5.0  # boîte approximative du texte [mm]
        x0 = x - w / 2 if ha == "center" else (x if ha == "left" else x - w)
        y0 = y - h / 2 if va == "center" else (y - h if va == "top" else y)
        return all(x0 + w < c.x or c.x + c.width < x0 or y0 + h < c.y or c.y + c.height < y0 for c in comps)
    return next((c for c in cands if libre(*c)), cands[0])


def figure_exemple(rows, cfg, seed, path):
    row = next(r for r in rows if r["graine"] == seed)
    asm = generate_assembly(seed, cfg["generateur"])
    panels = [("Heuristique H1", row["H1"]), ("GNN : professeur + PPO", row["gnn_ppo_ft"]),
              ("Oracle (≈ 1 900 essais, solution fine)", row["oracle"])]
    xs = [p.x for p in asm.plates] + [p.x + p.width for p in asm.plates]
    ys = [p.y for p in asm.plates] + [p.y + p.height for p in asm.plates]
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.2))
    for ax, (title, e) in zip(axes, panels):
        for i, p in enumerate(asm.plates):
            lv = e["action"][i]
            ax.add_patch(Rectangle((p.x, p.y), p.width, p.height, facecolor=NIVEAUX[lv], lw=1.2,
                                   edgecolor=REF if lv == 4 else "white", hatch="//" if lv == 4 else None))
            comps = [c for c in asm.components if c.plate == i]
            x, y, ha, va = _position_etiquette(p, comps)
            ax.text(x, y, NOMS_NIVEAUX[lv], ha=ha, va=va, fontsize=10.5, color="white" if lv <= 2 else INK,
                    fontweight="bold", zorder=4,  # pastille de la couleur du niveau : lisible sur un composant
                    bbox=dict(boxstyle="round,pad=0.2", facecolor=NIVEAUX[lv], edgecolor="none", alpha=0.9))
        for c in asm.components:
            ax.add_patch(Rectangle((c.x, c.y), c.width, c.height, facecolor=COMPOSANT, edgecolor=INK, lw=1, zorder=3))
        ax.set_xlim(min(xs) - 2, max(xs) + 2)
        ax.set_ylim(min(ys) - 2, max(ys) + 2)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{title}\nr = {e['r']:.3f}", fontsize=13.5, color=INK, loc="left")
    handles = [Patch(facecolor=c, edgecolor=REF if k == 4 else c, hatch="//" if k == 4 else None, label=nm)
               for k, (c, nm) in enumerate(zip(NIVEAUX, NOMS_NIVEAUX))]
    handles.append(Patch(facecolor=COMPOSANT, edgecolor=INK, label="composant chauffant"))
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=12, labelcolor=INK)
    fig.suptitle(f"Où chaque méthode raffine-t-elle le maillage ? (assemblage de test {seed} ; "
                 "r : récompense, plus proche de 0 = mieux)", x=0.01, ha="left", fontsize=15, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 0.93))
    save(fig, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graine", type=int, default=None, help="assemblage de la figure d'exemple")
    args = ap.parse_args()
    cfg = load_config()
    data = json.loads((results_dir(cfg) / "planificateur.json").read_text(encoding="utf-8"))
    rows = data["assemblages"]
    ms = mesures(rows, cfg["recompense"])
    out = figures_dir(cfg) / "affiche"
    figure_marge(ms, len(rows), out / "part_de_la_marge")
    figure_cout_erreur_securite(ms, data["resume"]["composants_au_dessus_de_T_crit"], out / "cout_erreur_securite")
    seed = args.graine or choisir_graine(rows)
    figure_exemple(rows, cfg, seed, out / "exemple_maillages")

    cols = ["methode", "penalite", "part_marge", "tps", "resolutions", "err_K", "manques", "fausses_alertes",
            "verdict_juste", "secondes_mediane", "mieux_que_H1", "mieux_que_2mm"]
    tdir = results_dir(cfg) / "affiche"
    tdir.mkdir(parents=True, exist_ok=True)
    with open(tdir / "tableau.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for m in ms:
            w.writerow([m["methode"].replace("\n", " ")] + [m[c] for c in cols[1:]])
    for m in ms:
        print(f"{m['methode'].replace(chr(10), ' '):40s} −r {m['penalite']:.4f}  marge {100 * m['part_marge']:6.0f} %  "
              f"Tps {m['tps']:.4f}  err {m['err_K']:.3f} K  manqués {m['manques']}  FA {m['fausses_alertes']}  "
              f"> H1 {m['mieux_que_H1']}  > 2 mm {m['mieux_que_2mm']}")
    print("exemple :", seed, "->", out)


if __name__ == "__main__":
    main()
