"""Figures de l'affiche A3 (jeu de test v3, 100 assemblages), à leur taille réelle sur l'affiche.

Méthodes retenues : maillage fin (référence), tout à 2 mm (meilleur uniforme, choisi en
calibration), H1 (règle sur les composants, réglage de la calibration), planificateur (meilleur
réglage de la calibration), MLP par plaque (graine 1), GNN 1 (GNN résiduelle, PPO seul), GNN 2
(même GNN, pré-entraînée par imitation puis PPO), oracle (estimation de la borne supérieure).

Toutes les mesures viennent de results/v3/planificateur.json : chaque action est résolue sur cette
machine avec le même code (scripts/comparer_planificateur.py, scripts/ajouter_politique.py).
Pour les méthodes à une résolution, la pénalité vaut −r ; pour le planificateur, elle compte le Tps
de toutes ses résolutions (pénalité effective).

Figures (PDF vectoriel et PNG 300 dpi, dans figures/v3/affiche/), sans titre : le titre et la
légende sont dans l'affiche (affiche/affiche.tex) :
  - probleme           : champ de température, maillage fin contre un nœud par plaque ;
  - apprentissage      : r de la politique au fil de PPO, GNN initiale contre GNN 1 ;
  - part_de_la_marge   : part du gain possible entre « tout à 2 mm » (0 %) et l'oracle (100 %) ;
  - cout_securite      : combien de fois moins cher que le maillage fin, surchauffes ratées ;
  - exemple_maillages  : niveaux choisis par H1, GNN 2 et l'oracle sur un assemblage de test.
Écrit aussi results/v3/affiche/tableau.csv (une ligne par méthode).

Lancer avec : uv run python scripts/figures_affiche.py [--graine 6000xx] [--langue en] [--meilleur-gnn]
(affiche anglaise : --langue en --meilleur-gnn, figures dans figures/v3/affiche/en/, pour affiche/poster_en.tex)
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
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
# Échauffement : rampe orange à une teinte (séquentiel), du clair au foncé
CHALEUR = LinearSegmentedColormap.from_list("chaleur", ["#fff4ec", "#fbb68a", "#f47230", "#b4470f", "#5c2003"])

FAMILLES = [(RL, "apprise par RL"), (SANS_APPR, "sans apprentissage"), (REF, "référence")]

# (clé, libellé, couleur, accès à la mesure d'un assemblage)
METHODES = [
    ("oracle", "Oracle (borne sup.)", REF_FONCE, lambda r: r["oracle"]),
    ("gnn_ppo_ft", "GNN 2", RL, lambda r: r["gnn_ppo_ft"]),
    ("gnn_ppo_residuelle", "GNN 1", RL, lambda r: r["gnn_ppo_residuelle"]),
    ("mlp", "MLP par plaque", RL, lambda r: r["mlp"]),
    ("H1", "Heuristique H1", SANS_APPR, lambda r: r["H1"]),
    ("uniforme_2mm", "Tout à 2 mm", REF, lambda r: r["uniformes"]["1"]),
    ("planificateur", "Planificateur (20 résol.)", SANS_APPR, lambda r: r["planificateur"]["8 mm"]["20"]),
    ("fin", "Maillage fin (1 mm)", REF_FONCE, lambda r: r["reference"]),
]

FS = 9  # taille de base des textes [pt], à la taille réelle sur l'affiche
# Largeurs des colonnes de affiche/affiche.tex [pouces] : figures insérées sans mise à l'échelle
L_GAUCHE, L_DROITE, L_PLEINE = 4.93, 5.67, 10.9
plt.rcParams.update({"font.size": FS, "axes.titlesize": FS, "xtick.labelsize": FS - 1,
                     "ytick.labelsize": FS, "legend.fontsize": FS - 0.5, "pdf.fonttype": 42})


# Langue des figures (option --langue) : textes traduits par t(), nombres formatés par num()
LANGUE = "fr"
# Option --meilleur-gnn : seule la meilleure GNN (GNN 2, nommée « GNN ») apparaît dans les figures
MEILLEUR_GNN = False
EN = {
    "apprise par RL": "learned by RL", "sans apprentissage": "no learning", "référence": "reference",
    "Oracle (borne sup.)": "Oracle (upper bound)", "MLP par plaque": "Per-plate MLP",
    "Heuristique H1": "Heuristic H1", "Tout à 2 mm": "All at 2 mm",
    "Planificateur (20 résol.)": "Planner (20 solves)", "Maillage fin (1 mm)": "Fine mesh (1 mm)",
    "1 nœud": "1 node", "composant chauffant": "heating component",
    "Oracle (solution fine)": "Oracle (fine solution)",
    "surchauffe\nratée": "missed\noverheating", "échauffement T − T∞ (K)": "temperature rise T − T∞ (K)",
    "tout à 2 mm": "all at 2 mm", "GNN initiale": "Initial GNN",
    "itérations de PPO": "PPO iterations", "récompense r": "reward r",
}


def t(s: str) -> str:
    """Texte dans la langue des figures (avec --meilleur-gnn, « GNN 2 » devient « GNN »)."""
    if MEILLEUR_GNN and s == "GNN 2":
        return "GNN"
    return EN.get(s, s) if LANGUE == "en" else s


def num(x, nd=0) -> str:
    """Nombre au format de la langue : 1 337,5 (français) ou 1,337.5 (anglais) ; signe moins typographique."""
    s = f"{x:,.{nd}f}"
    if LANGUE == "fr":
        s = s.replace(",", " ").replace(".", ",")
    return s.replace("-", "−")


def pct(x) -> str:
    """Pourcentage : « 64 % » (français) ou « 64% » (anglais)."""
    return f"{num(x)} %" if LANGUE == "fr" else f"{num(x)}%"


def style(ax, grid_axis="x"):
    ax.set_facecolor("white")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(REF)
    ax.tick_params(colors=INK2, length=0)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"), facecolor="white")
    fig.savefig(path.with_suffix(".png"), dpi=300, facecolor="white")
    plt.close(fig)


def legende_familles(fig):
    handles = [Patch(facecolor=c, label=t(lab)) for c, lab in FAMILLES]
    fig.legend(handles=handles, loc="outside lower left", ncol=3, frameon=False,
               labelcolor=INK, handlelength=1.1, columnspacing=1.2)


# --------------------------------------------------------------------------------------------
# Mesures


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
        e["fois_moins_cher"] = 1.0 / e["tps"]
        e["mieux_que_H1"] = int(sum(a < b for a, b in zip(e["par_assemblage"], m["H1"]["par_assemblage"])))
        e["mieux_que_2mm"] = int(sum(a < b for a, b in zip(e["par_assemblage"], m["uniforme_2mm"]["par_assemblage"])))
    return out


# --------------------------------------------------------------------------------------------
# Résultats


def figure_marge(ms, path):
    """Barres horizontales : part de la marge. Le maillage fin, hors échelle, est cité dans la légende."""
    rows = [m for m in ms if m["cle"] != "fin"]
    y = np.arange(len(rows))[::-1]
    fig, ax = plt.subplots(figsize=(L_DROITE, 2.3), layout="constrained")
    style(ax)
    for yi, m in zip(y, rows):
        v = 100 * m["part_marge"]
        ax.barh(yi, v, height=0.64, color=m["couleur"], edgecolor="white", linewidth=1.5)
        if v >= 0:
            ax.text(v + 3, yi, pct(v), va="center", ha="left", color=INK,
                    fontweight="bold" if m["couleur"] == RL else "normal")
        else:  # barre négative : valeur dans la barre, pour ne pas toucher le nom de la méthode
            ax.text(v + 5, yi, pct(v), va="center", ha="left", color="white")
    ax.axvline(0, color=INK2, lw=0.8)
    ax.axvline(100, color=INK2, lw=0.8, ls=(0, (4, 3)))
    ax.set_yticks(y, [t(m["methode"]) for m in rows], color=INK)
    ax.set_xlim(-160, 125)
    ticks = [-150, -100, -50, 0, 50, 100]
    ax.set_xticks(ticks, [pct(v) for v in ticks])
    legende_familles(fig)
    save(fig, path)


def figure_cout_securite(ms, n_above, path):
    """Deux panneaux sur les mêmes lignes : × moins cher que le maillage fin, surchauffes ratées."""
    y = np.arange(len(ms))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(L_DROITE, 2.1), sharey=True, layout="constrained")
    if LANGUE == "en":
        titres = ["× cheaper\nthan the fine mesh", f"Missed overheatings\n(out of {n_above} actual)"]
    else:
        titres = ["× moins cher\nque le maillage fin", f"Surchauffes ratées\n(sur {n_above} réelles)"]
    panels = [("fois_moins_cher", titres[0], lambda v: f"×{num(v)}"),
              ("manques", titres[1], lambda v: f"{v:d}")]
    for ax, (key, title, fmt) in zip(axes, panels):
        style(ax)
        for yi, m in zip(y, ms):
            v = m[key]
            ax.barh(yi, v, height=0.64, color=m["couleur"], edgecolor="white", linewidth=1.5)
            ax.annotate(fmt(v), (v, yi), xytext=(3, 0), textcoords="offset points", va="center", color=INK)
        top = max(m[key] for m in ms)
        ax.set_xlim(0, top * 1.3 if top else 1)
        if key == "manques":
            ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(1))
        ax.set_title(title, loc="left", color=INK)
    axes[0].set_yticks(y, [t(m["methode"]) for m in ms], color=INK)
    legende_familles(fig)
    save(fig, path)


# --------------------------------------------------------------------------------------------
# Exemple de maillages


def choisir_graine(rows) -> int:
    """Assemblage d'exemple lisible : 10 plaques, oracle >= GNN 2 > H1, GNN 2 différente de H1 sur au
    moins 3 plaques ; parmi ceux-là, gain de GNN 2 sur H1 médian (ni le meilleur ni le pire cas)."""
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


def _cadre(ax, xs, ys):
    ax.set_xlim(min(xs) - 1, max(xs) + 1)
    ax.set_ylim(min(ys) - 1, max(ys) + 1)
    ax.set_aspect("equal")
    ax.axis("off")


def figure_exemple(rows, cfg, seed, path):
    row = next(r for r in rows if r["graine"] == seed)
    asm = generate_assembly(seed, cfg["generateur"])
    panels = [(t("Heuristique H1"), row["H1"]), (t("GNN 2"), row["gnn_ppo_ft"]),
              (t("Oracle (solution fine)"), row["oracle"])]
    xs = [p.x for p in asm.plates] + [p.x + p.width for p in asm.plates]
    ys = [p.y for p in asm.plates] + [p.y + p.height for p in asm.plates]
    fig, axes = plt.subplots(1, 3, figsize=(0.685 * L_PLEINE, 2.55), layout="constrained")
    for ax, (title, e) in zip(axes, panels):
        for i, p in enumerate(asm.plates):
            lv = e["action"][i]
            ax.add_patch(Rectangle((p.x, p.y), p.width, p.height, facecolor=NIVEAUX[lv], lw=1.0,
                                   edgecolor=REF if lv == 4 else "white", hatch="//" if lv == 4 else None))
            x, y, ha, va = _position_etiquette(p, [c for c in asm.components if c.plate == i])
            ax.text(x, y, t(NOMS_NIVEAUX[lv]), ha=ha, va=va, fontsize=FS - 2.5, color="white" if lv <= 2 else INK,
                    fontweight="bold", zorder=4,
                    bbox=dict(boxstyle="round,pad=0.1", facecolor=NIVEAUX[lv], edgecolor="none", alpha=0.9))
        for c in asm.components:
            ax.add_patch(Rectangle((c.x, c.y), c.width, c.height, facecolor=COMPOSANT, edgecolor=INK, lw=0.8, zorder=3))
        _cadre(ax, xs, ys)
        ax.set_title(f"{title}\nr = {num(e['r'], 3)}", fontsize=FS, color=INK, loc="left")
    handles = [Patch(facecolor=c, edgecolor=REF if k == 4 else c, hatch="//" if k == 4 else None, label=t(nm))
               for k, (c, nm) in enumerate(zip(NIVEAUX, NOMS_NIVEAUX))]
    handles.append(Patch(facecolor=COMPOSANT, edgecolor=INK, label=t("composant chauffant")))
    fig.legend(handles=handles, loc="outside lower center", ncol=6, frameon=False, labelcolor=INK,
               fontsize=FS - 1.5, handlelength=1.4, columnspacing=1.0)
    save(fig, path)


# --------------------------------------------------------------------------------------------
# Problème


def figure_probleme(cfg, seed, path):
    """Même assemblage, maillage fin contre un nœud par plaque : champ d'échauffement, composants,
    et le composant dont la surchauffe est ratée par le modèle grossier."""
    import env
    from comparer_planificateur import timed_reference
    from mesh import level_sizes

    asm = generate_assembly(seed, cfg["generateur"])
    sizes = level_sizes(cfg)
    n = len(asm.plates)
    ref, _ = timed_reference(asm, sizes)
    info = ref.info(asm)
    fine = env.solve_levels(asm, [0] * n, sizes)
    coarse = env.solve_levels(asm, [len(sizes) - 1] * n, sizes)
    Tg = env.interpolate_on(coarse, ref)
    Mg = env.component_maxima(asm, coarse, ref.comp_nodes, Tg)
    err_K = float(np.mean([np.abs(ref.T[idx] - Tg[idx]).mean() for idx in ref.piece_nodes]))
    tps = (len(coarse.nodes) / len(fine.nodes)) ** cfg["recompense"]["exposant_tps"]
    above_f = info.Mf > info.T_crit
    missed = above_f & ~(Mg > info.T_crit)

    vmax = float(fine.T.max() - asm.T_inf)
    xs = [p.x for p in asm.plates] + [p.x + p.width for p in asm.plates]
    ys = [p.y for p in asm.plates] + [p.y + p.height for p in asm.plates]
    fig, axes = plt.subplots(1, 2, figsize=(L_GAUCHE, 2.8), layout="constrained")
    if LANGUE == "en":
        titles = [f"Fine mesh: {num(len(fine.nodes))} nodes", f"1 node per plate: {num(len(coarse.nodes))} nodes"]
        subs = ["the reference, expensive", f"×{num(1 / tps)} cheaper, error {num(err_K)} K"]
    else:
        titles = [f"Maillage fin : {num(len(fine.nodes))} nœuds",
                  f"1 nœud par plaque : {num(len(coarse.nodes))} nœuds"]
        subs = ["la référence, coûteuse", f"×{num(1 / tps)} moins cher, erreur {num(err_K)} K"]
    for k, (ax, sol) in enumerate(zip(axes, (fine, coarse))):
        tpc = ax.tripcolor(sol.nodes[:, 0], sol.nodes[:, 1], sol.triangles, sol.T - asm.T_inf,
                           shading="gouraud", cmap=CHALEUR, vmin=0, vmax=vmax, rasterized=True)
        for p in asm.plates:
            ax.add_patch(Rectangle((p.x, p.y), p.width, p.height, fill=False, edgecolor="white", lw=0.8))
        for j, c in enumerate(asm.components):
            ax.add_patch(Rectangle((c.x, c.y), c.width, c.height, fill=False, lw=1.4 if above_f[j] else 0.8,
                                   edgecolor=INK if above_f[j] else INK2, ls="-" if above_f[j] else (0, (2, 1.5))))
            if k == 1 and missed[j]:
                ax.annotate(t("surchauffe\nratée"), (c.x + c.width / 2, c.y + c.height), xytext=(0, 14),
                            textcoords="offset points", ha="center", fontsize=FS - 1, color=INK,
                            arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9))
        _cadre(ax, xs, ys)
        ax.set_title(f"{titles[k]}\n{subs[k]}", fontsize=FS - 1, color=INK, loc="left")
    cb = fig.colorbar(tpc, ax=axes, location="right", fraction=0.04, aspect=18, shrink=0.85)
    cb.set_label(t("échauffement T − T∞ (K)"), color=INK2, fontsize=FS - 1.5)
    cb.ax.tick_params(labelsize=FS - 1.5, colors=INK2, length=0)
    cb.outline.set_visible(False)
    save(fig, path)
    return {"graine": seed, "N_f": len(fine.nodes), "N_un_noeud": len(coarse.nodes), "fois_moins_cher": 1 / tps,
            "err_K": err_K, "composants": len(asm.components), "au_dessus": int(above_f.sum()),
            "rates": int(missed.sum())}


GRAINE_SITE = 600064  # assemblage de la figure d'ouverture du site du projet (karambatoure6-sys.github.io/rl-fem-site-test)
ROUGE = "#ec4647"     # composants (site du projet)
T_RAMP = ["#fdf1e9", "#fbd3b9", "#f8ad84", "#f47230", "#d4561a", "#a33f10", "#6e2a0a"]  # orange du site


def figure_probleme_1mm(cfg, seed, path):
    """Figure d'ouverture du site du projet, « Tout à 1 mm (référence) » : à gauche le niveau de chaque
    plaque (toutes à 1 mm, en bleu), les composants (cadres rouges) et l'écoulement d'air ; à droite
    l'échauffement T − T_air du maillage fin (dégradé orange), composants au-dessus de T_crit en rouge."""
    import env
    from comparer_planificateur import timed_reference
    from mesh import level_sizes

    asm = generate_assembly(seed, cfg["generateur"])
    sizes = level_sizes(cfg)
    n = len(asm.plates)
    ref, _ = timed_reference(asm, sizes)
    info = ref.info(asm)
    fine = env.solve_levels(asm, [0] * n, sizes)
    hot = info.Mf > info.T_crit
    dT = fine.T - asm.T_inf
    cmap = LinearSegmentedColormap.from_list("site", T_RAMP)

    xs = [p.x for p in asm.plates] + [p.x + p.width for p in asm.plates]
    ys = [p.y for p in asm.plates] + [p.y + p.height for p in asm.plates]
    fig, axes = plt.subplots(1, 2, figsize=(L_GAUCHE, 2.8), layout="constrained")
    if LANGUE == "en":
        titles = [f"All plates at 1 mm: {num(len(fine.nodes))} nodes\n(the reference) · arrow: air flow",
                  "Resulting temperature rise\nred: component above its T_crit"]
        cb_label, air = "temperature rise T − T_air (K)", "air"
    else:
        titles = [f"Tout à 1 mm : {num(len(fine.nodes))} nœuds\n(la référence) · flèche : écoulement d'air",
                  "Échauffement obtenu\nrouge : composant au-dessus de sa T_crit"]
        cb_label, air = "échauffement T − T_air (K)", "air"

    # Gauche : niveaux (toutes les plaques à 1 mm), composants, écoulement
    ax = axes[0]
    for p in asm.plates:
        ax.add_patch(Rectangle((p.x, p.y), p.width, p.height, facecolor=NIVEAUX[0], edgecolor="white", lw=1.2))
    for c in asm.components:
        ax.add_patch(Rectangle((c.x, c.y), c.width, c.height, fill=False, edgecolor=ROUGE, lw=1.3, zorder=3))
    (x0, y0), (dx, dy), L = asm.x0, asm.flow_direction, 20.0
    ax.annotate("", (x0 + L * dx, y0 + L * dy), (x0, y0), annotation_clip=False, zorder=5,
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6, mutation_scale=10))
    ax.plot([x0], [y0], "o", color=INK, ms=3.5, zorder=5, clip_on=False)
    ax.text(x0, y0 - 3, air, color=INK, fontsize=FS - 2, ha="center", va="top", zorder=5)

    # Droite : échauffement du maillage fin
    ax = axes[1]
    tpc = ax.tripcolor(fine.nodes[:, 0], fine.nodes[:, 1], fine.triangles, dT, shading="gouraud", cmap=cmap,
                       vmin=0, vmax=float(dT.max()), rasterized=True)
    # Maillage (comme le bouton « afficher le maillage » du site : arêtes gris foncé translucides)
    ax.triplot(fine.nodes[:, 0], fine.nodes[:, 1], fine.triangles, color=INK, lw=0.12, alpha=0.35)
    for p in asm.plates:
        ax.add_patch(Rectangle((p.x, p.y), p.width, p.height, fill=False, edgecolor=INK, lw=0.6, alpha=0.7))
    for j, c in enumerate(asm.components):
        if hot[j]:
            ax.add_patch(Rectangle((c.x, c.y), c.width, c.height, fill=False, edgecolor="white", lw=2.6, zorder=3))
            ax.add_patch(Rectangle((c.x, c.y), c.width, c.height, fill=False, edgecolor=ROUGE, lw=1.4, zorder=4))
        else:
            ax.add_patch(Rectangle((c.x, c.y), c.width, c.height, fill=False, edgecolor=INK, lw=0.7, zorder=3))
    for ax, title in zip(axes, titles):
        _cadre(ax, xs, ys)
        ax.set_title(title, fontsize=FS - 1.5, color=INK, loc="left")
    cb = fig.colorbar(tpc, ax=axes, location="right", fraction=0.04, aspect=18, shrink=0.85)
    cb.set_label(cb_label, color=INK2, fontsize=FS - 1.5)
    cb.ax.tick_params(labelsize=FS - 1.5, colors=INK2, length=0)
    cb.outline.set_visible(False)
    save(fig, path)
    return {"graine": seed, "N_f": len(fine.nodes), "composants": len(asm.components), "au_dessus": int(hot.sum()),
            "dT_max": float(dT.max())}


# --------------------------------------------------------------------------------------------
# Apprentissage


def figure_apprentissage(path):
    """r de la politique déterministe sur les 50 assemblages de suivi, au fil des itérations PPO :
    GNN initiale (11 couches tanh, sans connexion résiduelle) contre GNN 1 (réseau résiduel),
    mêmes réglages de PPO."""
    def lire(p):
        """Première exécution seulement (relance 0) : les relances repartent de zéro avec d'autres
        réglages ; la relance 0 de la GNN initiale a les mêmes réglages de PPO que GNN 1."""
        with open(p, encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if int(r.get("relance") or 0) == 0]
        return np.array([int(r["iter"]) for r in rows]), np.array([float(r["r_deterministe"]) for r in rows])
    rdir = ROOT / "results" / "v3"
    it0, r0 = lire(rdir / "ppo_machine2" / "train_eval.csv")
    it1, r1 = lire(rdir / "ppo_residuelle" / "train_eval.csv")
    uni = json.loads((rdir / "ppo_residuelle" / "train_summary.json").read_text())["r_meilleur_uniforme_suivi"]
    xmax = 1600
    fig, ax = plt.subplots(figsize=(0.45 * L_GAUCHE, 1.55), layout="constrained")
    style(ax, grid_axis="y")
    ax.axhline(uni, color=REF, lw=0.9, ls=(0, (4, 3)))
    ax.text(xmax, uni + 0.012, t("tout à 2 mm"), color=INK2, fontsize=FS - 2, ha="right", va="bottom")
    keep0 = it0 <= xmax
    ax.plot(it0[keep0], r0[keep0], color=REF_FONCE, lw=1.3, marker="o", ms=2)
    ax.plot(it1, r1, color=RL, lw=1.5, marker="o", ms=2)
    ax.text(xmax, r0[keep0][-1] - 0.04, t("GNN initiale"), color=INK, fontsize=FS - 1.5, ha="right", va="top")
    ax.text(xmax, r1[-1] + 0.03, "GNN 1", color=INK, fontsize=FS - 1.5, ha="right", va="bottom", fontweight="bold")
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.75, -0.05)
    ax.set_yticks([-0.7, -0.4, -0.1], [num(t, 1) for t in (-0.7, -0.4, -0.1)])
    ax.set_xticks([0, 500, 1000, 1500], [num(v) for v in (0, 500, 1000, 1500)])
    ax.tick_params(labelsize=FS - 2)
    ax.set_xlabel(t("itérations de PPO"), color=INK2, fontsize=FS - 2, labelpad=1)
    ax.set_ylabel(t("récompense r"), color=INK2, fontsize=FS - 2, labelpad=1)
    save(fig, path)


# --------------------------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graine", type=int, default=None, help="assemblage des figures d'exemple")
    ap.add_argument("--langue", choices=("fr", "en"), default="fr",
                    help="langue des figures (en : figures/v3/affiche/en/, pour affiche/poster_en.tex)")
    ap.add_argument("--meilleur-gnn", action="store_true",
                    help="ne garder que la meilleure GNN (GNN 2), nommée « GNN » (affiche anglaise)")
    args = ap.parse_args()
    global LANGUE, MEILLEUR_GNN, METHODES
    LANGUE, MEILLEUR_GNN = args.langue, args.meilleur_gnn
    if MEILLEUR_GNN:
        METHODES = [m for m in METHODES if m[0] != "gnn_ppo_residuelle"]
    cfg = load_config()
    data = json.loads((results_dir(cfg) / "planificateur.json").read_text(encoding="utf-8"))
    rows = data["assemblages"]
    ms = mesures(rows, cfg["recompense"])
    out = figures_dir(cfg) / "affiche" / ("en" if LANGUE == "en" else "")
    seed = args.graine or choisir_graine(rows)
    figure_marge(ms, out / "part_de_la_marge")
    figure_cout_securite(ms, data["resume"]["composants_au_dessus_de_T_crit"], out / "cout_securite")
    figure_exemple(rows, cfg, seed, out / "exemple_maillages")
    pb = figure_probleme(cfg, seed, out / "probleme")
    print("problème (1 mm) :", figure_probleme_1mm(cfg, GRAINE_SITE, out / "probleme_1mm"))
    figure_apprentissage(out / "apprentissage")
    if LANGUE == "en" or MEILLEUR_GNN:
        print("figures :", out)
        return

    cols = ["methode", "penalite", "part_marge", "tps", "fois_moins_cher", "resolutions", "err_K", "manques",
            "fausses_alertes", "verdict_juste", "secondes_mediane", "mieux_que_H1", "mieux_que_2mm"]
    tdir = results_dir(cfg) / "affiche"
    tdir.mkdir(parents=True, exist_ok=True)
    with open(tdir / "tableau.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for m in ms:
            w.writerow([m["methode"]] + [m[c] for c in cols[1:]])
    for m in ms:
        print(f"{m['methode']:30s} −r {m['penalite']:.4f}  marge {100 * m['part_marge']:6.0f} %  "
              f"×{m['fois_moins_cher']:5.1f}  err {m['err_K']:.3f} K  manqués {m['manques']}  "
              f"> H1 {m['mieux_que_H1']}  > 2 mm {m['mieux_que_2mm']}")
    print("exemple :", seed, "| problème :", pb)


if __name__ == "__main__":
    main()
