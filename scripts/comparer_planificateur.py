"""Coûts et qualité du planificateur honnête, comparés au maillage fin et à la politique RL.

Pour chaque assemblage de test (graines "test" de config/v3.json) :
  - référence tout au niveau 0, chronométrée (maillage + assemblage + résolution) ;
  - planificateur honnête (src/baselines/planificateur.py), pour chaque départ (tout en un nœud, tout à
    8 mm) et chaque budget (5, 10, 20, 40 résolutions), et sans budget ; les recherches d'un même assemblage partagent leurs résolutions, mais chacune
    compte toutes celles qu'elle a demandées, avec leur temps de première résolution ;
  - chaque action uniforme (une résolution chacune) ;
  - la politique RL si --actions-rl est donné : fichier JSON {"graine": [niveau par plaque]} (une
    résolution, chronométrée de la même façon).

Coût d'une méthode : Tps cumulé = Σ (N / N_f)^(3/2) sur toutes ses résolutions (1 pour le maillage
fin), et temps réel cumulé. Qualité de l'action finale, mesurée avec la référence (ce que le
planificateur n'a jamais vu) : Err en K, r, composants dont le verdict « dépasse T_crit » diffère.

Écrit results/v3/planificateur.json et figures/v3/planificateur_couts.png.
Lancer avec : uv run python scripts/comparer_planificateur.py [--nombre 100] [--processus 4]
              [--actions-rl fichier.json] [--figure-seulement]
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import parallel  # noqa: E402,F401  (un seul fil BLAS, avant numpy)

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

from problem import env  # noqa: E402
from config import figures_dir, load_config, results_dir  # noqa: E402
from problem.generator import generate_assembly  # noqa: E402
from problem.mesh import REFERENCE_LEVEL, level_names, level_sizes  # noqa: E402
from baselines.planificateur import BUDGETS, plan, solve, start_level  # noqa: E402

BUDGET_KEYS = [str(b) for b in BUDGETS] + ["sans"]
STARTS = ("un nœud", "8 mm")   # départs du planificateur (noms de mesh.level_names)

# Palette de référence (skill dataviz) : bleu et vert d'eau = planificateur selon le départ,
# orange = RL, gris = références (3 teintes au plus : plafond des nuages de points)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
START_COLORS = {"un nœud": BLUE, "8 mm": AQUA}
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#8c8c8c"


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def timed_reference(assembly, sizes):
    """(Reference, secondes) : même construction que env.make_reference, résolution chronométrée."""
    t = time.perf_counter()
    sol = env.solve_levels(assembly, [REFERENCE_LEVEL] * len(assembly.plates), sizes)
    seconds = time.perf_counter() - t
    comp_nodes = [env.nodes_in_rect(sol.nodes, c.rect) for c in assembly.components]
    Mf = env.component_maxima(assembly, sol, comp_nodes, sol.T)
    ref = env.Reference(sol.nodes, sol.T, sol.piece_nodes, comp_nodes, Mf, float(sol.T.max() - assembly.T_inf))
    return ref, seconds


def quality(assembly, sol, ref, info, rc) -> dict:
    """Qualité d'une solution mesurée avec la référence (mêmes formules que env.raw_terms)."""
    Tg = env.interpolate_on(sol, ref)
    err_K = float(np.mean([np.abs(ref.T[idx] - Tg[idx]).mean() for idx in ref.piece_nodes]))
    Mg = env.component_maxima(assembly, sol, ref.comp_nodes, Tg)
    tps, err, seuil = env.reward_terms(len(sol.nodes), err_K, Mg, info, rc)
    above_f, above_g = info.Mf > info.T_crit, Mg > info.T_crit
    return {"err_K": err_K, "err": float(err), "seuil": float(seuil), "tps_action": float(tps),
            "r": float(env.combine(tps, err, seuil, rc)),
            "manques": int(np.sum(above_f & ~above_g)), "fausses_alertes": int(np.sum(~above_f & above_g)),
            "verdict_juste": bool(np.all(above_f == above_g))}


def one_resolution(assembly, action, sizes, ref, info, rc) -> dict:
    s = solve(assembly, tuple(int(v) for v in action), sizes)
    q = quality(assembly, s.sol, ref, info, rc)
    return {"action": list(s.action), "resolutions": 1, "tps_cumule": q["tps_action"], "secondes": s.seconds, **q}


def evaluate_task(args) -> dict:
    """Pour un pool : args = (graine, cfg, action RL ou None) -> mesures de l'assemblage."""
    seed, cfg, rl_action = args
    assembly = generate_assembly(seed, cfg["generateur"])
    sizes, rc = level_sizes(cfg), cfg["recompense"]
    ref, ref_seconds = timed_reference(assembly, sizes)
    info = ref.info(assembly)
    N_f = len(ref.nodes)
    out = {"graine": seed, "n": len(assembly.plates), "m": len(assembly.components), "N_f": N_f,
           "depassements_f": int(np.sum(info.Mf > info.T_crit)),
           "reference": {"resolutions": 1, "tps_cumule": 1.0, "secondes": ref_seconds},
           "planificateur": {}, "uniformes": {}}

    cache = {}
    for start in STARTS:
        out["planificateur"][start] = {}
        for key, budget in zip(BUDGET_KEYS, [*BUDGETS, None]):
            res = plan(assembly, cfg, budget, cache, start=start_level(cfg, start))
            tps_search = sum((N / N_f) ** rc["exposant_tps"] for N, _ in res.resolutions.values())
            out["planificateur"][start][key] = {
                "action": list(res.action), "arret": res.stop, "pas": len(res.steps) - 1,
                "resolutions": res.n_resolutions, "tps_cumule": float(tps_search), "secondes": res.seconds,
                "N_f_estime": res.N_f_est, **quality(assembly, cache[res.action].sol, ref, info, rc)}
    for lv in range(len(sizes)):
        if lv != REFERENCE_LEVEL:
            out["uniformes"][str(lv)] = one_resolution(assembly, [lv] * len(assembly.plates), sizes, ref, info, rc)
    if rl_action is not None:
        out["rl"] = one_resolution(assembly, rl_action, sizes, ref, info, rc)
    return out


def summarize(rows, sizes) -> dict:
    """Médiane et quartiles des coûts, moyennes de la qualité, par méthode."""
    def stats(entries):
        q = lambda k: np.percentile([e[k] for e in entries], [25, 50, 75]).tolist()  # noqa: E731
        mean = lambda k: float(np.mean([e[k] for e in entries]))  # noqa: E731
        s = {"tps_cumule_q": q("tps_cumule"), "secondes_q": q("secondes"),
             "resolutions_q": q("resolutions"), "assemblages": len(entries)}
        if "err_K" in entries[0]:
            s.update({k: mean(k) for k in ("err_K", "err", "seuil", "r", "tps_action")})
            s["verdict_juste"] = mean("verdict_juste")
            s["manques"] = int(sum(e["manques"] for e in entries))
            s["fausses_alertes"] = int(sum(e["fausses_alertes"] for e in entries))
        return s

    names = level_names(sizes)
    out = {"reference": stats([r["reference"] for r in rows]),
           "planificateur": {s: {k: stats([r["planificateur"][s][k] for r in rows]) for k in BUDGET_KEYS}
                             for s in STARTS},
           "uniformes": {names[int(lv)]: stats([r["uniformes"][lv] for r in rows]) for lv in rows[0]["uniformes"]}}
    for s in STARTS:
        for k in BUDGET_KEYS:
            out["planificateur"][s][k]["arrets"] = {a: sum(r["planificateur"][s][k]["arret"] == a for r in rows)
                                                    for a in ("gain", "budget", "fin")}
    rl = [r["rl"] for r in rows if "rl" in r]
    if rl:
        out["rl"] = stats(rl)
    out["composants"] = int(sum(r["m"] for r in rows))
    out["composants_au_dessus_de_T_crit"] = int(sum(r["depassements_f"] for r in rows))
    return out


def _style(ax):
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(NEUTRAL)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot(summary, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    P, ref, uni = summary["planificateur"], summary["reference"], summary["uniformes"]
    rl = summary.get("rl")
    x = np.arange(len(BUDGET_KEYS))
    xlabels = [f"budget {k}" if k != "sans" else "sans budget" for k in BUDGET_KEYS]
    uni_names = list(uni)

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.8))
    for ax in axes:
        _style(ax)

    def panel(ax, key, unit, ref_label):
        # une seule résolution : de « tout un nœud » au plus fin des uniformes (zone de la politique RL)
        one = [uni[u][f"{key}_q"][1] for u in uni_names]
        ax.axhspan(min(one), max(one), color=NEUTRAL, alpha=0.12, lw=0)
        ax.text(len(x) - 0.55, min(one) * 1.08, "une seule résolution\n(uniformes ; zone de la politique RL)",
                ha="right", va="bottom", fontsize=8, color=INK2)
        ax.axhline(ref[f"{key}_q"][1], color=INK2, ls="--", lw=1.5)
        ax.text(-0.3, ref[f"{key}_q"][1] * 1.08, ref_label, fontsize=8.5, color=INK, va="bottom")
        for j, start in enumerate(STARTS):
            Ps, col, dx = P[start], START_COLORS[start], (j - 0.5) * 0.12
            med = np.array([Ps[k][f"{key}_q"][1] for k in BUDGET_KEYS])
            lo = med - np.array([Ps[k][f"{key}_q"][0] for k in BUDGET_KEYS])
            hi = np.array([Ps[k][f"{key}_q"][2] for k in BUDGET_KEYS]) - med
            ax.errorbar(x + dx, med, yerr=[lo, hi], color=col, lw=2, marker="o", ms=8, capsize=4,
                        mec="white", mew=1.5, label=f"planificateur, départ {start} : toute la recherche")
            if key == "tps_cumule":
                choice = [Ps[k]["tps_action"] for k in BUDGET_KEYS]
                ax.plot(x + dx, choice, color=col, lw=1.5, ls=":", marker="o", ms=8, mfc="white", mew=1.5,
                        label=f"planificateur, départ {start} : action choisie seule")
        if rl is not None:
            ax.axhline(rl[f"{key}_q"][1], color=ORANGE, lw=2, label="politique RL (1 résolution)")
        ax.set_yscale("log")
        ax.set_xticks(x, xlabels, fontsize=9)
        ax.set_ylabel(unit, color=INK, fontsize=10)

    panel(axes[0], "tps_cumule", "coût Tps cumulé (1 = maillage fin), échelle log",
          "maillage fin (1 résolution)")
    axes[0].set_title("Coût en Tps (médiane, quartiles)", color=INK, fontsize=11, loc="left")
    panel(axes[1], "secondes", "temps réel cumulé [s], échelle log",
          f"maillage fin : {ref['secondes_q'][1]:.2f} s")
    axes[1].set_title("Coût en temps réel, Gmsh compris (médiane, quartiles)", color=INK, fontsize=11, loc="left")

    ax = axes[2]
    for start in STARTS:
        Ps, col = P[start], START_COLORS[start]
        xs = [Ps[k]["tps_cumule_q"][1] for k in BUDGET_KEYS]
        xc = [Ps[k]["tps_action"] for k in BUDGET_KEYS]
        ys = [Ps[k]["err_K"] for k in BUDGET_KEYS]
        ax.plot(xs, ys, color=col, lw=2, marker="o", ms=8, mec="white", mew=1.5,
                label=f"planificateur, départ {start} : toute la recherche")
        ax.plot(xc, ys, color=col, lw=1.5, ls=":", marker="o", ms=8, mfc="white", mew=1.5,
                label=f"planificateur, départ {start} : action choisie seule")
        for k, xi, yi in zip(BUDGET_KEYS, xs, ys):
            ax.annotate(k if k != "sans" else "sans", (xi, yi), xytext=(5, 4), textcoords="offset points",
                        fontsize=7.5, color=INK2)
    ux = [uni[u]["tps_cumule_q"][1] for u in uni_names]
    uy = [uni[u]["err_K"] for u in uni_names]
    ax.scatter(ux, uy, s=40, color=NEUTRAL, zorder=3, label="tout uniforme (1 résolution)")
    for u, xi, yi in zip(uni_names, ux, uy):
        ax.annotate(u, (xi, yi), xytext=(6, -10), textcoords="offset points", fontsize=8, color=INK2)
    ax.scatter([1.0], [0.0], s=60, marker="s", color=INK2, zorder=3, label="maillage fin (référence, erreur 0)")
    if rl is not None:
        ax.scatter([rl["tps_cumule_q"][1]], [rl["err_K"]], s=70, color=ORANGE, zorder=4, label="politique RL")
    ax.set_xscale("log")
    ax.set_xlabel("coût Tps (médiane), échelle log", color=INK, fontsize=10)
    ax.set_ylabel("erreur moyenne |T_f − T_g| [K] (moyenne)", color=INK, fontsize=10)
    ax.set_title("Erreur contre coût", color=INK, fontsize=11, loc="left")

    handles, labels = [], []
    for a in axes:
        for h, lab in zip(*a.get_legend_handles_labels()):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9,
               labelcolor=INK)
    note = "" if rl is not None else " — politique RL v3 pas encore entraînée : seule sa zone (une résolution) est indiquée"
    fig.suptitle(f"Planificateur honnête : coût de la recherche ({ref['assemblages']} assemblages de test){note}",
                 color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.11, 1, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nombre", type=int, default=100, help="assemblages de test (les premières graines)")
    p.add_argument("--processus", type=int, default=4)
    p.add_argument("--actions-rl", type=Path, default=None)
    p.add_argument("--figure-seulement", action="store_true", help="refait la figure depuis le JSON")
    args = p.parse_args()

    cfg = load_config()
    sizes = level_sizes(cfg)
    out_json = results_dir(cfg) / "planificateur.json"
    fig_path = figures_dir(cfg) / "planificateur_couts.png"
    if args.figure_seulement:
        plot(json.loads(out_json.read_text(encoding="utf-8"))["resume"], fig_path)
        log(f"figure : {fig_path}")
        return

    seeds = list(range(*cfg["graines"]["test"]))[:args.nombre]
    rl = json.loads(args.actions_rl.read_text(encoding="utf-8")) if args.actions_rl else {}
    tasks = [(s, cfg, rl.get(str(s))) for s in seeds]
    rows, t0 = [], time.time()
    with parallel.make_pool(args.processus) as pool:
        for k, row in enumerate(pool.imap_unordered(evaluate_task, tasks), 1):
            rows.append(row)
            if k % 10 == 0 or k == len(tasks):
                log(f"{k}/{len(tasks)} assemblages ({time.time() - t0:.0f} s)")
    rows.sort(key=lambda r: r["graine"])
    summary = summarize(rows, sizes)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"processus": args.processus, "budgets": list(BUDGETS), "resume": summary,
                                    "assemblages": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    plot(summary, fig_path)
    log(f"écrit : {out_json} et {fig_path}")
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
