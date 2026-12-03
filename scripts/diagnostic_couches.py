"""Diagnostic couche par couche des politiques GNN (docs/plan_reparation_gnn.md, T9).

Pour chaque modèle, sur les 50 assemblages de suivi (graines d'entraînement 0 à 49) :
- saturation de chaque couche : part des coefficients de Z^(k) avec |z| > 0,999 (tanh à plat,
  dérivée nulle ; architecture profonde seulement) ;
- dispersion entre plaques : moyenne sur les assemblages de mean_i ||Z_i - Z̄|| / mean_i ||Z_i||
  (0 : toutes les plaques ont le même vecteur) ;
- sortie : P(niveau <= 1) avec et sans composant, corrélation de P(niveau 2) avec le contact total.
Et, à l'initialisation (profonde K = 11 et résiduelle K = 3), la norme du gradient reçu par chaque
couche pour une perte d'imitation de H1 sur ces assemblages, rapportée à celle de la tête rho.

Couches : profonde, 0 = entrées standardisées, k = sortie de la couche k ; résiduelle, 0 = entrées,
1 = encodeur, 1 + k = sortie de la couche de passage de messages k.

Lancer avec : uv run python scripts/diagnostic_couches.py [--modele nom=chemin/model.pt ...]
Écrit results/v3/diagnostic_couches.json et figures/v3/reparation/diagnostic_couches.png.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import baselines  # noqa: E402
from config import load_config, results_dir  # noqa: E402
from graph import FEATURES, build_graph  # noqa: E402
from generator import generate_assembly  # noqa: E402
from policy import make_policy  # noqa: E402

N_SUIVI = 50
MODELES = {"profonde K = 11, après PPO (seconde machine)": "results/v3/ppo_machine2/model.pt",
           "résiduelle K = 3, professeur « un pas »": "results/v3/professeur_un_pas/model.pt"}
# palette catégorielle de référence (skill dataviz), trois premières teintes, ordre fixe
SERIES = ["#257de0", "#f47230", "#00b894"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def load(path):
    m = torch.load(ROOT / path, weights_only=False)
    pol = make_policy(m["in_dim"], m["K"], m["hidden"], m["L"], m.get("architecture", "profonde"))
    pol.load_state_dict(m["state_dict"])
    return pol.eval()


def embeddings(pol, A, X):
    if pol.architecture == "residuelle":
        return pol.embeddings(A, X)
    Z = (X - pol.x_mean) / pol.x_std
    A = A * pol.a_scale
    out = [Z]
    for msg, upd in zip(pol.msg, pol.upd):
        Z = upd(torch.cat([Z, A @ msg(Z)], dim=1))
        out.append(Z)
    return out


def layer_stats(pol, graphs):
    sat, disp = None, None
    for A, X in graphs:
        with torch.no_grad():
            zs = embeddings(pol, A, X)
        # couche 0 = entrées standardisées, pas une sortie de tanh : pas de saturation
        s = np.array([np.nan] + [float((Z.abs() > 0.999).float().mean()) for Z in zs[1:]])
        d = np.array([float((Z - Z.mean(0)).norm(dim=1).mean() / (Z.norm(dim=1).mean() + 1e-12)) for Z in zs])
        sat, disp = (s, d) if sat is None else (sat + s, disp + d)
    sat, disp = sat / len(graphs), disp / len(graphs)
    return (None if pol.architecture == "residuelle" else [None] + sat[1:].tolist()), disp.tolist()


def output_stats(pol, graphs, has):
    with torch.no_grad():
        P = torch.cat([pol(A, X).T for A, X in graphs]).numpy()
    contact = np.concatenate([X[:, FEATURES.index("contact_total_cm")].numpy() for _, X in graphs])
    p01 = P[:, 0] + P[:, 1]
    return {"p01_composant": float(p01[has].mean()), "p01_sans": float(p01[~has].mean()),
            "corr_p2_contact": float(np.corrcoef(P[:, 2], contact)[0, 1]),
            "argmax_niveaux": [float(np.mean(P.argmax(1) == lv)) for lv in range(P.shape[1])]}


def init_gradients(architecture, K, norm, graphs, labels, L):
    """Norme du gradient de chaque couche / celle de la tête, à l'initialisation (imitation de H1)."""
    torch.manual_seed(0)
    pol = make_policy(len(FEATURES), K, 64, L, architecture)
    pol.set_normalization(*norm)
    loss = sum(-pol.log_probs(A, X).gather(0, y[None, :]).mean() for (A, X), y in zip(graphs, labels))
    loss.backward()
    norm_of = lambda mods: float(sum(p.grad.norm() ** 2 for m in mods for p in m.parameters()) ** 0.5)  # noqa: E731
    layers = [[m, u] for m, u in zip(pol.msg, pol.upd)]
    if architecture == "residuelle":
        layers = [[pol.enc]] + [[m, u, n] for m, u, n in zip(pol.msg, pol.upd, pol.norm)]
    head = norm_of([pol.rho])
    return [norm_of(mods) / head for mods in layers]


def plot(report, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT, "axes.edgecolor": TEXT_2,
                         "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.titlecolor": TEXT})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    series = [("profonde K = 11, initialisation", report["initialisation"]["profonde_K11"])] + \
        [(name, rec) for name, rec in report["modeles"].items()]
    colors = dict(zip([n for n, _ in series], SERIES))

    def finish(ax, title, ylabel):
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("couche k")
        ax.set_ylabel(ylabel)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    ax = axes[0]
    for name, rec in series:
        if rec.get("saturation") is not None:
            y = rec["saturation"][1:]
            ax.plot(range(1, len(y) + 1), y, "-o", color=colors[name], lw=2, ms=5, label=name)
    ax.set_ylim(-0.03, 1.05)
    finish(ax, "Saturation du tanh (|z| > 0,999)", "part des coefficients")
    ax.annotate("couche 8 : 100 % saturée", xy=(8, 1.0), xytext=(3.2, 0.9), color=TEXT_2, fontsize=9,
                arrowprops={"arrowstyle": "-", "color": TEXT_2, "lw": 0.8})

    ax = axes[1]
    for name, rec in series:
        y = rec["dispersion"]
        ax.plot(range(len(y)), y, "-o", color=colors[name], lw=2, ms=5, label=name)
        ax.annotate(f" {y[-1]:.2f}", xy=(len(y) - 1, y[-1]), color=TEXT, fontsize=9, va="center")
    ax.set_ylim(-0.03, 1.05)
    finish(ax, "Dispersion entre plaques", "||Z_i − Z̄|| / ||Z_i||  (0 : plaques identiques)")

    ax = axes[2]
    for key, label, color in (("profonde_K11", "profonde K = 11", SERIES[0]),
                              ("residuelle_K3", "résiduelle K = 3", SERIES[2])):
        g = report["gradient_initialisation"][key]
        ax.plot(range(1, len(g) + 1), g, "-o", color=color, lw=2, ms=5, label=label)
        ax.annotate(f" {label}", xy=(len(g), g[-1]) if key == "residuelle_K3" else (1, g[0]),
                    color=TEXT, fontsize=9, va="bottom")
    ax.set_yscale("log")
    finish(ax, "Gradient reçu à l'initialisation", "norme / norme de la tête (échelle log)")

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Pourquoi la GNN v3 n'apprenait pas : l'information de chaque plaque et le gradient "
                 "disparaissent dans l'architecture profonde", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modele", action="append", default=None, metavar="NOM=CHEMIN")
    args = ap.parse_args()
    torch.set_num_threads(1)
    cfg = load_config()
    specs = dict(s.rsplit("=", 1) for s in args.modele) if args.modele else \
        {n: p for n, p in MODELES.items() if (ROOT / p).exists()}
    asms = [generate_assembly(s, cfg["generateur"]) for s in range(N_SUIVI)]
    graphs = [tuple(torch.tensor(v, dtype=torch.float32) for v in build_graph(a)) for a in asms]
    has = np.concatenate([[any(c.plate == i for c in a.components) for i in range(len(a.plates))] for a in asms])
    h1 = json.loads((results_dir(cfg) / "calibration.json").read_text(encoding="utf-8"))["final"]["H1"]
    labels = [torch.tensor(baselines.h1_action(a, *h1)) for a in asms]

    report = {"n_suivi": N_SUIVI, "modeles": {}, "initialisation": {}, "gradient_initialisation": {}}
    norm = None
    for name, path in specs.items():
        pol = load(path)
        norm = norm or (pol.x_mean, pol.x_std, float(pol.a_scale))
        sat, disp = layer_stats(pol, graphs)
        report["modeles"][name] = {"chemin": path, "architecture": pol.architecture, "K": pol.K,
                                   "saturation": sat, "dispersion": disp, **output_stats(pol, graphs, has)}
    torch.manual_seed(0)
    fresh = make_policy(len(FEATURES), 11, 64, 5, "profonde")
    fresh.set_normalization(*norm)
    sat, disp = layer_stats(fresh, graphs)
    report["initialisation"]["profonde_K11"] = {"saturation": sat, "dispersion": disp}
    report["gradient_initialisation"] = {"profonde_K11": init_gradients("profonde", 11, norm, graphs, labels, 5),
                                         "residuelle_K3": init_gradients("residuelle", 3, norm, graphs, labels, 5)}

    for name, rec in [("profonde K = 11, initialisation", report["initialisation"]["profonde_K11"])] + \
            list(report["modeles"].items()):
        sat = " ".join("  -  " if v is None else f"{v:5.2f}" for v in (rec["saturation"] or [None]))
        print(f"{name}\n   saturation : {sat}\n   dispersion : " + " ".join(f"{v:5.2f}" for v in rec["dispersion"]))
        if "p01_composant" in rec:
            print(f"   P(niveau <= 1) avec / sans composant {rec['p01_composant']:.2f} / {rec['p01_sans']:.2f} ; "
                  f"corrélation P(niveau 2) / contact total {rec['corr_p2_contact']:+.2f}")
    for key, g in report["gradient_initialisation"].items():
        print(f"gradient à l'initialisation, {key} : " + " ".join(f"{v:.0e}" for v in g))
    (results_dir(cfg) / "diagnostic_couches.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    plot(report, ROOT / "figures/v3/reparation/diagnostic_couches.png")
    print("écrit results/v3/diagnostic_couches.json et figures/v3/reparation/diagnostic_couches.png")


if __name__ == "__main__":
    main()
