"""Distributions du générateur v3 sur les 2 000 assemblages d'entraînement : n, nombre de
composants, puissances, h0, s0, diamètres des graphes de contact. Écrit figures/v3/generateur.png.

Lancer avec : uv run python plots/v3_generateur.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import figures_dir, load_config  # noqa: E402
from problem.generator import generate_assembly  # noqa: E402
from learning.graph import adjacency, diameter  # noqa: E402

cfg = load_config()
assemblies = [generate_assembly(s, cfg["generateur"]) for s in range(*cfg["graines"]["entrainement"])]
n = [len(a.plates) for a in assemblies]
m = [len(a.components) for a in assemblies]
powers = [c.power for a in assemblies for c in a.components]
diam = [diameter(adjacency(a)) for a in assemblies]

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes[0, 0].hist(n, bins=np.arange(min(n) - 0.5, max(n) + 1.5), rwidth=0.8)
axes[0, 0].set_title("nombre de plaques n")
axes[0, 1].hist(m, bins=np.arange(min(m) - 0.5, max(m) + 1.5), rwidth=0.8)
axes[0, 1].set_title("nombre de composants")
axes[0, 2].hist(powers, bins=np.logspace(np.log10(min(powers)), np.log10(max(powers)), 30))
axes[0, 2].set_xscale("log")
axes[0, 2].set_title(f"puissance d'un composant [W] ({len(powers)} composants)")
axes[1, 0].hist([a.h0 for a in assemblies], bins=30)
axes[1, 0].set_title("h0 [W/(m²·K)]")
axes[1, 1].hist([a.s0 for a in assemblies], bins=30)
axes[1, 1].set_title("s0 [mm]")
axes[1, 2].hist(diam, bins=np.arange(min(diam) - 0.5, max(diam) + 1.5), rwidth=0.8)
axes[1, 2].axvline(cfg["K"] + 0.5, color="r", ls="--", label=f"K = {cfg['K']}")
axes[1, 2].legend()
axes[1, 2].set_title("diamètre du graphe de contact")
fig.suptitle(f"Générateur v3 : {len(assemblies)} assemblages d'entraînement")
fig.tight_layout()
out = figures_dir(cfg) / "generateur.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=110)
print(out)
