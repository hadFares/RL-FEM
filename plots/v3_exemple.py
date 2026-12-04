"""Figure de contrôle de la v3 : un assemblage, ses composants, le champ h(s), T_f, et T_g pour
deux niveaux uniformes. Écrit figures/v3/exemple_assemblage.png.

Lancer avec : uv run python plots/v3_exemple.py [graine]
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from problem import env  # noqa: E402
from config import figures_dir, load_config  # noqa: E402
from problem.generator import generate_assembly  # noqa: E402
from problem.heat import plot_temperature  # noqa: E402
from problem.mesh import Mesh, level_names, level_sizes  # noqa: E402

cfg = load_config()
sizes = level_sizes(cfg)
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
asm = generate_assembly(seed, cfg["generateur"])
n = len(asm.plates)
ref = env.reference(asm, cfg, disk=False)
fine = env.solve_levels(asm, [0] * n, sizes)
fig, axes = plt.subplots(2, 2, figsize=(14, 12))

# Plaques, matériaux, composants et direction de l'écoulement
ax = axes[0, 0]
for i, p in enumerate(asm.plates):
    ax.add_patch(Rectangle((p.x, p.y), p.width, p.height, facecolor=f"C{i % 10}", alpha=0.35, edgecolor="k"))
    ax.text(p.x + 1, p.y + p.height - 1, f"{i} {p.material}", fontsize=7, va="top")
for j, c in enumerate(asm.components):
    ax.add_patch(Rectangle((c.x, c.y), c.width, c.height, facecolor="red", edgecolor="k"))
    ax.text(c.x + c.width, c.y + c.height, f"{c.power:.2f} W\nΔT_crit {c.T_crit - asm.T_inf:.0f} K", fontsize=6)
d = np.array(asm.flow_direction)
ax.annotate("", xy=np.array(asm.x0) + 25 * d, xytext=asm.x0, arrowprops=dict(arrowstyle="->", lw=2, color="b"))
ax.plot(*asm.x0, "bo")
ax.set_title(f"graine {seed} : {n} plaques, {len(asm.components)} composants (rouge), écoulement (bleu)")

# h(s) aux nœuds de la référence
ax = axes[0, 1]
mesh = Mesh(fine.nodes, fine.triangles, fine.piece)
tpc = ax.tripcolor(fine.nodes[:, 0], fine.nodes[:, 1], fine.triangles, asm.h(fine.nodes[:, 0], fine.nodes[:, 1]),
                   shading="gouraud", cmap="viridis")
fig.colorbar(tpc, ax=ax, label="h [W/(m²·K)]")
ax.set_title(f"h(s) = h0 (1 + s/s0)^(-1/2), h0 = {asm.h0:.0f}, s0 = {asm.s0:.0f} mm")

# T_f et T_g pour deux niveaux (même échelle)
vmax = ref.T.max() - asm.T_inf
plot_temperature(asm, mesh, fine.T, ax=axes[1, 0], vmax=vmax, maxima=ref.Mf)
axes[1, 0].set_title(f"T_f (niveau 0, {level_names(sizes)[0]}, N = {len(fine.nodes)})")
for ax, lv in ((axes[1, 1], 3),):
    sol = env.solve_levels(asm, [lv] * n, sizes)
    _, err_K, Mg = env.raw_terms(asm, [lv] * n, ref, sizes)
    plot_temperature(asm, Mesh(sol.nodes, sol.triangles, sol.piece), sol.T, ax=ax, vmax=vmax, show_mesh=True, maxima=Mg)
    ax.set_title(f"T_g (tout au niveau {lv}, {level_names(sizes)[lv]}, N = {len(sol.nodes)}) : Err = {err_K:.2f} K")
for ax in axes.flat:
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_aspect("equal")
fig.tight_layout()
out = figures_dir(cfg) / "exemple_assemblage.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=110)
print(out)
