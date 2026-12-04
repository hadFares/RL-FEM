"""Environnement du bandit v3 : récompense d'une action (un niveau de maillage par plaque).

    r = -(alpha Tps + beta Err + gamma Seuil)

  - Tps = (N(a) / N_f)^(3/2), N = nombre de nœuds du maillage, N_f celui de la référence ;
  - Err = (1/n) Σ_i (moyenne sur les nœuds de référence de la plaque i de |T_f - T_g|) / ΔT_f,
    avec ΔT_f = max T_f - T_inf ; un nœud d'interface compte dans chaque plaque qui le contient ;
  - Seuil = (1/m) Σ_j |S_j(M_j^g) - S_j(M_j^f)|, S_j(T) = σ((T - (T_crit,j - δ)) / τ), m composants ;
  - M_j^f = maximum de T_f sur les nœuds de référence situés dans le rectangle du composant j
    (bords compris) ; M_j^g = maximum de T_g interpolé sur ces mêmes nœuds. Sans nœud de
    référence dans le rectangle : valeur au centre du composant (interpolée, pour T_f comme T_g).

« Tout au niveau 0 » est la référence : r = -alpha exactement.

Une résolution produit des termes bruts (N, Err en K, M^g par composant), qui ne dépendent que
de la physique : ils sont mis en cache, et Tps, Err, Seuil et r s'en déduisent pour n'importe
quels poids (reward_terms, combine). T_g est évalué aux nœuds de référence par interpolation P1
exacte, en localisant les points plaque par plaque avec un arbre k-d.
"""

import hashlib
import logging
import os
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import expit
from skfem import solve

from problem.assembly import Assembly
from config import cache_dir, load_config
from problem.heat import assemble_heat
from problem.mesh import REFERENCE_LEVEL, build_mesh, level_sizes

# heat.to_skfem passe des tableaux non contigus : scikit-fem le signale à chaque résolution
logging.getLogger("skfem").setLevel(logging.ERROR)


@dataclass
class Solution:
    """Champ P1 calculé pour une action : nœuds [mm], triangles, T [°C]."""

    nodes: np.ndarray
    triangles: np.ndarray
    piece: np.ndarray
    T: np.ndarray

    @property
    def piece_nodes(self) -> list[np.ndarray]:
        """Nœuds de chaque plaque (calculés à la demande : inutiles pour les termes bruts)."""
        return [np.unique(self.triangles[self.piece == i]) for i in range(int(self.piece.max()) + 1)]


def solve_levels(assembly: Assembly, levels, sizes=None) -> Solution:
    """Maille avec les niveaux donnés, assemble et résout."""
    levels = [int(lv) for lv in levels]
    mesh = build_mesh(assembly, levels, sizes)
    problem = assemble_heat(assembly, mesh)
    return Solution(mesh.nodes, mesh.triangles, mesh.piece, solve(problem.A, problem.b))


@dataclass
class Info:
    """Ce qu'il faut savoir d'un assemblage pour passer des termes bruts à la récompense."""

    N_f: int             # nœuds de la référence
    dT_f: float          # échauffement de la référence [K]
    Mf: np.ndarray       # (m,) M_j^f [°C]
    T_crit: np.ndarray   # (m,) T_crit,j [°C]


@dataclass
class Reference:
    """Solution de référence (tout au niveau 0) et nœuds de référence de chaque composant."""

    nodes: np.ndarray
    T: np.ndarray
    piece_nodes: list[np.ndarray]
    comp_nodes: list[np.ndarray]   # nœuds de référence dans le rectangle de chaque composant
    Mf: np.ndarray                 # (m,) M_j^f
    dT_f: float

    def info(self, assembly: Assembly) -> Info:
        return Info(len(self.nodes), self.dT_f, self.Mf, np.array([c.T_crit for c in assembly.components]))


def nodes_in_rect(nodes: np.ndarray, rect, tol: float = 1e-9) -> np.ndarray:
    """Indices des nœuds dans le rectangle (x, y, w, h), bords compris."""
    x, y, w, h = rect
    return np.flatnonzero((nodes[:, 0] >= x - tol) & (nodes[:, 0] <= x + w + tol)
                          & (nodes[:, 1] >= y - tol) & (nodes[:, 1] <= y + h + tol))


def component_maxima(assembly: Assembly, sol: Solution, comp_nodes, values: np.ndarray) -> np.ndarray:
    """M_j : maximum de `values` (champ aux nœuds de référence) sur les nœuds du composant j, ou
    valeur de la solution `sol` au centre du composant s'il n'y a aucun nœud de référence dedans."""
    M = np.empty(len(assembly.components))
    for j, (c, idx) in enumerate(zip(assembly.components, comp_nodes)):
        if len(idx):
            M[j] = values[idx].max()
        else:
            tri = sol.triangles[sol.piece == c.plate]
            M[j] = _interpolate_in(sol.nodes, tri, sol.T, np.array([c.center]))[0]
    return M


def make_reference(assembly: Assembly, sizes=None) -> Reference:
    sol = solve_levels(assembly, [REFERENCE_LEVEL] * len(assembly.plates), sizes)
    comp_nodes = [nodes_in_rect(sol.nodes, c.rect) for c in assembly.components]
    Mf = component_maxima(assembly, sol, comp_nodes, sol.T)
    return Reference(sol.nodes, sol.T, sol.piece_nodes, comp_nodes, Mf, float(sol.T.max() - assembly.T_inf))


# Références : petit cache en mémoire, et cache disque dans le dossier de l'empreinte physique
_REF_CACHE: OrderedDict = OrderedDict()
_REF_CACHE_SIZE = 16


def _fingerprint(assembly: Assembly, sizes) -> str:
    return hashlib.sha1((repr(assembly) + repr(list(sizes))).encode()).hexdigest()[:16]


def reference(assembly: Assembly, cfg: dict | None = None, disk: bool = True) -> Reference:
    """Référence de l'assemblage : mémoire, puis disque (results/cache/v3_<empreinte>/fine/),
    sinon calculée (et écrite sur disque si disk). Le nom du fichier porte la graine et une
    empreinte de l'assemblage lui-même : un assemblage modifié à la main ne relit pas celui
    de sa graine."""
    cfg = cfg or load_config()
    sizes = level_sizes(cfg)
    key = _fingerprint(assembly, sizes)
    if key in _REF_CACHE:
        _REF_CACHE.move_to_end(key)
        return _REF_CACHE[key]
    path = cache_dir(cfg, "fine") / f"{assembly.seed}_{key}.npz"
    if disk and path.exists():
        ref = _load_reference(path)
    else:
        ref = make_reference(assembly, sizes)
        if disk:
            _save_reference(ref, path)
    _REF_CACHE[key] = ref
    if len(_REF_CACHE) > _REF_CACHE_SIZE:
        _REF_CACHE.popitem(last=False)
    return ref


def _pack(arrays) -> tuple[np.ndarray, np.ndarray]:
    sizes = np.array([len(a) for a in arrays], dtype=np.int64)
    flat = np.concatenate(arrays).astype(np.int32) if len(arrays) else np.zeros(0, np.int32)
    return flat, sizes


def _unpack(flat, sizes) -> list[np.ndarray]:
    return list(np.split(flat.astype(np.int64), np.cumsum(sizes)[:-1])) if len(sizes) else []


def _save_reference(ref: Reference, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pn, pn_sizes = _pack(ref.piece_nodes)
    cn, cn_sizes = _pack(ref.comp_nodes)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        np.savez(f, nodes=ref.nodes, T=ref.T, piece_nodes=pn, piece_sizes=pn_sizes, comp_nodes=cn,
                 comp_sizes=cn_sizes, Mf=ref.Mf, dT_f=ref.dT_f)
    os.replace(tmp, path)


def _load_reference(path: Path) -> Reference:
    with np.load(path) as d:
        return Reference(d["nodes"], d["T"], _unpack(d["piece_nodes"], d["piece_sizes"]),
                         _unpack(d["comp_nodes"], d["comp_sizes"]), d["Mf"], float(d["dT_f"]))


# Interpolation P1 aux nœuds de référence
def _local_coords(tri: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Coordonnées barycentriques de p dans les triangles tri (..., 3, 2) -> (..., 3)."""
    a, b, c = tri[..., 0, :], tri[..., 1, :], tri[..., 2, :]
    j00, j01 = b[..., 0] - a[..., 0], c[..., 0] - a[..., 0]
    j10, j11 = b[..., 1] - a[..., 1], c[..., 1] - a[..., 1]
    dx, dy = p[..., 0] - a[..., 0], p[..., 1] - a[..., 1]
    det = j00 * j11 - j01 * j10
    x0 = (j11 * dx - j01 * dy) / det
    x1 = (-j10 * dx + j00 * dy) / det
    return np.stack([1.0 - x0 - x1, x0, x1], axis=-1)


def _interpolate_in(nodes, triangles, values, points, k=8):
    """Valeurs du champ P1 (nodes, triangles, values) aux points, tous dans le maillage."""
    tri = nodes[triangles]                                  # (M, 3, 2)
    k = min(k, len(triangles))
    cand = cKDTree(tri.mean(axis=1)).query(points, k)[1].reshape(len(points), k)
    lam = _local_coords(tri[cand], points[:, None, :])      # (P, k, 3)
    best = lam.min(axis=2).argmax(axis=1)                   # le triangle le plus « intérieur »
    rows = np.arange(len(points))
    chosen, lam_best = cand[rows, best], lam[rows, best]

    lost = np.flatnonzero(lam_best.min(axis=1) < -1e-9)    # pas trouvé parmi les k voisins
    if len(lost):
        chunk = max(1, 2_000_000 // len(triangles))
        for s in range(0, len(lost), chunk):
            idx = lost[s:s + chunk]
            lam_all = _local_coords(tri[None, :, :, :], points[idx, None, :])   # (p, M, 3)
            b = lam_all.min(axis=2).argmax(axis=1)
            chosen[idx], lam_best[idx] = b, lam_all[np.arange(len(idx)), b]
    return (lam_best * values[triangles[chosen]]).sum(axis=1)


def interpolate_on(sol: Solution, ref) -> np.ndarray:
    """T de `sol` évalué aux nœuds de `ref`, plaque par plaque (les deux maillages ont les mêmes
    plaques, donc un nœud de la plaque i de ref est dans les triangles de la plaque i de sol)."""
    out = np.empty(len(ref.nodes))
    for i, idx in enumerate(ref.piece_nodes):
        out[idx] = _interpolate_in(sol.nodes, sol.triangles[sol.piece == i], sol.T, ref.nodes[idx])
    return out


# Termes bruts et récompense
def raw_terms(assembly: Assembly, levels, ref: Reference, sizes=None) -> tuple[int, float, np.ndarray]:
    """(N, Err en K, M^g par composant) de l'action `levels`. Err en K = moyenne sur les plaques
    de la moyenne de |T_f - T_g| sur leurs nœuds de référence."""
    levels = [int(lv) for lv in levels]
    if all(lv == REFERENCE_LEVEL for lv in levels):          # l'action de référence elle-même
        return len(ref.nodes), 0.0, ref.Mf.copy()
    sol = solve_levels(assembly, levels, sizes)
    Tg = interpolate_on(sol, ref)
    err_K = float(np.mean([np.abs(ref.T[idx] - Tg[idx]).mean() for idx in ref.piece_nodes]))
    return len(sol.nodes), err_K, component_maxima(assembly, sol, ref.comp_nodes, Tg)


def danger(T, T_crit, delta: float, tau: float):
    """S(T) = σ((T - (T_crit - δ)) / τ), docs/recompense.md §6.1 (T_crit propre à chaque composant)."""
    return expit((np.asarray(T) - (np.asarray(T_crit) - delta)) / tau)


def reward_terms(N, err_K, Mg, info: Info, rc: dict):
    """(Tps, Err relatif, Seuil) à partir des termes bruts ; N, err_K de forme (...), Mg (..., m)."""
    tps = (np.asarray(N, dtype=float) / info.N_f) ** rc["exposant_tps"]
    err = np.asarray(err_K, dtype=float) / info.dT_f
    S = lambda T: danger(T, info.T_crit, rc["delta_K"], rc["tau_K"])  # noqa: E731
    seuil = np.abs(S(np.asarray(Mg, dtype=float)) - S(info.Mf)).mean(axis=-1)
    return tps, err, seuil


def combine(tps, err, seuil, rc: dict):
    """r = -(alpha Tps + beta Err + gamma Seuil)."""
    return -(rc["alpha"] * tps + rc["beta"] * err + rc["gamma"] * seuil)


def reward(assembly: Assembly, levels, cfg: dict | None = None) -> tuple[float, float, float, float]:
    """(r, Tps, Err, Seuil) de l'action `levels` (référence calculée en mémoire, sans disque)."""
    cfg = cfg or load_config()
    ref = reference(assembly, cfg, disk=False)
    N, err_K, Mg = raw_terms(assembly, levels, ref, level_sizes(cfg))
    tps, err, seuil = reward_terms(N, err_K, Mg, ref.info(assembly), cfg["recompense"])
    return float(combine(tps, err, seuil, cfg["recompense"])), float(tps), float(err), float(seuil)


def raw_terms_task(args) -> list[tuple]:
    """Pour un pool : args = (assemblage, actions, cfg) -> [(N, err_K, Mg), ...], une seule
    référence (lue ou écrite sur disque) pour toutes les actions de l'assemblage."""
    assembly, actions, cfg = args
    ref = reference(assembly, cfg)
    sizes = level_sizes(cfg)
    return [raw_terms(assembly, a, ref, sizes) for a in actions]


def info_task(args) -> Info:
    """Pour un pool : args = (assemblage, cfg) -> Info (calcule et écrit la référence au besoin)."""
    assembly, cfg = args
    return reference(assembly, cfg).info(assembly)
