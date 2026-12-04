"""Bases de comparaison v3, toutes sans solution fine.

- uniformes : chaque niveau uniforme ;
- H1, règle sur composants : niveau a pour les plaques qui portent un composant, b pour leurs
  voisines qui n'en portent pas, c pour les autres (L³ réglages) ;
- H2, règle à résolution grossière : une résolution « tout au dernier niveau » (un nœud) donne
  une estimation T̂_j de chaque composant (maximum du champ grossier aux 4 coins et au centre du
  composant). Score d'une plaque : la plus petite marge T_crit,j - T̂_j de ses composants (+inf
  sans composant). Densité de puissance d'une plaque : puissance portée / aire [W/m²]. Niveau
  l_chaud si score <= t_m ou densité >= t_d, l_froid sinon : 4 paramètres (t_m, t_d, l_chaud,
  l_froid), grille d'au plus 200 réglages. Le coût de la résolution grossière est compté à part ;
- aléatoire : niveaux tirés uniformément, espérance estimée avec 64 tirages par assemblage.

Les paramètres de H1 et H2 et le meilleur uniforme se choisissent sur les assemblages de
calibration (T7), jamais sur le test.
"""

import itertools

import numpy as np

from problem import env
from problem.assembly import LENGTH_UNIT, Assembly
from learning.graph import adjacency
from problem.mesh import level_sizes

N_RANDOM = 64
H2_MARGINS = (None, 0.0, 5.0, 15.0, 40.0)   # t_m [K] ; None : critère de marge désactivé


def uniform_action(assembly: Assembly, level: int) -> tuple:
    return tuple([int(level)] * len(assembly.plates))


def h1_action(assembly: Assembly, a: int, b: int, c: int) -> tuple:
    """a sur les plaques à composant, b sur leurs voisines sans composant, c ailleurs."""
    carriers = {comp.plate for comp in assembly.components}
    A = adjacency(assembly)
    near = {j for i in carriers for j in np.flatnonzero(A[i] > 0)} - carriers
    return tuple(a if i in carriers else b if i in near else c for i in range(len(assembly.plates)))


def h1_grid(L: int) -> list[tuple]:
    return list(itertools.product(range(L), repeat=3))


def h2_estimates_task(args) -> tuple[np.ndarray, int]:
    """Pour un pool : args = (assemblage, cfg) -> (T̂ par composant [°C], nœuds de la résolution)."""
    assembly, cfg = args
    sizes = level_sizes(cfg)
    sol = env.solve_levels(assembly, [len(sizes) - 1] * len(assembly.plates), sizes)
    T_hat = np.empty(len(assembly.components))
    for j, c in enumerate(assembly.components):
        x, y, w, h = c.rect
        pts = np.array([(x, y), (x + w, y), (x, y + h), (x + w, y + h), c.center], dtype=float)
        T_hat[j] = env._interpolate_in(sol.nodes, sol.triangles[sol.piece == c.plate], sol.T, pts).max()
    return T_hat, len(sol.nodes)


def plate_scores(assembly: Assembly, T_hat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(score, densité) de chaque plaque : plus petite marge T_crit - T̂ de ses composants (+inf
    sans composant) et puissance portée par unité d'aire [W/m²]."""
    score = np.full(len(assembly.plates), np.inf)
    for c, t in zip(assembly.components, T_hat):
        score[c.plate] = min(score[c.plate], c.T_crit - t)
    area = np.array([p.width * p.height for p in assembly.plates]) * LENGTH_UNIT**2
    return score, assembly.plate_powers() / area


def h2_action(assembly: Assembly, T_hat: np.ndarray, t_m, t_d, hot: int, cold: int) -> tuple:
    score, density = plate_scores(assembly, T_hat)
    flag = np.zeros(len(score), dtype=bool)
    if t_m is not None:
        flag |= score <= t_m
    if t_d is not None:
        flag |= density >= t_d
    return tuple(int(hot) if f else int(cold) for f in flag)


def h2_grid(L: int, density_thresholds, max_settings: int = 200) -> list[tuple]:
    """Réglages (t_m, t_d, l_chaud, l_froid) avec l_chaud < l_froid ; t_d dans
    (None,) + density_thresholds. Si la grille dépasse max_settings, on garde des paires de
    niveaux régulièrement espacées."""
    pairs = [(a, b) for a in range(L) for b in range(a + 1, L)]
    t_ds = (None,) + tuple(float(t) for t in density_thresholds)
    room = max_settings // (len(H2_MARGINS) * len(t_ds))
    if len(pairs) > room:
        pairs = [pairs[i] for i in np.linspace(0, len(pairs) - 1, room).round().astype(int)]
    return [(t_m, t_d, a, b) for t_m in H2_MARGINS for t_d in t_ds for a, b in pairs]


def random_actions(assembly: Assembly, L: int, count: int = N_RANDOM) -> list[tuple]:
    """Tirages uniformes reproductibles (graine dérivée de celle de l'assemblage)."""
    rng = np.random.default_rng([assembly.seed % 2**32, 77])
    return [tuple(int(v) for v in row) for row in rng.integers(L, size=(count, len(assembly.plates)))]
