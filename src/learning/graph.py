"""Graphe de contact d'un assemblage v3 : (A, X) pour la politique GNN.

A[i, j] = longueur du contact entre les plaques i et j [mm], 0 sans contact, diagonale nulle.
X[i]    = caractéristiques brutes de la plaque i, puis grandeurs globales de l'assemblage copiées
          dans chaque ligne. Aucune ne dépend de la numérotation des plaques ni d'une résolution ;
          la standardisation est faite par la politique (policy.ResGNNPolicy.set_normalization).

Par plaque : géométrie et contacts ; matériau ; composants portés (nombre, puissance totale et
maximale, densité de puissance maximale) ; h moyen sur la plaque et position moyenne dans
l'écoulement ; Biot local avec ce h moyen ; plus petit ΔT_crit de ses composants et indicateur de
danger P_plaque / (2 h̄ aire ΔT_crit,min) (0 sans composant). Globales : n, puissance totale,
nombre de composants, h0, s0.

Unités : longueurs géométriques en cm (= 10 mm) pour des valeurs brutes d'ordre 1 ; grandeurs
physiques (Biot, k e, h) en SI ; densités et indicateur de danger passés en log1p (queues lourdes).
"""

from collections import deque

import numpy as np

from problem.assembly import LENGTH_UNIT, Assembly
from problem.generator import contact_length

CM = 10.0  # mm
H_GRID = 8  # points par côté pour la moyenne de h sur une plaque

FEATURES = [
    # propres à la plaque
    "largeur_cm", "hauteur_cm", "aire_cm2", "perimetre_cm", "bord_libre_cm",
    "degre", "contact_total_cm",
    "log_k", "e_mm", "log_ke",
    "n_composants", "puissance_W", "puissance_max_W", "log1p_densite_max",
    "log_h_moyen", "s_moyen_100mm",
    "log_biot",
    "dT_crit_min_K", "log1p_danger",
    # globales, copiées dans chaque ligne
    "n", "puissance_totale_W", "n_composants_total", "log_h0", "s0_mm",
]


def adjacency(assembly: Assembly) -> np.ndarray:
    """Matrice d'adjacence pondérée par la longueur de contact [mm]."""
    rects = [p.rect for p in assembly.plates]
    n = len(rects)
    A = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            c = contact_length(rects[i], rects[j]) or 0
            A[i, j] = A[j, i] = float(c)
    return A


def diameter(A: np.ndarray) -> int:
    """Plus grande distance (en nombre d'arêtes) entre deux sommets d'un graphe connexe."""
    n = len(A)
    diam = 0
    for s in range(n):
        dist = {s: 0}
        queue = deque([s])
        while queue:
            u = queue.popleft()
            for v in np.flatnonzero(A[u] > 0):
                if v not in dist:
                    dist[v] = dist[u] + 1
                    queue.append(v)
        if len(dist) != n:
            raise ValueError("graphe de contact non connexe")
        diam = max(diam, max(dist.values()))
    return diam


def mean_h(assembly: Assembly) -> np.ndarray:
    """h moyen sur chaque plaque [W/(m²·K)] (grille de H_GRID x H_GRID points milieux)."""
    t = (np.arange(H_GRID) + 0.5) / H_GRID
    out = []
    for p in assembly.plates:
        x, y = np.meshgrid(p.x + t * p.width, p.y + t * p.height)
        out.append(float(np.mean(assembly.h(x, y))))
    return np.array(out)


def build_graph(assembly: Assembly) -> tuple[np.ndarray, np.ndarray]:
    """(A, X) : adjacence (n, n) et caractéristiques brutes (n, len(FEATURES))."""
    A = adjacency(assembly)
    plates, n = assembly.plates, len(assembly.plates)
    w = np.array([p.width for p in plates], dtype=float)
    ht = np.array([p.height for p in plates], dtype=float)
    k = np.array([p.k for p in plates])
    e = np.array([p.e for p in plates])                       # mm
    area_m2 = w * ht * LENGTH_UNIT**2
    ke = k * e * LENGTH_UNIT                                  # W/K
    perimeter = 2 * (w + ht)
    contact = A.sum(axis=1)

    count, p_tot, p_max, d_max = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    dtc_min = np.full(n, np.inf)
    for c in assembly.components:
        i = c.plate
        count[i] += 1
        p_tot[i] += c.power
        p_max[i] = max(p_max[i], c.power)
        d_max[i] = max(d_max[i], c.power / c.area_m2)
        dtc_min[i] = min(dtc_min[i], c.T_crit - assembly.T_inf)
    has = count > 0
    dtc_min[~has] = 0.0
    h_bar = mean_h(assembly)
    dx, dy = assembly.flow_direction
    s_center = (w / 2 + np.array([p.x for p in plates]) - assembly.x0[0]) * dx \
        + (ht / 2 + np.array([p.y for p in plates]) - assembly.x0[1]) * dy
    danger = np.zeros(n)
    danger[has] = p_tot[has] / (2 * h_bar[has] * area_m2[has] * dtc_min[has])

    own = np.column_stack([
        w / CM, ht / CM, w * ht / CM**2, perimeter / CM, (perimeter - contact) / CM,
        (A > 0).sum(axis=1), contact / CM,
        np.log(k), e, np.log(ke),
        count, p_tot, p_max, np.log1p(d_max),
        np.log(h_bar), s_center / 100.0,
        np.log(2 * h_bar * area_m2 / ke),
        dtc_min, np.log1p(danger),
    ])
    glob = np.array([n, assembly.total_power, len(assembly.components), np.log(assembly.h0), assembly.s0])
    return A, np.hstack([own, np.tile(glob, (n, 1))])
