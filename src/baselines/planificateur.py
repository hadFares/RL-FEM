"""Planificateur « honnête » : recherche plaque par plaque sans solution fine.

Même squelette que l'oracle (src/baselines/oracle.py) : on change le niveau d'une seule plaque à la fois.
Mais l'oracle juge chaque voisin avec la vraie récompense, qui demande la référence tout au
niveau 0 ; ici, la référence n'est jamais calculée. On juge un pas par ce qu'il change :

  - départ : tout au même niveau, par défaut le dernier (un nœud) ; variante : 8 mm (niveau 3
    de config/v3.json), fixée à l'avance et non choisie sur le jeu de test ;
  - un pas : une plaque monte d'un cran (niveau l -> l - 1), jamais l'inverse ;
  - plaques candidates : celles qui portent un composant et leurs voisines directes ;
  - gain du pas a -> c (c = a avec la plaque i raffinée d'un cran) :

        gain = beta Err^ + gamma Seuil^ - alpha (Tps^(c) - Tps^(a))

        Err^   = (1/n) Σ_plaques moyenne sur les nœuds de c de |T_c - T_a|, divisée par
                 l'échauffement max (T - T_inf) des solutions calculées jusqu'ici ;
        Seuil^ = (1/m) Σ_composants |S_j(M_j^c) - S_j(M_j^a)|, même S_j que la récompense
                 (env.danger, delta et tau de la configuration) ;
        Tps^   = (N / N_f^)^(3/2), N_f^ estimé par la géométrie (estimate_fine_nodes) ;

    T_a est interpolé sur les nœuds de c (le plus fin des deux maillages), M_j est le maximum
    sur les nœuds de c situés dans le rectangle du composant ;
  - on fait le pas au plus grand gain s'il est positif ; arrêt quand plus aucun gain n'est
    positif, quand toutes les candidates sont au niveau 0, ou quand le budget de résolutions est
    épuisé (on prend alors le meilleur pas déjà évalué s'il est positif).

Les candidates d'un pas sont évaluées par marge croissante au seuil (composants de la plaque et
de ses voisines), pour qu'un budget coupé en cours de pas garde les plaques les plus à risque.

Coût d'une recherche : toutes les résolutions demandées (une par action distincte), avec leur
temps réel (maillage Gmsh + assemblage + résolution), plus le temps des estimations.
"""

import time
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

from problem import env
from problem.assembly import Assembly
from learning.graph import adjacency
from problem.mesh import level_names, level_sizes

BUDGETS = (5, 10, 20, 40)
MAX_RESOLUTIONS = 400   # garde-fou du mode sans budget


def estimate_fine_nodes(assembly: Assembly, h0: float) -> float:
    """Nœuds du maillage tout au niveau 0, estimés sans mailler : 2A/(√3 h²) + P/(2h).

    Triangles à peu près équilatéraux de côté h à l'intérieur, nœuds tous les h sur les bords
    (chaque bord est partagé ou non : moitié du périmètre en moyenne). Écart mesuré < 1 % sur
    les graines de test 600000 à 600004."""
    area = sum(p.width * p.height for p in assembly.plates)
    perimeter = sum(2 * (p.width + p.height) for p in assembly.plates)
    return 2 / np.sqrt(3) * area / h0**2 + perimeter / (2 * h0)


def candidate_plates(assembly: Assembly) -> list[int]:
    """Plaques qui portent un composant, et leurs voisines directes (contact non nul)."""
    carriers = {c.plate for c in assembly.components}
    A = adjacency(assembly)
    near = {int(j) for i in carriers for j in np.flatnonzero(A[i] > 0)}
    return sorted(carriers | near)


@dataclass
class Solved:
    """Une résolution : champ, nœuds par plaque et par composant, durée."""

    action: tuple
    sol: env.Solution
    piece_nodes: list
    comp_nodes: list
    seconds: float

    @property
    def N(self) -> int:
        return len(self.sol.nodes)


def solve(assembly: Assembly, action: tuple, sizes, cache: dict | None = None) -> Solved:
    """Résout `action` (ou la relit dans `cache`, partagé entre plusieurs recherches du même
    assemblage : la durée gardée est celle de la première résolution)."""
    if cache is not None and action in cache:
        return cache[action]
    t = time.perf_counter()
    sol = env.solve_levels(assembly, action, sizes)
    seconds = time.perf_counter() - t
    s = Solved(action, sol, sol.piece_nodes, [env.nodes_in_rect(sol.nodes, c.rect) for c in assembly.components],
               seconds)
    if cache is not None:
        cache[action] = s
    return s


def compare(assembly: Assembly, base: Solved, cand: Solved) -> tuple[float, np.ndarray, np.ndarray]:
    """(Err^ en K, M^a, M^c) : écart moyen par plaque entre les deux champs sur les nœuds de
    `cand`, et maxima des composants des deux champs sur ces mêmes nœuds."""
    target = SimpleNamespace(nodes=cand.sol.nodes, piece_nodes=cand.piece_nodes)
    Ta = env.interpolate_on(base.sol, target)
    Tc = cand.sol.T
    err_K = float(np.mean([np.abs(Tc[idx] - Ta[idx]).mean() for idx in cand.piece_nodes]))
    Mc = env.component_maxima(assembly, cand.sol, cand.comp_nodes, Tc)
    Ma = env.component_maxima(assembly, base.sol, cand.comp_nodes, Ta)
    return err_K, Ma, Mc


def own_maxima(assembly: Assembly, s: Solved) -> np.ndarray:
    """M_j de la solution sur ses propres nœuds (pour ordonner les candidates)."""
    return env.component_maxima(assembly, s.sol, s.comp_nodes, s.sol.T)


def priority(assembly: Assembly, plates, M: np.ndarray, A: np.ndarray) -> list[int]:
    """Plaques triées par marge croissante min (T_crit,j - M_j) sur les composants de la plaque
    et de ses voisines ; à marge égale, par indice."""
    margin = np.full(len(assembly.plates), np.inf)
    for c, m in zip(assembly.components, M):
        for i in [c.plate, *np.flatnonzero(A[c.plate] > 0)]:
            margin[i] = min(margin[i], c.T_crit - m)
    return sorted(plates, key=lambda i: (margin[i], i))


@dataclass
class Step:
    """Un pas retenu : action atteinte et estimations qui l'ont fait choisir."""

    action: tuple
    gain: float | None = None
    err_est: float | None = None      # Err^ (relatif)
    seuil_est: float | None = None
    dtps_est: float | None = None


@dataclass
class PlanResult:
    action: tuple
    steps: list[Step]
    resolutions: dict = field(default_factory=dict)   # action -> (N, secondes), dans l'ordre
    stop: str = ""            # "gain", "budget" ou "fin"
    estimate_seconds: float = 0.0
    N_f_est: float = 0.0

    @property
    def seconds(self) -> float:
        """Temps réel de la recherche : résolutions + estimations."""
        return sum(s for _, s in self.resolutions.values()) + self.estimate_seconds

    @property
    def n_resolutions(self) -> int:
        return len(self.resolutions)


def start_level(cfg: dict, name: str) -> int:
    """Niveau de départ désigné par son nom (« un nœud », « 8 mm », voir mesh.level_names)."""
    names = level_names(level_sizes(cfg))
    if name not in names:
        raise ValueError(f"départ {name!r} inconnu : {names}")
    return names.index(name)


def plan(assembly: Assembly, cfg: dict, budget: int | None = None, cache: dict | None = None,
         start: int | None = None) -> PlanResult:
    """Recherche honnête sur `assembly` ; budget = nombre maximal de résolutions (None : sans
    budget, borné par MAX_RESOLUTIONS) ; start = niveau de départ de toutes les plaques (None :
    le dernier, un nœud)."""
    sizes = level_sizes(cfg)
    rc = cfg["recompense"]
    L, n = len(sizes), len(assembly.plates)
    limit = MAX_RESOLUTIONS if budget is None else int(budget)
    if limit < 1:
        raise ValueError("budget d'au moins une résolution")
    N_f = estimate_fine_nodes(assembly, sizes[0])
    T_crit = np.array([c.T_crit for c in assembly.components])
    A = adjacency(assembly)
    plates = candidate_plates(assembly)
    out = PlanResult(action=(), steps=[], N_f_est=N_f)

    def get(action) -> Solved:
        s = solve(assembly, action, sizes, cache)
        out.resolutions.setdefault(action, (s.N, s.seconds))
        return s

    tps = lambda N: (N / N_f) ** rc["exposant_tps"]  # noqa: E731
    S = lambda M: env.danger(M, T_crit, rc["delta_K"], rc["tau_K"])  # noqa: E731

    start = L - 1 if start is None else int(start)
    if not 0 <= start < L:
        raise ValueError(f"niveau de départ {start} hors de [0, {L})")
    a = tuple([start] * n)
    base = get(a)
    hottest = float(base.sol.T.max())
    out.steps.append(Step(a))

    while True:
        t = time.perf_counter()
        order = [i for i in priority(assembly, plates, own_maxima(assembly, base), A) if a[i] > 0]
        out.estimate_seconds += time.perf_counter() - t
        if not order:
            out.stop = "fin"
            break
        best, cut = None, False
        for i in order:
            c = a[:i] + (a[i] - 1,) + a[i + 1:]
            if c not in out.resolutions and len(out.resolutions) >= limit:
                cut = True
                break
            cand = get(c)
            t = time.perf_counter()
            hottest = max(hottest, float(cand.sol.T.max()))
            err_K, Ma, Mc = compare(assembly, base, cand)
            err = err_K / max(hottest - assembly.T_inf, 1e-12)
            seuil = float(np.abs(S(Mc) - S(Ma)).mean()) if len(T_crit) else 0.0
            dtps = tps(cand.N) - tps(base.N)
            gain = rc["beta"] * err + rc["gamma"] * seuil - rc["alpha"] * dtps
            out.estimate_seconds += time.perf_counter() - t
            if best is None or gain > best[0]:
                best = (gain, cand, err, seuil, dtps)
        if best is None or best[0] <= 0:
            out.stop = "budget" if cut else "gain"
            break
        gain, base, err, seuil, dtps = best
        a = base.action
        out.steps.append(Step(a, gain, err, seuil, dtps))
        if cut:
            out.stop = "budget"
            break
    out.action = a
    return out
