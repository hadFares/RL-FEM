"""Équation de la chaleur stationnaire sur un assemblage de plaques minces (v3).

Modèle (plaque mince : la température ne varie pas dans l'épaisseur) :
sur chaque plaque i, de conductivité k_i et d'épaisseur e_i,

    -div(k_i e_i grad T) + 2 h(s) (T - T_inf) = q            dans la plaque i

  - k_i e_i grad T : flux conduit dans le plan, par unité de longueur [W/m]
  - 2 h(s) (T - T_inf) : convection sur les deux faces, h décroissant le long de l'écoulement
    (assembly.Assembly.h) [W/m²]
  - q : puissance surfacique des composants [W/m²], nulle hors des composants

Conditions aux limites :
  - bord extérieur de l'assemblage : convection par la tranche, -k e dT/dn = h(s) e (T - T_inf)
  - interface entre deux plaques (contact parfait) : T continue et flux k e dT/dn continu,
    automatiques avec un maillage conforme (nœuds partagés) et la forme faible ci-dessous.

Forme faible : trouver T dans H¹ tel que, pour toute fonction test v,

    ∫ k e ∇T·∇v + ∫ 2h T v + ∮_ext h e T v  =  ∫ (q + 2h T_inf) v + ∮_ext h e T_inf v

h est évalué aux points de quadrature (w.x), sur les faces comme sur la tranche : la physique
ne dépend pas du maillage. Les composants ne sont pas inscrits dans la géométrie : q est
constant par triangle et vaut, pour le triangle t,

    q_t = Σ_j P_j aire(t ∩ composant j) / (aire(composant j) aire(t))

La puissance injectée est donc exactement Σ_j P_j pour tout maillage ; un maillage grossier
étale la source, et c'est l'erreur qu'on veut mesurer.

Unités : le générateur travaille en millimètres (LENGTH_UNIT) ; on convertit en mètres pour que
k, h et q restent en unités SI.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from skfem import Basis, BilinearForm, ElementTriP0, ElementTriP1, FacetBasis, LinearForm, MeshTri
from skfem.helpers import dot, grad

from problem.assembly import LENGTH_UNIT, Assembly
from problem.mesh import Mesh


@dataclass
class HeatProblem:
    """Système linéaire A T = b de l'équation de la chaleur discrétisée en P1.

    T[j] est la température au nœud j de `basis.mesh` (même ordre que mesh.nodes).
    """

    basis: Basis            # base P1 sur tout l'assemblage
    edge_basis: FacetBasis  # base P1 sur le bord extérieur (convection par la tranche)
    fields: dict[str, np.ndarray]  # ke, e, q par triangle (SI), voir piece_fields
    A: csr_matrix
    b: np.ndarray


# Intersection triangle-rectangle (pour répartir la puissance des composants)
def _clip(poly: np.ndarray, axis: int, bound: float, sign: float) -> np.ndarray:
    """Coupe des polygones (M, V, 2) par le demi-plan sign * (x[axis] - bound) >= 0.

    Sutherland-Hodgman à taille fixe : chaque arête (P, Q) produit deux sommets, le point où
    elle traverse le bord (si elle le traverse) puis Q (s'il est dedans). Un sommet absent est
    remplacé par le dernier sommet présent : cela ne crée que des sommets répétés, sans effet
    sur l'aire. Renvoie (M, 2V, 2).
    """
    Q = np.roll(poly, -1, axis=1)
    dP = sign * (poly[..., axis] - bound)
    dQ = sign * (Q[..., axis] - bound)
    cross = (dP >= 0) != (dQ >= 0)
    t = np.where(cross, dP / np.where(cross, dP - dQ, 1.0), 0.0)
    crossing = poly + t[..., None] * (Q - poly)
    out = np.stack([crossing, Q], axis=2).reshape(len(poly), -1, 2)
    valid = np.stack([cross, dQ >= 0], axis=2).reshape(len(poly), -1)
    idx = np.maximum.accumulate(np.where(valid, np.arange(valid.shape[1]), -1), axis=1)
    idx = np.where(idx < 0, idx[:, -1:], idx)      # sommets de tête : le dernier présent (cyclique)
    empty = idx[:, -1] < 0                         # polygone entièrement dehors
    res = out[np.arange(len(poly))[:, None], np.maximum(idx, 0)]
    res[empty] = 0.0
    return res


def polygon_area(poly: np.ndarray) -> np.ndarray:
    """Aire de polygones (M, V, 2) (formule du lacet, sommets répétés permis)."""
    x, y = poly[..., 0], poly[..., 1]
    return 0.5 * np.abs((x * np.roll(y, -1, axis=1) - np.roll(x, -1, axis=1) * y).sum(axis=1))


def triangle_rect_overlap(tri: np.ndarray, rect) -> np.ndarray:
    """Aire de l'intersection de chaque triangle (M, 3, 2) avec le rectangle (x, y, w, h)."""
    x, y, w, h = rect
    poly = np.asarray(tri, dtype=float)
    for axis, bound, sign in ((0, x, 1.0), (0, x + w, -1.0), (1, y, 1.0), (1, y + h, -1.0)):
        poly = _clip(poly, axis, bound, sign)
    return polygon_area(poly)


def source_density(assembly: Assembly, mesh: Mesh) -> np.ndarray:
    """q par triangle [W/m²], au prorata de l'aire de chaque triangle dans chaque composant."""
    tri = mesh.nodes[mesh.triangles]                        # (M, 3, 2) [mm]
    area = polygon_area(tri)
    lo, hi = tri.min(axis=1), tri.max(axis=1)
    q = np.zeros(len(tri))
    for c in assembly.components:
        x, y, w, h = c.rect
        cand = np.flatnonzero((mesh.piece == c.plate) & (lo[:, 0] < x + w) & (hi[:, 0] > x)
                              & (lo[:, 1] < y + h) & (hi[:, 1] > y))
        q[cand] += c.power / c.area_m2 * triangle_rect_overlap(tri[cand], c.rect) / area[cand]
    return q


# Formes : h(s) aux points de quadrature w.x [m] ; ke, e, q constants par triangle
def _h(w):
    s = (w.x[0] - w.x0) * w.dx + (w.x[1] - w.y0) * w.dy
    return w.h0 / np.sqrt(1.0 + np.maximum(s, 0.0) / w.s0)


@BilinearForm
def _surface_lhs(u, v, w):
    return w.ke * dot(grad(u), grad(v)) + 2.0 * _h(w) * u * v


@LinearForm
def _surface_rhs(v, w):
    return (w.q + 2.0 * _h(w) * w.T_inf) * v


@BilinearForm
def _edge_lhs(u, v, w):
    return _h(w) * w.e * u * v


@LinearForm
def _edge_rhs(v, w):
    return _h(w) * w.e * w.T_inf * v


def flow_params(assembly: Assembly) -> dict[str, float]:
    """Paramètres de h(s) pour les formes, en mètres."""
    dx, dy = assembly.flow_direction
    return {"h0": assembly.h0, "s0": assembly.s0 * LENGTH_UNIT, "x0": assembly.x0[0] * LENGTH_UNIT,
            "y0": assembly.x0[1] * LENGTH_UNIT, "dx": dx, "dy": dy}


def to_skfem(mesh: Mesh) -> MeshTri:
    """Convertit le maillage Gmsh en MeshTri scikit-fem, en mètres."""
    return MeshTri(mesh.nodes.T * LENGTH_UNIT, mesh.triangles.T)


def piece_fields(assembly: Assembly, mesh: Mesh) -> dict[str, np.ndarray]:
    """Propriétés physiques de chaque triangle (SI) : ke et e de sa plaque, q des composants."""
    k = np.array([p.k for p in assembly.plates])
    e = np.array([p.e for p in assembly.plates]) * LENGTH_UNIT
    return {"ke": (k * e)[mesh.piece], "e": e[mesh.piece], "q": source_density(assembly, mesh)}


def assemble_heat(assembly: Assembly, mesh: Mesh) -> HeatProblem:
    """Assemble la matrice et le second membre de l'équation de la chaleur."""
    m = to_skfem(mesh)
    fields = piece_fields(assembly, mesh)
    flow = flow_params(assembly)

    basis = Basis(m, ElementTriP1())
    p0 = basis.with_element(ElementTriP0())  # pour évaluer les champs constants par triangle
    surf = {name: p0.interpolate(val) for name, val in fields.items()}
    A = _surface_lhs.assemble(basis, ke=surf["ke"], **flow)
    b = _surface_rhs.assemble(basis, q=surf["q"], T_inf=assembly.T_inf, **flow)

    # Bord extérieur = arêtes portées par un seul triangle (les interfaces en ont deux)
    edge_basis = FacetBasis(m, ElementTriP1(), facets=m.boundary_facets())
    e_edge = edge_basis.with_element(ElementTriP0()).interpolate(fields["e"])
    A = A + _edge_lhs.assemble(edge_basis, e=e_edge, **flow)
    b = b + _edge_rhs.assemble(edge_basis, e=e_edge, T_inf=assembly.T_inf, **flow)

    return HeatProblem(basis=basis, edge_basis=edge_basis, fields=fields, A=A.tocsr(), b=b)


def heat_balance(assembly: Assembly, problem: HeatProblem, T: np.ndarray) -> dict[str, float]:
    """Bilan d'énergie [W] : puissance injectée, pertes par les faces et par la tranche.

    En régime stationnaire, injected = faces + edges. Pour la solution éléments finis,
    l'égalité est exacte (à l'erreur d'arrondi près), car v = 1 est une fonction test P1 et
    les pertes sont intégrées avec le même h aux mêmes points de quadrature que la matrice.
    """
    fields, flow = problem.fields, flow_params(assembly)
    ones = np.ones(problem.basis.N)
    q = problem.basis.with_element(ElementTriP0()).interpolate(fields["q"])
    injected = LinearForm(lambda v, w: w.q * v).assemble(problem.basis, q=q) @ ones

    dT = problem.basis.interpolate(T - assembly.T_inf)
    faces = LinearForm(lambda v, w: 2.0 * _h(w) * w.dT * v).assemble(problem.basis, dT=dT, **flow) @ ones

    eb = problem.edge_basis
    e_edge = eb.with_element(ElementTriP0()).interpolate(fields["e"])
    dT_edge = eb.interpolate(T - assembly.T_inf)
    edges = LinearForm(lambda v, w: _h(w) * w.e * w.dT * v).assemble(eb, e=e_edge, dT=dT_edge, **flow) @ ones

    return {"injected": float(injected), "faces": float(faces), "edges": float(edges)}


# Affichage
def plot_temperature(assembly: Assembly, mesh: Mesh, T: np.ndarray, ax=None, relative: bool = True,
                     show_mesh: bool = False, vmax: float | None = None, maxima=None):
    """Trace le champ de température sur l'assemblage, avec les plaques et les composants.

    relative  : si vrai, affiche T - T_inf (l'échauffement) ; sinon T. Tout est en °C.
    show_mesh : superpose les arêtes du maillage.
    vmax      : borne haute de l'échelle de couleurs (pour comparer deux tracés à la même échelle).
    maxima    : température retenue pour chaque composant (M_j) ; un composant au-dessus de son
                T_crit est encadré en rouge, les autres en cyan.
    """
    from matplotlib.patches import Rectangle
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots()
    values = T - assembly.T_inf if relative else T
    x, y = mesh.nodes[:, 0], mesh.nodes[:, 1]
    tpc = ax.tripcolor(x, y, mesh.triangles, values, shading="gouraud", cmap="inferno",
                       vmin=0.0 if relative else None, vmax=vmax)
    if show_mesh:
        ax.triplot(x, y, mesh.triangles, color="white", linewidth=0.15, alpha=0.5)
    for p in assembly.plates:
        ax.add_patch(Rectangle((p.x, p.y), p.width, p.height, fill=False, edgecolor="white", linewidth=0.8))
    for j, c in enumerate(assembly.components):
        hot = maxima is not None and maxima[j] > c.T_crit
        ax.add_patch(Rectangle((c.x, c.y), c.width, c.height, fill=False,
                               edgecolor="red" if hot else "cyan", linewidth=1.5 if hot else 0.8))
    ax.figure.colorbar(tpc, ax=ax, label=f"T - T_inf [K]  (T_inf = {assembly.T_inf:.1f} °C)" if relative else "T [°C]")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_aspect("equal")
    return ax
