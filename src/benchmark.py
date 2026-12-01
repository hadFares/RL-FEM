"""Comparaison des choix de maillage : temps de calcul, erreur, coût mémoire.

Pour chaque assemblage tiré et chaque choix (un niveau par plaque) :
  1. on maille avec `build_mesh` ;
  2. on résout la chaleur stationnaire en P1 (scikit-fem) ;
  3. on compare la température max de chaque plaque à la référence (tout fin).

Équation sur chaque plaque (convection sur les deux faces, bords latéraux isolés) :
    -div(k e grad T) + 2 h (T - T_inf) = q
Forme faible : ∫ k e ∇T·∇v + ∫ 2h T v = ∫ (q + 2h T_inf) v

Niveau "un nœud" : tous les nœuds de la plaque sont contraints à une même
température (T = P t, système réduit Pᵀ A P). Les nœuds d'interface étant
partagés, deux plaques "un nœud" en contact finissent à la même température.

Lancer depuis la racine du projet :  uv run python src/benchmark.py
"""

import csv
import time
import tracemalloc
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from skfem import Basis, ElementTriP1, MeshTri
from skfem.models.poisson import laplace, mass, unit_load

from assembly import Assembly
from generator import contact_length, generate_assembly
from mesh import COARSE as GROSSIER, FINE as FIN, ONE_NODE as UN_NOEUD, Mesh, build_mesh


# Solveur
def solve_heat(assembly: Assembly, mesh: Mesh, levels: list[int]) -> tuple[np.ndarray, int, int]:
    """Résout l'équation de la chaleur stationnaire sur tout l'assemblage.

    Éléments finis P1 sur les triangles du maillage. Pour chaque plaque i, on
    ajoute sa contribution au système global A T = b :
        A += k_i e_i * (matrice de rigidité de la plaque)
           + 2 h     * (matrice de masse de la plaque)
        b += (q_i + 2 h T_inf) * (intégrale des fonctions de base sur la plaque)
    Le facteur 2 vient de la convection sur les deux faces de la plaque.
    Les bords des plaques ne sont pas refroidis (condition naturelle : isolés).

    Les plaques au niveau UN_NOEUD sont ensuite réduites à une seule inconnue
    (voir `_reduction`) : on résout Pᵀ A P t = Pᵀ b, puis T = P t.

    Paramètres
    ----------
    assembly : l'assemblage (propriétés des plaques, h, T_inf).
    mesh     : le maillage produit par `build_mesh` avec les mêmes `levels`.
    levels   : niveau de chaque plaque (FIN, GROSSIER ou UN_NOEUD).

    Renvoie
    -------
    tmax : (n_plaques,) température maximale de chaque plaque.
    ndof : nombre d'inconnues du système effectivement résolu.
    nnz  : nombre de coefficients non nuls de la matrice résolue.
    """
    # Maillage au format scikit-fem : coordonnées (2, N) et triangles (3, M)
    m = MeshTri(np.ascontiguousarray(mesh.nodes.T), np.ascontiguousarray(mesh.triangles.T))
    n_nodes = mesh.nodes.shape[0]

    # Assemblage plaque par plaque (chaque plaque a ses propres k, e, q)
    A = sp.csr_matrix((n_nodes, n_nodes))
    b = np.zeros(n_nodes)
    for i, p in enumerate(assembly.plates):
        # Base restreinte aux triangles de la plaque i (matrices de taille globale)
        basis = Basis(m, ElementTriP1(), elements=np.flatnonzero(mesh.piece == i))
        A = A + p.k * p.e * laplace.assemble(basis) + 2 * assembly.h * mass.assemble(basis)
        b += (p.q + 2 * assembly.h * assembly.T_inf) * unit_load.assemble(basis)

    # Réduction des plaques "un nœud", puis résolution du système réduit
    P = _reduction(mesh, levels)
    A_r = (P.T @ A @ P).tocsc()
    T = P @ spsolve(A_r, P.T @ b)  # retour à une température par nœud

    # Température max de chaque plaque = max sur ses nœuds
    tmax = np.array([T[np.unique(mesh.triangles[mesh.piece == i])].max()
                     for i in range(len(assembly.plates))])
    return tmax, A_r.shape[0], A_r.nnz


def _reduction(mesh: Mesh, levels: list[int]) -> sp.csr_matrix:
    """Construit la matrice de réduction P qui passe des inconnues aux nœuds.

    P a une ligne par nœud du maillage et une colonne par inconnue, avec un
    seul 1 par ligne : T_nœuds = P @ t_inconnues.

    - Un nœud qui n'appartient à aucune plaque UN_NOEUD garde sa propre inconnue.
    - Tous les nœuds d'une plaque UN_NOEUD partagent une même inconnue
      (température uniforme sur la plaque).
    - Si deux plaques UN_NOEUD se touchent, elles partagent des nœuds
      d'interface : elles sont alors fusionnées en une seule inconnue.

    Les groupes sont trouvés comme composantes connexes d'un graphe biparti
    nœuds <-> plaques UN_NOEUD (une arête quand le nœud appartient à la plaque).

    Paramètres
    ----------
    mesh   : le maillage.
    levels : niveau de chaque plaque.

    Renvoie
    -------
    P : matrice creuse (n_nœuds, n_inconnues). L'identité s'il n'y a aucune
        plaque UN_NOEUD.
    """
    n_nodes = mesh.nodes.shape[0]
    lumped = [i for i, lv in enumerate(levels) if lv == UN_NOEUD]
    if not lumped:  # rien à réduire
        return sp.identity(n_nodes, format="csr")

    # Graphe : sommets 0..n_nodes-1 = nœuds, sommets n_nodes+j = j-ième plaque UN_NOEUD
    rows, cols = [], []
    for j, i in enumerate(lumped):
        nodes = np.unique(mesh.triangles[mesh.piece == i])  # nœuds de la plaque i
        rows.append(nodes)
        cols.append(np.full(len(nodes), n_nodes + j))       # reliés au sommet de la plaque
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    size = n_nodes + len(lumped)
    G = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(size, size))

    # Composantes connexes = groupes de nœuds à température commune
    _, comp = connected_components(G, directed=False)

    # Renumérote les composantes des nœuds en 0, 1, 2... : ce sont les inconnues
    _, dof = np.unique(comp[:n_nodes], return_inverse=True)
    return sp.csr_matrix((np.ones(n_nodes), (np.arange(n_nodes), dof)), shape=(n_nodes, dof.max() + 1))


# Choix de maillage : assemblage -> un niveau par plaque
def heuristic(assembly: Assembly) -> list[int]:
    """Choix de maillage heuristique, écrit à la main (base de comparaison pour le RL).

    Règles, appliquées dans cet ordre pour chaque plaque :
      1. la plaque source (q > 0) et les plaques qui la touchent -> FIN
         (c'est là que la chaleur entre et que les gradients sont forts) ;
      2. les autres plaques bonnes conductrices (k >= 50)       -> UN_NOEUD
         (température quasi uniforme loin de la source) ;
      3. toutes les autres plaques                              -> GROSSIER.

    Paramètres
    ----------
    assembly : l'assemblage à mailler.

    Renvoie
    -------
    levels : niveau choisi pour chaque plaque, dans l'ordre de `assembly.plates`.
    """
    rects = [(p.x, p.y, p.width, p.height) for p in assembly.plates]
    src = next(i for i, p in enumerate(assembly.plates) if p.q > 0)  # indice de la source
    levels = []
    for i, p in enumerate(assembly.plates):
        c = contact_length(rects[i], rects[src])  # None si pas de contact avec la source
        if i == src or (c is not None and c > 0):
            levels.append(FIN)        # règle 1 : source ou voisine de la source
        elif p.k >= 50:
            levels.append(UN_NOEUD)   # règle 2 : bon conducteur
        else:
            levels.append(GROSSIER)   # règle 3 : le reste
    return levels


# Tous les choix de maillage comparés : nom -> fonction (assemblage, rng) -> niveaux.
# "tout fin" doit rester en premier : `benchmark` s'en sert comme référence.
POLICIES = {
    "tout fin": lambda a, rng: [FIN] * len(a.plates),
    "tout grossier": lambda a, rng: [GROSSIER] * len(a.plates),
    "tout un nœud": lambda a, rng: [UN_NOEUD] * len(a.plates),
    "aléatoire": lambda a, rng: rng.integers(3, size=len(a.plates)).tolist(),
    "heuristique": lambda a, rng: heuristic(a),
}


# Mesure
def run(assembly: Assembly, levels: list[int]) -> dict:
    """Maille et résout un assemblage pour un choix de niveaux, en mesurant le coût.

    Le temps de maillage (Gmsh) et le temps de résolution (assemblage + solveur)
    sont mesurés séparément. Le pic mémoire est mesuré par `tracemalloc`
    pendant la résolution seulement : il ne voit que les allocations Python et
    numpy, pas celles de Gmsh ni de la factorisation creuse (code C).

    Paramètres
    ----------
    assembly : l'assemblage.
    levels   : niveau de chaque plaque.

    Renvoie
    -------
    Un dictionnaire avec :
      tmax    : (n_plaques,) température max de chaque plaque ;
      t_mesh  : temps de maillage [s] ;
      t_solve : temps de résolution [s] ;
      ndof    : nombre d'inconnues ;
      nnz     : nombre de non-zéros de la matrice ;
      peak_mb : pic mémoire Python pendant la résolution [Mo].
    """
    t0 = time.perf_counter()
    mesh = build_mesh(assembly, levels)
    t1 = time.perf_counter()

    tracemalloc.start()  # suivi mémoire limité à la résolution
    tmax, ndof, nnz = solve_heat(assembly, mesh, levels)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    t2 = time.perf_counter()

    return dict(tmax=tmax, t_mesh=t1 - t0, t_solve=t2 - t1, ndof=ndof, nnz=nnz, peak_mb=peak / 1e6)


# Colonnes du CSV détaillé ; METRICS = celles qu'on moyenne dans le résumé
COLUMNS = ["seed", "politique", "n_plaques", "niveaux", "t_maillage_s", "t_solveur_s", "inconnues",
           "non_zeros", "pic_memoire_mo", "err_tmax_c", "err_relative", "decisions_fausses"]
METRICS = COLUMNS[4:]


def benchmark(seeds, n_range=(8, 10)) -> list[dict]:
    """Évalue tous les choix de maillage de `POLICIES` sur plusieurs assemblages.

    Pour chaque graine, on génère un assemblage, puis on applique chaque
    choix de maillage. Le premier ("tout fin") sert de référence pour les erreurs :
      - err_tmax_c        : plus grand écart |Tmax - Tmax_ref| sur les plaques ;
      - err_relative      : err_tmax_c / (max(Tmax_ref) - T_inf),
                            c.-à-d. rapportée à l'échauffement maximal ;
      - decisions_fausses : nombre de plaques dont le verdict "Tmax > T_crit"
                            diffère de celui de la référence.

    Paramètres
    ----------
    seeds   : graines des assemblages (ex. range(10)). Même graine = même assemblage.
    n_range : (n_min, n_max), bornes du nombre de plaques par assemblage.

    Renvoie
    -------
    rows : une ligne (dict) par couple (assemblage, choix de maillage), avec les
           clés de `COLUMNS`. Prêt à être écrit par `write_csv`.
    """
    rows = []
    for seed in seeds:
        assembly = generate_assembly(n_range, seed)
        rng = np.random.default_rng(seed)  # pour le choix aléatoire, reproductible
        ref = None
        for name, policy in POLICIES.items():
            levels = policy(assembly, rng)
            r = run(assembly, levels)
            if ref is None:  # premier passage = "tout fin" = référence
                ref = r["tmax"]
            err = np.abs(r["tmax"] - ref).max()  # pire plaque
            rows.append({
                "seed": seed,
                "politique": name,
                "n_plaques": len(levels),
                "niveaux": "".join("FG1"[lv] for lv in levels),  # F = fin, G = grossier, 1 = un nœud
                "t_maillage_s": r["t_mesh"],
                "t_solveur_s": r["t_solve"],
                "inconnues": r["ndof"],
                "non_zeros": r["nnz"],
                "pic_memoire_mo": r["peak_mb"],
                "err_tmax_c": err,
                "err_relative": err / (ref.max() - assembly.T_inf),
                # verdicts "dépasse T_crit ?" différents de la référence
                "decisions_fausses": int(np.sum((r["tmax"] > assembly.T_crit) != (ref > assembly.T_crit))),
            })
        print(f"assemblage {seed} terminé")
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    """Calcule la moyenne de chaque métrique par choix de maillage.

    Paramètres
    ----------
    rows : lignes produites par `benchmark`.

    Renvoie
    -------
    summary : une ligne par choix de maillage, avec "politique", "n_assemblages"
              (nombre de lignes moyennées) et la moyenne de chaque colonne
              de `METRICS`.
    """
    summary = []
    for name in POLICIES:
        rs = [r for r in rows if r["politique"] == name]  # lignes de ce choix de maillage
        summary.append({"politique": name, "n_assemblages": len(rs),
                        **{m: float(np.mean([r[m] for r in rs])) for m in METRICS}})
    return summary


def write_csv(rows: list[dict], path: Path) -> None:
    """Écrit une liste de dictionnaires dans un fichier CSV (UTF-8).

    Les noms de colonnes sont les clés de la première ligne. Le dossier
    parent est créé s'il n'existe pas ; un fichier existant est écrasé.

    Paramètres
    ----------
    rows : lignes à écrire (toutes avec les mêmes clés).
    path : chemin du fichier CSV.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# Programme principal : 10 assemblages, résultats dans results/
if __name__ == "__main__":
    rows = benchmark(seeds=range(10))
    out = Path("results")
    write_csv(rows, out / "benchmark.csv")                   # détail
    write_csv(summarize(rows), out / "benchmark_resume.csv")  # moyennes par choix de maillage
    print(f"Résultats écrits dans {out / 'benchmark.csv'} et {out / 'benchmark_resume.csv'}")
