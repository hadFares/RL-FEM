"""Générateur de géométrie : des plaques rectangulaires accrochées les unes aux autres.

Principe ("croissance par accrochage") :
  1. on tire le nombre de plaques n dans la range demandée ;
  2. on pose une première plaque au hasard dans le carré [0, DOMAIN]² ;
  3. chaque nouvelle plaque est collée contre un côté d'une plaque déjà posée,
     avec un décalage aléatoire ; on la garde si elle est valide (dans le carré,
     sans chevauchement, sans contact trop court) ;
  4. si on n'arrive pas à placer une plaque, on recommence tout l'assemblage.

Un rectangle est un tuple d'entiers (x, y, w, h) : coin bas-gauche, largeur, hauteur.
Coordonnées entières pour que les bords en contact coïncident exactement
(sinon `fragment` de Gmsh ne recolle pas les plaques).

v3 (generate_assembly) : sur cette géométrie, des matériaux tirés dans le catalogue, puis des
composants rectangulaires posés sur des plaques non isolantes, un T_crit par composant et un
écoulement d'air de direction aléatoire (assembly.py). Les plages viennent de la section
"generateur" de la configuration ; tout est déterminé par la graine.
"""

if __name__ in ("__main__", "__mp_main__"):  # lancé directement : rendre src/ importable
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import math
from dataclasses import dataclass, replace

import numpy as np

from problem.assembly import Assembly, Component, Plate, upstream_corner

Rect = tuple[int, int, int, int]  # (x, y, w, h)

# Paramètres de la géométrie (espace normalisé)
DOMAIN = 100          # le système vit dans le carré [0, 100] x [0, 100]
MIN_SIDE = 10         # plus petit côté autorisé pour une plaque
MAX_ASPECT = 4        # rapport longueur / largeur maximal d'une plaque
AREA_FACTOR = 1.5     # aire max d'une plaque = AREA_FACTOR * DOMAIN² / n
MIN_CONTACT = 5       # longueur minimale d'un contact entre deux plaques

MAX_TRIES_PER_PLATE = 100   # essais pour placer une plaque avant d'abandonner
MAX_RESTARTS = 1000         # nombre de redémarrages avant de lever une erreur

@dataclass
class Material:
    """Un matériau du catalogue : k est tiré uniformément dans k_range."""

    name: str
    k_range: tuple[float, float]  # conductivité [W/(m·K)]
    p: float                      # probabilité d'être tiré pour une plaque
    e_range: tuple[float, float] | None = None  # épaisseur propre [mm] (None : E_RANGE)


# Probabilités réglées avec plots/generator_diagnostic.py (voir docs/reglage_generateur.md) :
# isolants 12 %, conducteurs moyens 46 %, très bons conducteurs 42 %.
MATERIALS = [
    # Isolants : la chaleur s'y éteint en quelques mm
    Material("ABS", (0.17, 0.21), 0.03),
    Material("polycarbonate", (0.19, 0.22), 0.03),
    Material("nylon PA6", (0.24, 0.30), 0.02),
    Material("PEEK", (0.25, 0.29), 0.01),
    Material("FR-4 nu", (0.25, 0.35), 0.03, e_range=(0.8, 2.4)),
    # Conducteurs moyens : la chaleur porte sur quelques cm (gradients dans la plaque)
    Material("PCB cuivré", (15.0, 30.0), 0.20, e_range=(0.8, 2.4)),  # k dans le plan
    Material("acier inox", (14.0, 17.0), 0.14),
    Material("acier carbone", (43.0, 54.0), 0.12),
    # Très bons conducteurs : plaque presque uniforme, transporte la chaleur loin
    Material("laiton", (105.0, 125.0), 0.08),
    Material("alliage alu", (130.0, 170.0), 0.22),
    Material("aluminium pur", (220.0, 237.0), 0.05),
    Material("cuivre", (380.0, 400.0), 0.07),
]
assert abs(sum(m.p for m in MATERIALS) - 1.0) < 1e-9

INSULATOR_K = 1.0  # sous ce k [W/(m·K)], un matériau est un isolant ; il ne porte jamais de composant

E_RANGE = (1.0, 5.0)          # épaisseur par défaut [mm]
MAX_TRIES_COMPONENT = 1000    # essais pour poser un composant avant d'abandonner


# Tests géométriques entre deux rectangles
def _overlap(a: Rect, b: Rect) -> bool:
    """Vrai si les intérieurs de a et b se chevauchent (se toucher n'est pas chevaucher)."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return ax < bx + bw and bx < ax + aw and ay < by + bh and by < ay + ah


def contact_length(a: Rect, b: Rect) -> int | None:
    """Longueur du bord commun entre a et b (supposés sans chevauchement).

    Renvoie None si a et b ne se touchent pas, 0 s'ils se touchent par un coin,
    et la longueur du segment commun sinon.
    """
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    if ax + aw == bx or bx + bw == ax:          # un bord vertical commun
        length = min(ay + ah, by + bh) - max(ay, by)
    elif ay + ah == by or by + bh == ay:        # un bord horizontal commun
        length = min(ax + aw, bx + bw) - max(ax, bx)
    else:
        return None
    return length if length >= 0 else None


def _is_valid(new: Rect, plates: list[Rect]) -> bool:
    """Vrai si `new` peut être ajouté à l'assemblage `plates`."""
    x, y, w, h = new
    if x < 0 or y < 0 or x + w > DOMAIN or y + h > DOMAIN:
        return False
    for p in plates:
        if _overlap(new, p):
            return False
        c = contact_length(new, p)
        if c is not None and c < MIN_CONTACT:   # contact par un coin, ou trop court
            return False
    return True


# Tirages aléatoires
def _draw_size(rng: np.random.Generator, max_area: float) -> tuple[int, int]:
    """Tire une largeur et une hauteur entières respectant les bornes."""
    while True:
        w = int(rng.integers(MIN_SIDE, DOMAIN + 1))
        h = int(rng.integers(MIN_SIDE, DOMAIN + 1))
        if w * h <= max_area and max(w, h) <= MAX_ASPECT * min(w, h):
            return w, h


def _draw_attached(rng: np.random.Generator, anchor: Rect, w: int, h: int) -> Rect:
    """Place un rectangle w x h contre un côté de `anchor`, choisi au hasard.

    Le décalage le long du côté est tiré pour que le bord commun
    mesure au moins MIN_CONTACT.
    """
    ax, ay, aw, ah = anchor
    side = rng.integers(4)
    if side in (0, 1):  # à droite ou à gauche : on glisse selon y
        y = int(rng.integers(ay + MIN_CONTACT - h, ay + ah - MIN_CONTACT + 1))
        x = ax + aw if side == 0 else ax - w
    else:               # en haut ou en bas : on glisse selon x
        x = int(rng.integers(ax + MIN_CONTACT - w, ax + aw - MIN_CONTACT + 1))
        y = ay + ah if side == 2 else ay - h
    return (x, y, w, h)


def _try_build(rng: np.random.Generator, n: int) -> list[Rect] | None:
    """Une tentative de construction de n plaques. None si on reste bloqué."""
    max_area = AREA_FACTOR * DOMAIN**2 / n

    # Première plaque : n'importe où dans le carré
    w, h = _draw_size(rng, max_area)
    x = int(rng.integers(0, DOMAIN - w + 1))
    y = int(rng.integers(0, DOMAIN - h + 1))
    plates = [(x, y, w, h)]

    # Plaques suivantes : accrochées à une plaque existante
    while len(plates) < n:
        for _ in range(MAX_TRIES_PER_PLATE):
            anchor = plates[rng.integers(len(plates))]
            w, h = _draw_size(rng, max_area)
            new = _draw_attached(rng, anchor, w, h)
            if _is_valid(new, plates):
                plates.append(new)
                break
        else:  # aucun essai n'a marché
            return None
    return plates


# Fonction principale
def generate_geometry(n_range: tuple[int, int], rng: np.random.Generator) -> list[Rect]:
    """Génère un assemblage de plaques rectangulaires connexe.

    n_range : (n_min, n_max), bornes incluses, pour le nombre de plaques.
    rng     : générateur aléatoire numpy ; tous les tirages passent par lui,
              donc une même graine redonne le même assemblage.
    """
    n_min, n_max = n_range
    n = int(rng.integers(n_min, n_max + 1))
    for _ in range(MAX_RESTARTS):
        plates = _try_build(rng, n)
        if plates is not None:
            return plates
    raise RuntimeError(f"Impossible de placer {n} plaques après {MAX_RESTARTS} essais.")


def draw_material(rng: np.random.Generator, conductive: bool = False) -> tuple[str, float, float]:
    """Tire un matériau du catalogue, puis sa conductivité k et son épaisseur e [mm].

    conductive : si vrai, on exclut les isolants (k < INSULATOR_K) et on renormalise les
                 probabilités des autres.
    """
    mats = [m for m in MATERIALS if not conductive or m.k_range[0] >= INSULATOR_K]
    p = np.array([m.p for m in mats])
    mat = mats[rng.choice(len(mats), p=p / p.sum())]
    k = float(rng.uniform(*mat.k_range))
    e = float(rng.uniform(*(mat.e_range or E_RANGE)))
    return mat.name, k, e


def place_components(rng: np.random.Generator, plates: list[Plate], gen: dict, T_inf: float) -> list[Component]:
    """Pose les composants : nombre, côtés entiers et puissance (log-uniforme) tirés dans les
    plages de gen["composants"], plaque non isolante tirée au hasard (elle peut en porter
    plusieurs), entièrement à l'intérieur à au moins marge_bord_mm des bords, sans chevauchement.
    T_crit = T_inf + un écart tiré dans gen["dT_crit_K"], indépendamment pour chaque composant."""
    c = gen["composants"]
    side_min, side_max = c["cote_mm"]
    margin = c["marge_bord_mm"]
    log_p = (math.log(c["puissance_W"][0]), math.log(c["puissance_W"][1]))
    carriers = [i for i, p in enumerate(plates) if p.k >= INSULATOR_K]
    components = []
    for _ in range(int(rng.integers(c["nombre"][0], c["nombre"][1] + 1))):
        for _ in range(MAX_TRIES_COMPONENT):
            i = carriers[int(rng.integers(len(carriers)))]
            p = plates[i]
            w, h = int(rng.integers(side_min, side_max + 1)), int(rng.integers(side_min, side_max + 1))
            if w > p.width - 2 * margin or h > p.height - 2 * margin:
                continue
            x = int(rng.integers(p.x + margin, p.x + p.width - margin - w + 1))
            y = int(rng.integers(p.y + margin, p.y + p.height - margin - h + 1))
            if not any(_overlap((x, y, w, h), q.rect) for q in components):
                break
        else:
            raise RuntimeError(f"impossible de poser un composant après {MAX_TRIES_COMPONENT} essais")
        power = math.exp(rng.uniform(*log_p))
        components.append(Component(x=x, y=y, width=w, height=h, power=power,
                                    T_crit=T_inf + float(rng.uniform(*gen["dT_crit_K"])), plate=i))
    return components


def generate_assembly(seed: int, gen: dict | None = None) -> Assembly:
    """Génère un assemblage v3 complet, entièrement déterminé par la graine.

    gen : section "generateur" de la configuration (par défaut celle de config/v3.json).
    Ordre des tirages : géométrie, matériaux, T_inf, composants, écoulement (angle, h0, s0).
    """
    if gen is None:
        from config import load_config
        gen = load_config()["generateur"]
    rng = np.random.default_rng(seed)
    rects = generate_geometry(tuple(gen["n_range"]), rng)
    plates = []
    for x, y, w, h in rects:
        name, k, e = draw_material(rng)
        plates.append(Plate(x=x, y=y, width=w, height=h, k=k, e=e, material=name))
    if all(p.k < INSULATOR_K for p in plates):        # que des isolants (~1e-9 à n = 10)
        i = int(rng.integers(len(plates)))
        name, k, e = draw_material(rng, conductive=True)
        plates[i] = replace(plates[i], k=k, e=e, material=name)

    T_inf = float(rng.uniform(*gen["T_inf_C"]))
    components = place_components(rng, plates, gen, T_inf)
    angle = float(rng.uniform(0.0, 2.0 * math.pi))
    conv = gen["convection"]
    return Assembly(plates=plates, components=components, T_inf=T_inf,
                    h0=float(rng.uniform(*conv["h0_W_m2K"])), s0=float(rng.uniform(*conv["s0_mm"])),
                    flow_angle=angle, x0=upstream_corner(plates, angle), seed=seed)


# Affichage
def plot_geometry(plates: list[Rect], ax=None):
    """Dessine les plaques (numérotées) dans le carré du domaine."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    if ax is None:
        _, ax = plt.subplots()
    for i, (x, y, w, h) in enumerate(plates):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=f"C{i % 10}", edgecolor="black", alpha=0.7))
        ax.text(x + w / 2, y + h / 2, str(i), ha="center", va="center")
    ax.set_xlim(0, DOMAIN)
    ax.set_ylim(0, DOMAIN)
    ax.set_aspect("equal")
    return ax


if __name__ == "__main__":
    # Vérification visuelle : 20 géométries tirées avec les graines 0 à 19
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 5, figsize=(15, 12))
    for seed, ax in enumerate(axes.flat):
        plates = generate_geometry((10, 12), np.random.default_rng(seed))
        plot_geometry(plates, ax)
        ax.set_title(f"graine {seed} : {len(plates)} plaques")
    plt.tight_layout()
    plt.show()
