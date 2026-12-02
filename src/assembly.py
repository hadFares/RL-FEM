"""Description d'un assemblage v3 : plaques, composants dissipatifs, écoulement de l'air.

Longueurs en unités du générateur (mm, voir LENGTH_UNIT) ; k, h, puissances en SI.

Convection : l'air s'écoule selon la direction d = (cos θ, sin θ). L'abscisse le long de
l'écoulement est s(x) = (x - x0)·d, où x0 est le coin de plaque le plus en amont (s >= 0 sur
tout l'assemblage), et le coefficient d'échange décroît comme une couche limite laminaire :

    h(s) = h0 (1 + s / s0)^(-1/2)

Le même h(s) vaut sur les deux faces et sur la tranche. s0 = inf donne h uniforme (h0).
"""

import math
from dataclasses import dataclass

import numpy as np

LENGTH_UNIT = 1e-3  # 1 unité du générateur = 1 mm (coordonnées et épaisseurs)


@dataclass
class Plate:
    """Une plaque rectangulaire de l'assemblage."""

    x: float        # coin bas-gauche, abscisse [mm]
    y: float        # coin bas-gauche, ordonnée [mm]
    width: float    # largeur, selon x [mm]
    height: float   # hauteur, selon y [mm]
    k: float        # conductivité thermique du matériau [W/(m·K)]
    e: float        # épaisseur de la plaque [mm]
    material: str = ""  # nom du matériau (voir generator.MATERIALS)

    @property
    def rect(self) -> tuple[float, float, float, float]:
        return (self.x, self.y, self.width, self.height)


@dataclass
class Component:
    """Un composant dissipatif : une zone rectangulaire de la plaque `plate` où q = power / aire.

    Il a le k et le e de sa plaque ; il n'est pas inscrit dans la géométrie du maillage.
    """

    x: float        # coin bas-gauche [mm]
    y: float
    width: float    # [mm]
    height: float
    power: float    # puissance dissipée [W]
    T_crit: float   # température critique du composant [°C]
    plate: int      # indice de la plaque qui le porte

    @property
    def rect(self) -> tuple[float, float, float, float]:
        return (self.x, self.y, self.width, self.height)

    @property
    def area_m2(self) -> float:
        return self.width * self.height * LENGTH_UNIT**2

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.width / 2, self.y + self.height / 2)


@dataclass
class Assembly:
    """Un assemblage de plaques en contact, chargé par des composants, refroidi par l'air.

    L'indice d'une plaque dans `plates` sert d'identifiant :
    plates[i] correspond au groupe physique "piece_i" du maillage.
    """

    plates: list[Plate]
    components: list[Component]
    T_inf: float        # température de l'air [°C]
    h0: float           # coefficient d'échange au point le plus en amont [W/(m²·K)]
    s0: float           # longueur de décroissance de h [mm] (inf : h uniforme)
    flow_angle: float   # direction de l'écoulement θ [rad]
    x0: tuple[float, float]  # coin de plaque le plus en amont [mm] (s = 0)
    seed: int = -1      # graine ayant servi à générer l'assemblage (-1 : construit à la main)

    @property
    def flow_direction(self) -> tuple[float, float]:
        return (math.cos(self.flow_angle), math.sin(self.flow_angle))

    def h(self, x, y):
        """h(s) [W/(m²·K)] aux points (x, y) [mm] (tableaux numpy de même forme)."""
        dx, dy = self.flow_direction
        s = (np.asarray(x) - self.x0[0]) * dx + (np.asarray(y) - self.x0[1]) * dy
        return self.h0 / np.sqrt(1.0 + np.maximum(s, 0.0) / self.s0)

    def plate_powers(self) -> np.ndarray:
        """Puissance totale portée par chaque plaque [W]."""
        P = np.zeros(len(self.plates))
        for c in self.components:
            P[c.plate] += c.power
        return P

    @property
    def total_power(self) -> float:
        return float(sum(c.power for c in self.components))


def upstream_corner(plates: list[Plate], angle: float) -> tuple[float, float]:
    """Le coin de plaque le plus en amont pour un écoulement d'angle `angle` : s >= 0 partout."""
    d = np.array([math.cos(angle), math.sin(angle)])
    corners = np.array([(p.x + a * p.width, p.y + b * p.height) for p in plates for a in (0, 1) for b in (0, 1)],
                       dtype=float)
    best = int(np.argmin(corners @ d))
    return (float(corners[best, 0]), float(corners[best, 1]))
