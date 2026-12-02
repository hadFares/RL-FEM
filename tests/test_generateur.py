"""T3 : générateur v3 (src/generator.py), docs/plan_complexification.md §1 et T3."""

import math

import numpy as np
import pytest

from config import load_config
from generator import DOMAIN, INSULATOR_K, MIN_CONTACT, MIN_SIDE, _overlap, contact_length, generate_assembly
from graph import adjacency, diameter

CFG = load_config()
GEN = CFG["generateur"]
SEEDS = range(10_000_500, 10_000_800)   # 300 graines des tests, disjointes de celles de la v3


@pytest.fixture(scope="module")
def trois_cents():
    return [generate_assembly(s, GEN) for s in SEEDS]


def test_trois_cents_assemblages_et_reproductibles(trois_cents):
    assert len(trois_cents) == 300
    for s in (SEEDS[0], SEEDS[150], SEEDS[-1]):
        assert repr(generate_assembly(s, GEN)) == repr(trois_cents[s - SEEDS[0]])
    assert repr(trois_cents[0]) != repr(trois_cents[1])


def test_plages_du_generateur(trois_cents):
    c = GEN["composants"]
    for asm in trois_cents:
        assert GEN["n_range"][0] <= len(asm.plates) <= GEN["n_range"][1]
        assert c["nombre"][0] <= len(asm.components) <= c["nombre"][1]
        assert GEN["T_inf_C"][0] <= asm.T_inf <= GEN["T_inf_C"][1]
        assert GEN["convection"]["h0_W_m2K"][0] <= asm.h0 <= GEN["convection"]["h0_W_m2K"][1]
        assert GEN["convection"]["s0_mm"][0] <= asm.s0 <= GEN["convection"]["s0_mm"][1]
        assert 0 <= asm.flow_angle < 2 * math.pi
        for comp in asm.components:
            assert c["puissance_W"][0] <= comp.power <= c["puissance_W"][1]
            assert GEN["dT_crit_K"][0] <= comp.T_crit - asm.T_inf <= GEN["dT_crit_K"][1]
            for side in (comp.width, comp.height):
                assert side == int(side) and c["cote_mm"][0] <= side <= c["cote_mm"][1]


def test_geometrie_des_plaques(trois_cents):
    for asm in trois_cents:
        rects = [p.rect for p in asm.plates]
        for i, (x, y, w, h) in enumerate(rects):
            assert min(w, h) >= MIN_SIDE and x >= 0 and y >= 0 and x + w <= DOMAIN and y + h <= DOMAIN
            for j in range(i + 1, len(rects)):
                assert not _overlap(rects[i], rects[j])
                cl = contact_length(rects[i], rects[j])
                assert cl is None or cl >= MIN_CONTACT


def test_composants_dans_leur_plaque(trois_cents):
    margin = GEN["composants"]["marge_bord_mm"]
    for asm in trois_cents:
        for j, comp in enumerate(asm.components):
            p = asm.plates[comp.plate]
            assert p.k >= INSULATOR_K, "composant sur un isolant"
            assert comp.x >= p.x + margin and comp.x + comp.width <= p.x + p.width - margin
            assert comp.y >= p.y + margin and comp.y + comp.height <= p.y + p.height - margin
            for other in asm.components[j + 1:]:
                assert not _overlap(comp.rect, other.rect), "composants qui se chevauchent"


def test_diametre_inferieur_a_K(jeux_v3):
    """K >= diamètre du graphe de contact sur les 2 000 assemblages d'entraînement et les 100 de test."""
    for name, assemblies in jeux_v3.items():
        diam = [diameter(adjacency(a)) for a in assemblies]
        assert max(diam) <= CFG["K"], f"{name} : diamètre max {max(diam)} > K = {CFG['K']}"
    assert len(jeux_v3["entrainement"]) == 2000 and len(jeux_v3["test"]) == 100
    assert np.mean([len(a.plates) for a in jeux_v3["entrainement"]]) > 10
