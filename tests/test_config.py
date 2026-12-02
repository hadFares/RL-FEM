"""Configuration de la v3 : points validés, graines disjointes, empreinte des caches."""

import copy

from config import cache_dir, load_config, physics_hash, with_n_range


def _plage(r) -> range:
    assert isinstance(r, list) and len(r) == 2 and r[0] < r[1], f"plage invalide : {r}"
    return range(int(r[0]), int(r[1]))


def test_points_valides():
    c = load_config()["recompense"]
    assert c["alpha"] == 1.0
    assert c["delta_K"] == 5.0 and c["tau_K"] == 2.0
    assert c["exposant_tps"] == 1.5


def test_graines_disjointes():
    g = load_config()["graines"]
    plages = [_plage(g[k]) for k in ("entrainement", "calibration", "test", "validation_oracle")]
    for i, a in enumerate(plages):
        for b in plages[i + 1:]:
            assert a.stop <= b.start or b.stop <= a.start, f"graines non disjointes : {a} et {b}"


def test_empreinte_suit_la_physique():
    cfg = load_config()
    h = physics_hash(cfg)
    assert len(h) == 10 and cache_dir(cfg, "fine").parent.name == f"v3_{h}"
    autre = copy.deepcopy(cfg)
    autre["generateur"]["composants"]["nombre"] = [2, 12]
    assert physics_hash(autre) != h
    autre = copy.deepcopy(cfg)
    autre["niveaux"]["tailles_mm"] = [1.0, 4.0, 1000.0]
    assert physics_hash(autre) != h
    assert physics_hash(with_n_range(cfg, (5, 5))) != h
    poids = copy.deepcopy(cfg)
    poids["recompense"]["beta"] = 10.0          # les poids ne changent pas les champs calculés
    assert physics_hash(poids) == h
