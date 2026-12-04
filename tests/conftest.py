"""Données partagées par plusieurs fichiers de tests (générées une fois par session)."""

import pytest

from config import load_config
from problem.generator import generate_assembly


@pytest.fixture(scope="session")
def jeux_v3():
    """Les 2 000 assemblages d'entraînement et les 100 de test de la configuration v3 (~30 s).
    Le jeu de test sert ici à des vérifications de forme (diamètre, entrées finies), jamais à un choix."""
    cfg = load_config()
    g = cfg["graines"]
    return {name: [generate_assembly(s, cfg["generateur"]) for s in range(*g[name])]
            for name in ("entrainement", "test")}
