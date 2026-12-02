"""T7 : la règle de calibration a été appliquée telle qu'écrite et la configuration est gelée
(results/v3/calibration.json, config/v3.json)."""

import json
import math

import pytest

from config import load_config, physics_hash, results_dir


@pytest.fixture(scope="module")
def cal():
    return json.loads((results_dir(load_config()) / "calibration.json").read_text(encoding="utf-8"))


def test_configuration_gelee(cal):
    cfg = load_config()
    assert cfg["gel"]["empreinte_physique"] == physics_hash(cfg) == cal["final"]["empreinte_physique"]
    assert (cfg["recompense"]["beta"], cfg["recompense"]["gamma"]) == (cal["final"]["poids"]["beta"],
                                                                      cal["final"]["poids"]["gamma"])
    assert cfg["recompense"]["alpha"] == 1.0
    assert cal["graines"] == cfg["graines"]["calibration"]


def test_regle_des_poids(cal):
    tour = cal["tours"][-1]
    table = tour["poids"]
    assert len(table) == 9
    for v in table.values():
        assert v["ok_niveaux"] == (min(v["usage_niveaux_oracle"]) >= 0.03)
        assert v["ok_seuil"] == (v["contributions_a_la_marge"]["seuil"] >= v["marge"] / 3)
        assert v["admissible"] == (v["ok_niveaux"] and v["ok_seuil"])
    retenu = tour["poids_retenus"]
    ok = {k: v for k, v in table.items() if v["ok_seuil"] and (retenu["contrainte_niveaux_retiree"] or v["ok_niveaux"])}
    assert retenu["nom"] in ok
    top = max(v["marge_relative"] for v in ok.values())
    assert table[retenu["nom"]]["marge_relative"] == pytest.approx(top)
    tied = [k for k, v in ok.items() if v["marge_relative"] >= top - 1e-9]
    dist = lambda k: abs(math.log(table[k]["beta"] / 30)) + abs(math.log(table[k]["gamma"] / 2))  # noqa: E731
    assert retenu["nom"] == min(tied, key=dist)
    assert retenu["contrainte_niveaux_retiree"] == (not any(v["admissible"] for v in table.values()))


def test_critere_de_passage(cal):
    tour = cal["tours"][-1]
    c = tour["critere"]
    assert c["a"] == (c["marge_relative"] >= 0.40) and c["b"] == (c["part_meilleure_base"] < 0.50)
    assert c["reussi"] == (c["a"] and c["b"]) == cal["final"]["critere_reussi"]
    b = tour["bases"]
    assert b["H1"]["n_reglages"] == 125 and b["H2"]["n_reglages"] <= 200
    assert c["part_meilleure_base"] == pytest.approx(max(b["H1"]["part_de_la_marge"], b["H2"]["part_de_la_marge"]))
    assert len(cal["tours"]) <= 4
    t0 = cal["tours"][0]
    assert t0["plausibilite"]["ok"] or len(t0["ajustements_plausibilite"]) == 3
    assert len(t0["ajustements_plausibilite"]) <= 3
