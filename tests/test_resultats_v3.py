"""T10 et T11 : contenu des fichiers de résultats de la v3 (results/v3/ppo/, results/v3/eval.json)."""

import json
import math

import pytest

from config import load_config, physics_hash, results_dir

CFG = load_config()


def _load(*parts):
    return json.loads(results_dir(CFG).joinpath(*parts).read_text(encoding="utf-8"))


def test_entrainement_ppo():
    """✔ T10 : à la fin, la politique déterministe fait mieux que l'aléatoire sur les assemblages de suivi."""
    s = _load("ppo", "train_summary.json")
    assert s["arret"] in ("fin", "budget") and 0 <= s["relances"] <= 2 and s["iterations"] >= 100
    assert s["meilleur_que_aleatoire"] and s["r_politique_suivi"] > s["r_aleatoire_suivi"]
    assert s["minutes"] <= CFG["budget"]["minutes_entrainement"] + 5
    assert s["G"] == CFG["ppo"]["G"]


def test_evaluation_sur_le_test():
    """T11 : results/v3/eval.json complet et cohérent."""
    e = _load("eval.json")
    assert e["empreinte_physique"] == physics_hash(CFG) and e["n_assemblages"] == 100
    assert e["graines_test"] == CFG["graines"]["test"]
    attendues = {"oracle", "meilleur_uniforme", "H1", "H2", "aleatoire", "gnn_ppo", "gnn_ppo_stochastique",
                 "gnn_imitation", "gnn_imitation_sans_graphe"} | {f"uniforme_{lv}" for lv in range(5)}
    m = e["methodes"]
    assert attendues <= set(m)
    for name, v in m.items():
        for k in ("taux_depassements_manques", "taux_fausses_alertes", "justesse_verdict"):
            assert 0 <= v[k] <= 1, (name, k)
        assert abs(sum(v["niveaux"]) - 1) < 1e-9 and all(math.isfinite(v[k]) for k in ("r", "tps", "err", "seuil"))
    f = m["uniforme_0"]                               # tout au niveau 0 = la référence
    assert f["r"] == pytest.approx(-1.0) and f["tps"] == pytest.approx(1.0) and f["err"] == 0 and f["seuil"] == 0
    assert f["justesse_verdict"] == 1 and f["taux_depassements_manques"] == 0 and f["taux_fausses_alertes"] == 0
    assert m["oracle"]["part_de_la_marge"] == pytest.approx(1.0) and m["meilleur_uniforme"]["part_de_la_marge"] == 0
    assert m["meilleur_uniforme"]["r"] == m[f"uniforme_{e['meilleur_uniforme']}"]["r"]
    # l'oracle part de l'action de la GNN : jamais moins bon qu'elle, assemblage par assemblage en moyenne
    assert m["oracle"]["r"] >= m["gnn_ppo"]["r"] - 1e-12
    for k in ("gnn_ppo - meilleur_uniforme", "gnn_ppo - H1", "gnn_ppo - H2", "gnn_ppo - gnn_imitation"):
        assert k in e["ecarts_apparies"]
    assert set(e["par_n"]) <= {"10", "11", "12"} and sum(d["n_assemblages"] for d in e["par_n"].values()) == 100
