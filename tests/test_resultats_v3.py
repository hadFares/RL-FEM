"""Contenu des fichiers de résultats des deux GNN (results/v3/ppo_ft/, results/v3/ppo_residuelle/,
results/v3/eval_reparation.json)."""

import json
import math

import pytest

from config import load_config, physics_hash, results_dir

CFG = load_config()
GNN = {"ppo_ft": "results/v3/professeur_un_pas/model.pt", "ppo_residuelle": None}


def _load(*parts):
    return json.loads(results_dir(CFG).joinpath(*parts).read_text(encoding="utf-8"))


@pytest.mark.parametrize("dossier", sorted(GNN))
def test_entrainement_ppo(dossier):
    """GNN résiduelle K = 3 ; à la fin, la politique déterministe bat l'aléatoire et le meilleur uniforme
    sur les assemblages de suivi."""
    s = _load(dossier, "train_summary.json")
    assert s["architecture"] == "residuelle" and s["K"] == 3 and s["init"] == GNN[dossier]
    assert s["arret"] in ("fin", "budget") and s["relances"] == 0 and s["iterations"] >= 100
    assert s["meilleur_que_aleatoire"] and s["meilleur_que_uniforme"]
    assert s["r_politique_suivi"] > s["r_meilleur_uniforme_suivi"] > s["r_aleatoire_suivi"]
    assert s["G"] == CFG["ppo"]["G"]


def test_evaluation_sur_le_test():
    """results/v3/eval_reparation.json complet et cohérent."""
    e = _load("eval_reparation.json")
    assert e["empreinte_physique"] == physics_hash(CFG) and e["n_assemblages"] == 100
    assert e["graines_test"] == CFG["graines"]["test"]
    gnn = {f"gnn_{k}" for k in e["gnn_supplementaires"]}
    assert {"gnn_ppo_ft", "gnn_ppo_residuelle"} <= gnn
    attendues = {"oracle", "meilleur_uniforme", "H1", "H2", "aleatoire"} | {f"uniforme_{lv}" for lv in range(5)} | gnn
    m = e["methodes"]
    assert set(m) == attendues
    for name, v in m.items():
        for k in ("taux_depassements_manques", "taux_fausses_alertes", "justesse_verdict"):
            assert 0 <= v[k] <= 1, (name, k)
        assert abs(sum(v["niveaux"]) - 1) < 1e-9 and all(math.isfinite(v[k]) for k in ("r", "tps", "err", "seuil"))
    f = m["uniforme_0"]                               # tout au niveau 0 = la référence
    assert f["r"] == pytest.approx(-1.0) and f["tps"] == pytest.approx(1.0) and f["err"] == 0 and f["seuil"] == 0
    assert f["justesse_verdict"] == 1 and f["taux_depassements_manques"] == 0 and f["taux_fausses_alertes"] == 0
    assert m["oracle"]["part_de_la_marge"] == pytest.approx(1.0) and m["meilleur_uniforme"]["part_de_la_marge"] == 0
    assert m["meilleur_uniforme"]["r"] == m[f"uniforme_{e['meilleur_uniforme']}"]["r"]
    for g in gnn:                                     # l'oracle part de l'action de chaque GNN
        assert m["oracle"]["r"] >= m[g]["r"] - 1e-12
        for other in ("meilleur_uniforme", "H1", "H2"):
            assert f"{g} - {other}" in e["ecarts_apparies"]
    assert set(e["par_n"]) <= {"10", "11", "12"} and sum(d["n_assemblages"] for d in e["par_n"].values()) == 100
