"""Écarts appariés entre politiques sur le jeu de test, sous une récompense donnée (v2).

Chaque politique est donnée par un fichier eval.json (champ actions_gnn : action argmax de la GNN
pour chaque graine de test). On lit les tables exhaustives de test et on calcule, assemblage par
assemblage, r(politique) - r(référence), avec sa moyenne et son erreur type, ainsi que la part de
la marge tout G -> optimum comblée.

Lancer avec (la récompense est celle de NUIT_CONFIG, config/nuit.json par défaut) :
  NUIT_CONFIG=config/v2.json uv run python scripts/ecarts_apparies.py \
      nuit1=results/eval.json v2=results/v2/eval.json ablation=results/v2/ablation_recompense_nuit1/eval.json
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import json  # noqa: E402
import pickle  # noqa: E402

import numpy as np  # noqa: E402

import env  # noqa: E402
from exhaustive import action_index, rewards  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    cfg = env.load_config()
    tables = pickle.loads((ROOT / "results/cache/tables_test.pkl").read_bytes())
    seeds = list(range(*cfg["graines"]["test"]))
    R = {s: rewards(tables[s], cfg) for s in seeds}
    per = {"tout_G": np.array([R[s][action_index([1] * len(tables[s]["Mf"]))] for s in seeds]),
           "optimum": np.array([R[s].max() for s in seeds])}
    for spec in sys.argv[1:]:
        name, path = spec.split("=", 1)
        acts = json.loads((ROOT / path).read_text(encoding="utf-8"))["actions_gnn"]
        per[name] = np.array([R[s][action_index(acts[str(s)])] for s in seeds])
    G, opt = per["tout_G"], per["optimum"]
    out = {"config": str(env.config_path().relative_to(ROOT)), "n": len(seeds), "politiques": {}}
    print(f"récompense : {out['config']} ; {len(seeds)} assemblages de test")
    print(f"{'politique':12s} {'r':>8s} {'- tout G':>9s} {'(e.t.)':>8s} {'marge comblée':>14s} {'> G':>4s} {'< G':>4s} {'= opt':>6s}")
    for name, r in per.items():
        d = r - G
        se = d.std(ddof=1) / np.sqrt(len(d))
        frac = d.mean() / (opt - G).mean()
        out["politiques"][name] = {"r": float(r.mean()), "moins_tout_G": float(d.mean()), "erreur_type": float(se),
                                   "marge_comblee": float(frac), "meilleur_que_G": int((d > 1e-12).sum()),
                                   "moins_bon_que_G": int((d < -1e-12).sum()),
                                   "egal_optimum": int(np.isclose(r, opt).sum())}
        p = out["politiques"][name]
        print(f"{name:12s} {p['r']:8.4f} {p['moins_tout_G']:+9.4f} {se:8.4f} {frac:14.0%} {p['meilleur_que_G']:4d} "
              f"{p['moins_bon_que_G']:4d} {p['egal_optimum']:6d}")
    names = [n for n in per if n not in ("tout_G", "optimum")]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            d = per[a] - per[b]
            print(f"  {a} - {b} : {d.mean():+.4f} (e.t. {d.std(ddof=1) / np.sqrt(len(d)):.4f})")
    return out


if __name__ == "__main__":
    res = main()
    tag = Path(res["config"]).stem
    (ROOT / "results" / "v2" / f"ecarts_apparies_{tag}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
