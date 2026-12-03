"""T3 de docs/plan_reparation_gnn.md : la GNN apprend-elle H1 ? (test d'architecture, aucune résolution)

H1, avec le réglage de la calibration : niveau a sur les plaques à composant, b sur leurs voisines
sans composant, c ailleurs. C'est une fonction exacte des entrées (nombre de composants de la
plaque) et du graphe (voisinage) : un réseau sain doit l'apprendre à ~100 %. Graines
d'entraînement 0 à 1 599 pour l'apprentissage, 1 600 à 1 999 tenues à l'écart ; entropie croisée,
Adam. Trois réseaux : profond K = 11 (celui de la v3), résiduel K = 3, résiduel K = 0 (sans graphe :
il ne peut pas distinguer « voisine » de « loin », ce qui mesure l'apport du graphe).

Critère G1 : résiduel K = 3 >= 95 % des plaques tenues à l'écart, >= 90 % des voisines.

Lancer avec : uv run python scripts/imitation_h1.py [--epoques 30]
Écrit results/v3/h1/ : imitation_h1.json et model.pt (résiduel K = 3, départ de secours pour PPO).
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import baselines  # noqa: E402
from config import load_config, results_dir  # noqa: E402
from graph import FEATURES  # noqa: E402
from mesh import level_sizes  # noqa: E402
from policy import make_policy  # noqa: E402
from train import Data, model_record  # noqa: E402

N_LEARN, BATCH, LR, EVAL_EVERY = 1600, 32, 1e-3, 5
RESEAUX = [("profonde", 11), ("residuelle", 3), ("residuelle", 0)]


def accuracy(policy, data, idx, labels, h1):
    """Accord plaque par plaque avec H1 : global et par type de plaque (composant, voisine, loin)."""
    with torch.no_grad():
        A, X, _, _ = data.batch(idx)
        pred = policy.log_probs(A, X).argmax(0)
    y = torch.cat([labels[i] for i in idx])
    ok = pred == y
    return {"global": float(ok.float().mean()),
            **{name: float(ok[y == lv].float().mean()) for name, lv in zip(("composant", "voisine", "loin"), h1)}}


def fit(cfg, data, labels, learn, held, architecture, K, epochs, L, h1, seed=0):
    torch.manual_seed(seed)
    policy = make_policy(len(FEATURES), K, cfg["politique"]["cachee"], L, architecture)
    policy.set_normalization(data.x_mean, data.x_std, data.a_scale)
    opt = torch.optim.Adam(policy.parameters(), lr=LR)
    rng = np.random.default_rng(seed)
    history = []
    for epoch in range(1, epochs + 1):
        for b in np.array_split(rng.permutation(learn), len(learn) // BATCH):
            A, X, _, _ = data.batch(b)
            y = torch.cat([labels[i] for i in b])
            loss = -policy.log_probs(A, X).gather(0, y[None, :]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch % EVAL_EVERY == 0 or epoch == epochs:
            history.append({"epoque": epoch, "perte": loss.item(), **accuracy(policy, data, held, labels, h1)})
    return policy, {"tenus_a_l_ecart": history[-1], "apprentissage": accuracy(policy, data, learn[:400], labels, h1),
                    "historique": history}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epoques", type=int, default=30)
    args = ap.parse_args()
    torch.set_num_threads(1)
    t0 = time.time()
    cfg = load_config()
    L = len(level_sizes(cfg))
    h1 = tuple(json.loads((results_dir(cfg) / "calibration.json").read_text(encoding="utf-8"))["final"]["H1"])
    data = Data(cfg)
    labels = [torch.tensor(baselines.h1_action(a, *h1), dtype=torch.long) for a in data.assemblies]
    learn, held = np.arange(N_LEARN), np.arange(N_LEARN, len(data.assemblies))
    plates = torch.cat([labels[i] for i in held])
    report = {"H1": list(h1), "apprentissage": len(learn), "tenus_a_l_ecart": len(held), "epoques": args.epoques,
              "parts_des_types": {name: float((plates == lv).float().mean())
                                  for name, lv in zip(("composant", "voisine", "loin"), h1)},
              "reseaux": {}}
    out = results_dir(cfg) / "h1"
    out.mkdir(parents=True, exist_ok=True)
    for architecture, K in RESEAUX:
        t = time.time()
        policy, rec = fit(cfg, data, labels, learn, held, architecture, K, args.epoques, L, h1)
        rec["duree_s"] = time.time() - t
        name = f"{architecture}_K{K}"
        report["reseaux"][name] = rec
        h = rec["tenus_a_l_ecart"]
        print(f"{name:14s} tenus à l'écart : {100 * h['global']:5.1f} % (composant {100 * h['composant']:5.1f}, "
              f"voisine {100 * h['voisine']:5.1f}, loin {100 * h['loin']:5.1f}) | apprentissage "
              f"{100 * rec['apprentissage']['global']:5.1f} % | {rec['duree_s']:.0f} s", flush=True)
        if (architecture, K) == ("residuelle", 3):
            torch.save(model_record(policy, cfg, L, {"methode": "imitation_h1", "sans_graphe": False, "H1": list(h1)}),
                       out / "model.pt")
    res = report["reseaux"]["residuelle_K3"]["tenus_a_l_ecart"]
    report["G1"] = bool(res["global"] >= 0.95 and res["voisine"] >= 0.90)
    report["duree_totale_s"] = time.time() - t0
    (out / "imitation_h1.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"G1 {'réussi' if report['G1'] else 'ÉCHOUÉ'} ; écrit {out / 'imitation_h1.json'} "
          f"({report['duree_totale_s'] / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
