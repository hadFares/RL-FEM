"""Diagnostic v2 : la GNN peut-elle représenter une bonne politique ? On l'entraîne sans bruit
d'échantillonnage, avec le gradient exact de l'espérance de la récompense sous la loi produit,
sum_a pi(a | s) r(s, a), calculée sur les tables exhaustives (3^n actions).

Si ce gradient exact mène près de l'optimum, la représentation (caractéristiques, architecture)
suffit et la difficulté vient du RL (bruit, attribution du mérite). Sinon, il faut changer les
entrées ou le réseau.

Options :
  --err K|relatif --beta B     variante de la récompense (alpha, gamma de config/nuit.json)
  --entrees base|plus_U        19 caractéristiques de la nuit 1, ou + 2 grandeurs tirées d'une
                               résolution tout U (température de chaque plaque, voir graph.py)
  --norm groupe|brut           r standardisée par assemblage (même poids pour chaque assemblage)
                               ou brute
  --objectif esperance|imitation   espérance exacte de r, ou imitation supervisée de l'action
                               optimale (entropie croisée plaque par plaque : le réseau peut-il
                               représenter l'optimum ?)
  --entropie c                 bonus d'entropie de la loi jointe (comme dans train.py)
Validation : les 40 dernières tables (assemblages d'entraînement non vus) ; test : tables de test.

Lancer avec : uv run python scripts/gradient_exact.py --err relatif --beta 30 --entrees plus_U
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import parallel  # noqa: E402,F401  (un seul fil BLAS, avant numpy)

import argparse  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import env  # noqa: E402
from exhaustive import action_index  # noqa: E402
from generator import generate_assembly  # noqa: E402
from graph import build_graph, u_features_from_temperatures  # noqa: E402
from policy import make_policy  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
N_VAL = 40


def table_reward(t, w, beta, err_mode):
    err = t["err"] / t["dT_f"] if err_mode == "relatif" else t["err"]
    return -(w["alpha"] * t["tps"] + beta * err + w["gamma"] * t["seuil"])


def prepare(tables, cfg, beta, err_mode, entrees):
    w, n_range = cfg["recompense"], tuple(cfg["n_range"])
    out = []
    for t in tables:
        asm = generate_assembly(n_range, t["seed"])
        A, X = build_graph(asm)
        if entrees == "plus_U":
            n = len(t["Mf"])
            T_U = t["Mg"][action_index([2] * n)]       # maxima par plaque de la résolution tout U
            X = np.hstack([X, u_features_from_temperatures(T_U, asm)])
        r = table_reward(t, w, beta, err_mode)
        out.append({"A": torch.tensor(A, dtype=torch.float32), "X": torch.tensor(X, dtype=torch.float32),
                    "acts": torch.tensor(t["actions"]), "r": torch.tensor(r, dtype=torch.float32), "n": len(t["Mf"])})
    return out


def expected_reward(policy, d, norm):
    logP = policy.log_probs(d["A"], d["X"])                          # (3, n)
    logpi = logP.gather(0, d["acts"]).sum(1)                         # (3^n,)
    r = d["r"]
    if norm == "groupe":
        r = (r - r.mean()) / (r.std() + 1e-8)
    return torch.exp(logpi) @ r


def objective(policy, d, args):
    """Quantité à maximiser pour un assemblage."""
    logP = policy.log_probs(d["A"], d["X"])
    ent = -(logP.exp() * logP).sum()
    if args.objectif == "imitation":
        best = d["acts"][int(d["r"].argmax())]
        return logP.gather(0, best[None, :]).sum() + args.entropie * ent
    return expected_reward(policy, d, args.norm) + args.entropie * ent


def evaluate(policy, data):
    """r moyen de l'argmax, de l'optimum et de tout G ; part des assemblages où argmax = optimum."""
    r_arg, r_opt, r_G, same = [], [], [], []
    with torch.no_grad():
        for d in data:
            a = policy.log_probs(d["A"], d["X"]).argmax(0).tolist()
            r = d["r"].numpy()
            r_arg.append(r[action_index(a)])
            r_opt.append(r.max())
            r_G.append(r[action_index([1] * d["n"])])
            same.append(action_index(a) == int(r.argmax()))
    return {"r_argmax": float(np.mean(r_arg)), "r_optimum": float(np.mean(r_opt)), "r_tout_G": float(np.mean(r_G)),
            "argmax_egal_optimum": float(np.mean(same)),
            "part_marge_comblee": float((np.mean(r_arg) - np.mean(r_G)) / (np.mean(r_opt) - np.mean(r_G)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--err", default="K", choices=["K", "relatif"])
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--entrees", default="base", choices=["base", "plus_U"])
    ap.add_argument("--norm", default="groupe", choices=["groupe", "brut"])
    ap.add_argument("--objectif", default="esperance", choices=["esperance", "imitation"])
    ap.add_argument("--entropie", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--graine", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(1)
    cfg = env.load_config()

    train_tables = pickle.loads((ROOT / "results/cache/tables_train.pkl").read_bytes())
    test_tables = pickle.loads((ROOT / "results/cache/tables_test.pkl").read_bytes())
    seeds = sorted(train_tables)
    fit = prepare([train_tables[s] for s in seeds[:-N_VAL]], cfg, args.beta, args.err, args.entrees)
    val = prepare([train_tables[s] for s in seeds[-N_VAL:]], cfg, args.beta, args.err, args.entrees)
    test = prepare([test_tables[s] for s in sorted(test_tables)], cfg, args.beta, args.err, args.entrees)

    X_all = torch.cat([d["X"] for d in fit])
    a_all = torch.cat([d["A"][d["A"] > 0] for d in fit])
    torch.manual_seed(args.graine)
    policy = make_policy(X_all.shape[1], cfg["K"], cfg["politique"]["cachee"])
    policy.set_normalization(X_all.mean(0), X_all.std(0), float(1 / a_all.mean()))
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
    gen = torch.Generator().manual_seed(args.graine)
    history = []
    for epoch in range(1, args.epochs + 1):
        for idx in torch.randperm(len(fit), generator=gen).split(16):
            loss = -torch.stack([objective(policy, fit[i], args) for i in idx]).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            opt.step()
        if epoch % 50 == 0 or epoch == args.epochs:
            h = {"epoch": epoch, "fit": evaluate(policy, fit), "val": evaluate(policy, val)}
            history.append(h)
            print(f"epoch {epoch:4d} | fit marge comblée {h['fit']['part_marge_comblee']:+.2f} "
                  f"| val {h['val']['part_marge_comblee']:+.2f} (r {h['val']['r_argmax']:.4f}, "
                  f"G {h['val']['r_tout_G']:.4f}, opt {h['val']['r_optimum']:.4f})", flush=True)
    res = {"args": vars(args), "n_fit": len(fit), "n_val": len(val), "historique": history,
           "val": evaluate(policy, val), "test": evaluate(policy, test)}
    print("test :", json.dumps(res["test"]))
    out = ROOT / "results" / "v2" / "gradient_exact"
    out.mkdir(parents=True, exist_ok=True)
    name = f"{args.objectif}_{args.err}_b{args.beta:g}_{args.entrees}_{args.norm}_H{args.entropie:g}_s{args.graine}"
    (out / f"{name}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
