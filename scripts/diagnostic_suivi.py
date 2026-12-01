"""Diagnostic de la politique sur les 50 assemblages de suivi (jeu d'entraînement, graines 0 à 49).

Compare tout G, l'argmax plaque par plaque, la loi stochastique (16 tirages par assemblage) et la
meilleure action « un seul U, le reste G » (oracle), et résume la répartition de P(U) et P(F).
Utilisé pour le rapport (T7), sur les données d'entraînement seulement.

Lancer avec : uv run python scripts/diagnostic_suivi.py [results/model.pt]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import parallel  # noqa: E402,F401  (un seul fil BLAS, avant numpy)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import env  # noqa: E402
from evaluate import load_policy  # noqa: E402
from generator import generate_assembly  # noqa: E402
from graph import build_graph  # noqa: E402

N_SUIVI = 50
TIRAGES = 16


def main():
    cfg = env.load_config()
    policy = load_policy(sys.argv[1]) if len(sys.argv) > 1 else load_policy()
    rng = np.random.default_rng(0)
    r_G, r_argmax, r_stoch, r_un_U, p_U, p_F, p_max = [], [], [], [], [], [], []
    for seed in range(N_SUIVI):
        asm = generate_assembly(tuple(cfg["n_range"]), seed)
        A, X = build_graph(asm)
        with torch.no_grad():
            P = policy(torch.tensor(A, dtype=torch.float32), torch.tensor(X, dtype=torch.float32)).numpy()
        P = P.astype(float)
        P /= P.sum(0)
        n = P.shape[1]
        p_U += P[2].tolist()
        p_F += P[0].tolist()
        p_max += (P[2] >= P.max(0)).tolist()
        r_G.append(env.reward(asm, [1] * n)[0])
        r_argmax.append(env.reward(asm, P.argmax(0).tolist())[0])
        draws = [[int(rng.choice(3, p=P[:, i])) for i in range(n)] for _ in range(TIRAGES)]
        r_stoch.append(np.mean([env.reward(asm, a)[0] for a in draws]))
        r_un_U.append(max(env.reward(asm, [2 if j == i else 1 for j in range(n)])[0] for i in range(n)))

    quantiles = lambda v: np.round(np.quantile(v, [0, 0.1, 0.5, 0.9, 1]), 3)  # noqa: E731
    print(f"r tout G                         {np.mean(r_G):.4f}")
    print(f"r argmax                         {np.mean(r_argmax):.4f}")
    print(f"r stochastique ({TIRAGES} tirages)        {np.mean(r_stoch):.4f}")
    print(f"r meilleur « un seul U » (oracle) {np.mean(r_un_U):.4f}")
    print("P(U) quantiles 0/10/50/90/100 %  ", quantiles(p_U))
    print("P(F) quantiles 0/10/50/90/100 %  ", quantiles(p_F))
    print(f"plaques où U est le plus probable : {sum(p_max)} / {len(p_max)}")


if __name__ == "__main__":
    main()
