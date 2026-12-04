"""T4 : coût des résolutions v3, débit en parallèle et coût d'une mise à jour PPO.
Écrit results/v3/bench.json.

1. Une résolution complète (maillage, assemblage, résolution, interpolation aux nœuds de
   référence, Err et M^g) à n = 12, pour chaque niveau uniforme et pour des actions mélangées
   (niveaux tirés uniformément) ; temps de la référence fine. Idem à n = 5 (validation de l'oracle).
2. Débit avec P processus (7 par défaut) : lots de 16 assemblages x 16 actions mélangées, comme
   une itération de PPO avec une politique uniforme (références déjà sur disque).
3. Mise à jour PPO seule : GNN (K = 11, 64 neurones, L sorties), B = 16, G = 16, 4 passes en
   mini-lots de 64, sur un fil.

Lancer avec : uv run python scripts/bench.py [--processus 7] [--autres-processus 10,12]
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import parallel  # noqa: E402,F401  (un seul fil BLAS, avant numpy)

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

from problem import env  # noqa: E402
from config import load_config, physics_hash, results_dir, with_n_range  # noqa: E402
from problem.generator import generate_assembly  # noqa: E402
from problem.mesh import level_sizes  # noqa: E402

SEEDS_BENCH = range(9_000_000, 9_000_032)   # disjointes des graines de la v3


def timed(f, *args):
    t0 = time.perf_counter()
    out = f(*args)
    return out, time.perf_counter() - t0


def serial_costs(cfg, n, n_assemblies, n_mixed, rng):
    """Temps d'une référence et d'une résolution par niveau uniforme et pour des actions mélangées."""
    sizes, L = level_sizes(cfg), len(level_sizes(cfg))
    out = {"reference": [], **{f"uniforme_{lv}": [] for lv in range(L)}, "melangee": [], "N_melangee": []}
    for seed in SEEDS_BENCH[:n_assemblies]:
        asm = generate_assembly(seed, with_n_range(cfg, (n, n))["generateur"])
        ref, t = timed(env.make_reference, asm, sizes)
        out["reference"].append(t)
        for lv in range(1, L):
            _, t = timed(env.raw_terms, asm, [lv] * n, ref, sizes)
            out[f"uniforme_{lv}"].append(t)
        for _ in range(n_mixed):
            (N, _, _), t = timed(env.raw_terms, asm, rng.integers(L, size=n).tolist(), ref, sizes)
            out["melangee"].append(t)
            out["N_melangee"].append(N)
    del out["uniforme_0"]                      # tout au niveau 0 = la référence elle-même
    return {k: float(np.mean(v)) for k, v in out.items()}


def throughput(cfg, processes, rng, batches=3):
    """Résolutions d'actions mélangées par seconde avec `processes` processus."""
    L = len(level_sizes(cfg))
    assemblies = [generate_assembly(s, cfg["generateur"]) for s in SEEDS_BENCH[:16]]
    with parallel.make_pool(processes) as pool:
        pool.map(env.info_task, [(a, cfg) for a in assemblies], chunksize=1)   # références sur disque
        times = []
        for _ in range(batches):
            tasks = [(a, [tuple(rng.integers(L, size=len(a.plates))) for _ in range(16)], cfg) for a in assemblies]
            t0 = time.perf_counter()
            pool.map(env.raw_terms_task, tasks, chunksize=1)
            times.append(time.perf_counter() - t0)
    return {"processus": processes, "resolutions_par_lot": 256, "secondes_par_lot": float(np.mean(times)),
            "resolutions_par_seconde": 256 / float(np.mean(times))}


def ppo_update_cost(cfg, repeat=3):
    """Durée d'une mise à jour PPO (sans les résolutions) avec des récompenses factices."""
    import torch

    from learning import ppo
    from learning.graph import build_graph
    from learning.policy import make_policy

    torch.set_num_threads(1)
    L, p = len(level_sizes(cfg)), cfg["ppo"]
    graphs = [build_graph(generate_assembly(s, cfg["generateur"])) for s in SEEDS_BENCH[:16]]
    A = torch.block_diag(*[torch.tensor(g[0], dtype=torch.float32) for g in graphs])
    X = torch.cat([torch.tensor(g[1], dtype=torch.float32) for g in graphs])
    sizes = [len(g[0]) for g in graphs]
    member = torch.zeros(16, sum(sizes))
    for b, start in enumerate(np.cumsum([0] + sizes[:-1])):
        member[b, start:start + sizes[b]] = 1
    pol = make_policy(X.shape[1], cfg["K"], cfg["politique"]["cachee"], L)
    pol.set_normalization(X.mean(0), X.std(0), 1.0 / A[A > 0].mean())
    opt = torch.optim.Adam(pol.parameters(), lr=p["lr"])
    B, G = 16, p["G"]
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        with torch.no_grad():
            logP = pol.log_probs(A, X)
            acts = torch.multinomial(logP.exp().T, G, replacement=True).T
            logp_old = (logP.gather(0, acts) @ member.T).T
        adv = ppo.advantages(torch.randn(B, G), norm="groupe")
        flat_b, flat_g = torch.arange(B).repeat_interleave(G), torch.arange(G).repeat(B)
        for _ in range(p["epochs"]):
            for mb in torch.randperm(B * G).split(p["minibatch"]):
                logP = pol.log_probs(A, X)
                logp = (logP.gather(0, acts) @ member.T).T
                ent = (-(logP.exp() * logP).sum(0) @ member.T).mean()
                b, g = flat_b[mb], flat_g[mb]
                loss = ppo.ppo_loss(logp[b, g], logp_old[b, g], adv[b, g], p["clip"]) - p["entropie"] * ent
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(pol.parameters(), p["grad_clip"])
                opt.step()
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processus", type=int, default=7)
    ap.add_argument("--autres-processus", default="", help="débits mesurés en plus, pour information")
    args = ap.parse_args()
    cfg = load_config()
    rng = np.random.default_rng(0)
    out = {"empreinte_physique": physics_hash(cfg), "tailles_mm": level_sizes(cfg)}
    out["serie_n12"] = serial_costs(cfg, 12, 6, 10, rng)
    print("n = 12 :", json.dumps(out["serie_n12"], indent=1), flush=True)
    out["serie_n5"] = serial_costs(cfg, 5, 6, 10, rng)
    print("n = 5 :", json.dumps(out["serie_n5"], indent=1), flush=True)
    out["debit"] = throughput(cfg, args.processus, rng)
    print("débit :", out["debit"], flush=True)
    out["debits_autres"] = [throughput(cfg, int(k), rng) for k in args.autres_processus.split(",") if k]
    for d in out["debits_autres"]:
        print("débit :", d, flush=True)
    out["mise_a_jour_ppo_s"] = ppo_update_cost(cfg)
    print("mise à jour PPO :", out["mise_a_jour_ppo_s"], "s", flush=True)
    it = out["debit"]["secondes_par_lot"] * cfg["ppo"]["G"] / 16 + out["mise_a_jour_ppo_s"]
    out["iteration_ppo_s"] = it
    out["iterations_ppo_en_4h"] = 4 * 3600 / it
    path = results_dir(cfg) / "bench.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"itération PPO (politique uniforme) : {it:.1f} s -> {out['iterations_ppo_en_4h']:.0f} itérations en 4 h")


if __name__ == "__main__":
    main()
