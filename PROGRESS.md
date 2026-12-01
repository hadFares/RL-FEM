# Progression de la nuit

Une entrée par tâche terminée, bloquée ou modifiée.

## Tk : titre (heure)
- Fait :
- Preuve : commande verif et dernière ligne de sa sortie
- Écarts au plan (NDxx) : quoi, pourquoi, mesure qui l'appuie

## T0 : Environnement (00:22)
- Fait : branche `nuit-ppo-gnn` créée ; consignes uploadées committées comme base ; `check_plan.py --init` (début 00:19) ; installation de torch 2.15.0+cpu (`uv add torch`) et pytest 9.2.0 (`uv add --dev pytest`).
- Preuve : `uv run python -c "import torch, skfem, gmsh, pytest" && uv run pytest -q tests/test_heat.py` → `5 passed in 0.81s`
- Écarts au plan (ND01) : T0 supposait torch et pytest installés par Fares ; ils ne l'étaient pas (`ModuleNotFoundError`). Installés avec uv, ce qui modifie `pyproject.toml` et `uv.lock`. Machine : 12 cœurs logiques, ~5,8 Go de RAM, pas de GPU (torch CPU).

## T1 : Tests préalables, temps de résolution et exposant de Tps (00:42)
- Fait : `scripts/bench.py` → `results/bench.json`. n ∈ {3, 4, 5, 6, 8}, 2 graines chacun (9 000 000+), niveaux F, G, U et 2 mélanges ; médiane de 3 appels.
- Mesures : maillage fin 0,12–0,25 s, assemblage 0,03–0,05 s, résolution 0,009–0,019 s (N_f de 3 200 à 6 400 nœuds) ; tout G : ~0,02 s au total (N ≈ N_f/18) ; tout U : ~0,01 s (13 à 37 nœuds). Évaluation de T_g aux nœuds fins : 3 à 19 ms.
- Exposant de Tps (NV03) : pente de log(t_résolution) en fonction de log(N) = **1,21** (R² 0,999) sur un même assemblage maillé de N = 301 à 19 838 nœuds ; 1,17 sur les mesures standard avec N ≥ 500 ; temps total (maillage + assemblage + résolution) : 0,95. La récompense garde 3/2, comme demandé.
- Bilan d'énergie : écart relatif max 5,5e-12 sur les 50 résolutions.
- Preuve : `uv run pytest -q tests/acceptance/test_resultats.py -k bench` → `1 passed, 3 deselected`
- Écarts au plan (ND02) : `tests/acceptance/_reference.py` modifié. `basis.probes` y était appelé en un seul bloc, ce qui alloue un tableau (2, triangles, points) : 0,78 Go et 0,53 Go pour les actions mélangées des graines 10000001 et 10000002, exactement les deux cas qui ont échoué par manque de mémoire lors du premier passage de test_env (il reste ~2,4 Go allouables sur la machine). L'appel est maintenant fait par paquets de 256 points : calcul identique, mémoire bornée (test_env : 12 passed en 6,7 s).
- Écart (ND03) : `src/env.py` n'utilise pas `probes` mais une interpolation P1 maison (localisation pièce par pièce par arbre k-d, coordonnées barycentriques), pour la même raison ; elle est vérifiée contre la référence par test_env (rel 1e-6).
