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
