# Journal de la v3 (branche `complexification-modele`)

Plan suivi : `docs/plan_complexification.md`. Une entrée par tâche terminée : ce qui a été fait,
sortie des vérifications, mesures. Chaque écart au plan reçoit un identifiant **NDxx**, repris
dans le tableau ci-dessous et dans le rapport (`docs/rapport_v3.md`).

## Écarts au plan

| id | tâche | écart | raison, mesure |
|---|---|---|---|

## T0. Préalables (1er décembre 2026)

- Branche `complexification-modele`. L'index contenait exactement le retrait du dispositif de la
  nuit (suppression de `CLAUDE.md`, `PLAN.json`, `scripts/check_plan.py`,
  `.claude/hooks/stop_check.sh`, `.claude/settings.json`, modification de `.gitignore`), rien
  d'autre : committé seul (`f507364 chore: retrait du dispositif de la nuit`).
- Fichiers non suivis présents au départ et laissés hors de git : `docs/plan_complexification.md`,
  `docs/reformulation_probleme.md`, `plots/` (scripts de Fares), `results/v2/graine1/` (sorties
  de la seconde graine v2, hors du plan).
- Suite de tests au départ (`uv run pytest -q`) : **51 réussis**, 1 avertissement, 71 s.
- Machine : AMD Ryzen 5 5500U, 6 cœurs / 12 fils, 6 Go de mémoire.
- `config/v3.json` : valeurs de la section 1 du plan. Bonus d'entropie 0,2 × ln 3 / ln 5 = 0,1365.
- `src/config.py` : lecture de la configuration (`config/v3.json`, ou `MAILLAGE_CONFIG`) et
  **empreinte physique** = sha1 (10 caractères) du générateur, des tailles de maille et de la
  version du solveur (`SOLVER_VERSION`). Tous les caches de la v3 vont dans
  `results/cache/v3_<empreinte>/` ; les caches v2 de `results/cache/` ne sont pas relus.
  Empreinte de départ : `21dc6b516e`. Test : `tests/test_config.py` (l'empreinte change avec le
  générateur, les tailles ou n, pas avec les poids de la récompense).
- Sorties : `results/v3/`, `figures/v3/`.
- Mesure préalable du coût d'une résolution avec le code v2, n = 12 (graines 1 à 3, ~5 800 mm²) :

  | taille | N | maillage | assemblage | résolution |
  |---|---|---|---|---|
  | 1 mm | ~7 100 | 0,32 à 0,45 s | 0,07 à 0,08 s | 0,027 s |
  | 2 mm | ~2 000 | 0,10 s | 0,02 s | 0,005 s |
  | 4 mm | ~600 | 0,04 s | 0,01 s | 0,002 s |
  | 8 mm | ~220 | 0,03 s | 0,005 s | 0,0006 s |
  | un nœud | ~55 | 0,02 s | 0,004 s | 0,0002 s |

  Le maillage Gmsh domine. L'algorithme Delaunay (5) au lieu de Frontal-Delaunay (6) ne gagne
  que ~20 % et donne 11 % de nœuds en plus ; garder la session Gmsh ouverte ne gagne presque
  rien (0,32 contre 0,375 s en fin). Le mailleur reste celui de la v2.
