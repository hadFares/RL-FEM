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

## T1. L niveaux de maillage

- `src/mesh.py` : les tailles viennent de `config["niveaux"]["tailles_mm"]` (`level_sizes`,
  vérifiées par `check_sizes` : strictement croissantes, au moins deux) ; `build_mesh(assembly,
  levels, sizes)`. Niveau 0 = le plus fin = référence (`REFERENCE_LEVEL`). « Un nœud » n'est
  qu'une taille plus grande que le domaine, en dernier ou absente. Les constantes FINE / COARSE /
  ONE_NODE et `LEVEL_SIZES` sont supprimées (des alias auraient été trompeurs : le niveau 1 vaut
  maintenant 2 mm au lieu de 5 mm).
- `src/exhaustive.py` : `all_actions(n, L)`, `action_index(levels, L)` en base L.
- `src/policy.py` : `rho` sort L scores, P de forme (L, n) ; `src/train.py` enregistre L dans
  `model.pt` ; `src/train.py` et `src/evaluate.py` bouclent sur les niveaux (`frac_0` à
  `frac_{L-1}`, `uniforme_0` à `uniforme_{L-1}`) au lieu de F / G / U.
- À ce stade, la physique et la récompense restent celles de la v2 (T2 les remplace).
- Supprimés (reposaient sur les tables v2 à 3 niveaux, sans objet en v3) : `src/calibration.py`
  (règle de β de la nuit 1 ; T7 écrit la calibration v3), `scripts/analyse_v2.py`,
  `scripts/diagnostic_suivi.py`, `scripts/ecarts_apparies.py`, `scripts/gradient_exact.py`,
  `scripts/tables_entrainement.py`, `tests/acceptance/test_resultats.py` (formats de résultats
  de la nuit 1). `scripts/bench.py` est adapté au minimum (T4 l'étend). Les scripts non suivis
  de `plots/` (Fares) ne sont pas touchés ; ils utilisent l'ancienne interface.
- Tests adaptés : niveaux par indice dans `test_env_unitaire`, `test_heat`, `test_v2`,
  `test_evaluate`, `acceptance/test_env`, `acceptance/test_exhaustif`, `acceptance/_reference`.
- Vérifications ajoutées (`tests/test_niveaux.py`, `tests/acceptance/test_graph_policy.py`,
  `tests/acceptance/test_ppo.py`) :
  - ✔ `action_index(all_actions(n, L)[k], L) == k` pour L ∈ {3, 5, 8} ;
  - ✔ P de forme (L, n), colonnes de somme 1, |P − 1/L| < 0,01 à l'initialisation (L = 3, 5, 8) ;
  - ✔ équivariance par permutation pour L = 5 (et traitement par blocs diagonaux) ;
  - ✔ `joint_logprob` à L = 5 égal au calcul direct (à 1e-12) ;
  - ✔ bandit synthétique à 5 niveaux (seuils −1,5 / −0,5 / 0,5 / 1,5, classes de 17 à 26 %) :
    précision 0,84 et 0,82 (graines 0 et 1, 150 itérations) ; seuil du test 0,7 (hasard 0,2).
    300 itérations ne font pas mieux (0,79 et 0,76) ;
  - ✔ tailles strictement croissantes, niveau 0 = plus petite taille = référence.
- `uv run pytest -q` : 57 réussis (81 s).

## T2. Physique : composants et convection variable

- `src/assembly.py` : `Plate` sans `q` ; `Component` (rectangle, puissance, T_crit, plaque
  porteuse) ; `Assembly` porte ses composants et l'écoulement (`h0`, `s0`, `flow_angle`, `x0`)
  à la place de h et du T_crit unique ; `upstream_corner` donne x0 (coin le plus en amont).
- `src/heat.py` : h(s) = h0 (1 + s/s0)^(−1/2) évalué aux points de quadrature (`w.x` dans les
  formes, faces et tranche) ; q par triangle au prorata exact des aires (intersection
  triangle–rectangle par Sutherland-Hodgman vectorisé, `triangle_rect_overlap`) ;
  `heat_balance` intègre les pertes avec le même h aux mêmes points.
- `src/env.py` réécrit : référence (tout au niveau 0) avec les nœuds de référence de chaque
  composant et M_j^f ; termes bruts d'une action (N, Err en K, M_j^g) ; Tps, Err relatif, Seuil
  (moyenne sur les composants, T_crit par composant) et r s'en déduisent pour tous poids
  (`reward_terms`, `combine`). Références sur disque dans
  `results/cache/v3_<empreinte>/fine/<graine>_<empreinte de l'assemblage>.npz`.
- `src/generator.py` : le générateur v3 (composants, seuils, écoulement, plages lues dans
  `config["generateur"]`) est écrit dès T2, parce que l'ancien ne pouvait plus construire un
  `Assembly` (plus de `q` par plaque). T3 garde ses vérifications, sa figure et ses mesures.
- `src/graph.py` : version provisoire (grandeurs v2 recalculées à partir des composants), T6 la
  remplace ; les grandeurs « tout U » de la v2 sont supprimées. `src/exhaustive.py` passe aux
  termes bruts.
- `src/train.py`, `src/evaluate.py`, `scripts/bench.py`, `scripts/graphes.py` (chaîne v2) ne
  s'exécutent plus : T3, T4, T10 et T11 les réécrivent.
- Tests : `tests/test_physique_v3.py` (nouveau), `tests/test_heat.py`,
  `tests/test_env_unitaire.py`, `tests/acceptance/test_env.py` et `_reference.py` (récompense v3
  de référence indépendante, interpolation par `basis.probes`), `test_exhaustif.py` (n = 2),
  `test_graph.py`, `test_graph_policy.py` (la permutation des plaques renumérote aussi
  `component.plate`). Supprimés : `tests/test_v2.py` (options de la v2 ; le test des avantages
  par assemblage passe dans `acceptance/test_ppo.py`), `tests/test_evaluate.py` (mesures de la
  nuit 1 sur tables exhaustives, réécrites en T11), `tests/acceptance/test_garde.py` (valeurs de
  `config/nuit.json` ; graines et points validés sont dans `test_config.py`, le diamètre en T3).
- Vérifications :
  - ✔ puissance injectée = Σ P_j à 1e-12 (relatif) pour chaque niveau uniforme et 10 actions
    mélangées, « un nœud » compris (2 assemblages) ; écarts mesurés 1e-16 à 4e-14 ;
  - ✔ bilan injecté = faces + tranche à 1e-10 ; écarts mesurés 1e-16 à 2e-13 ;
  - ✔ cas de contrôle (un composant couvrant exactement une plaque, s0 = ∞) : même champ que
    l'ancienne formulation, gardée dans le test, à 1e-10 × échauffement, niveaux 0, 2 et 4 ;
  - ✔ tout au niveau 0 : r = −α exactement (égalité stricte) ;
  - ✔ Err(tout l) croît avec l : 80 paires sur 80 (100 %, seuil 90 %), sur 20 assemblages ;
  - ✔ N(tout l) décroît strictement avec l sur les 20 assemblages ;
  - ✔ récompense égale à l'implémentation de référence indépendante (rel. 1e-6) ;
  - autres : intersection triangle–rectangle exacte sur cas connus et contre Monte-Carlo,
    h décroissant le long de l'écoulement et égal à h0 en x0, plaque quasi isotherme conforme
    au bilan global, T = T_∞ sans composant.
- Figure `plots/v3_exemple.py` → `figures/v3/exemple_assemblage.png` (graine 1 : 11 plaques,
  5 composants ; Err tout au niveau 3 = 0,32 K).
- 📏 Plaques où deux niveaux voisins donnent le même nombre de nœuds (actions uniformes,
  graines d'entraînement 0 à 19, 230 plaques) : **0 %** pour chacune des 4 paires de niveaux.
  Les côtés de plaque (≥ 10 mm) dépassent toujours la taille 8 mm.
- Coût d'une résolution v3 à n = 11–12 (termes bruts compris) : référence 0,6–0,7 s ; tout
  niveau 1 0,17–0,21 s ; niveau 2 0,08–0,09 s ; niveaux 3–4 0,05–0,07 s ; actions mélangées
  0,07–0,30 s.
- `uv run pytest -q` : 59 réussis (89 s).

## T3. Générateur v3

- Le générateur lui-même est écrit en T2 (voir plus haut) : géométrie v2 inchangée (domaine
  100 × 100 mm, côtés ≥ 10 mm, contacts ≥ 5 mm), n dans [10, 12], catalogue de matériaux v2 ;
  T_∞ ; composants (nombre, côtés entiers, puissance log-uniforme, plaque non isolante tirée au
  hasard, à ≥ 1 mm des bords, sans chevauchement) ; ΔT_crit par composant ; écoulement (angle,
  h0, s0). Ordre des tirages : géométrie, matériaux, T_∞, composants, écoulement. Changer une
  plage de puissance, de ΔT_crit ou de s0 ne décale pas les autres tirages (un tirage uniforme
  par valeur) ; changer le nombre de composants les décale.
- Vérifications (`tests/test_generateur.py`, fixture de session `tests/conftest.py`) :
  - ✔ 300 assemblages générés sans erreur ; même graine → même assemblage (repr identique) ;
  - ✔ plages respectées (n, nombre et côtés des composants, puissances, ΔT_crit, T_∞, h0, s0,
    angle) ; plaques dans le domaine, sans chevauchement, contacts ≥ 5 mm ;
  - ✔ composants dans leur plaque, à ≥ 1 mm des bords, sans chevauchement, jamais sur un isolant ;
  - ✔ diamètre ≤ K = 11 sur les 2 000 assemblages d'entraînement et les 100 de test.
- `scripts/graphes.py` → `results/v3/graphes.json` (2 000 assemblages d'entraînement) :
  diamètre max **10** (répartition 3 : 2, 4 : 155, 5 : 634, 6 : 746, 7 : 354, 8 : 88, 9 : 19,
  10 : 2) ; n = 10 / 11 / 12 : 651 / 654 / 695 ; 2 à 8 composants, 10 068 au total.
- Figure `plots/v3_generateur.py` → `figures/v3/generateur.png`.
- 📏 Temps moyen de génération : **13 ms** (médiane 9 ms, max 106 ms ; la géométrie en prend
  12 ms).
- `uv run pytest -q` : 64 réussis (125 s ; tests du générateur : 5 réussis, 32 s, dont ~27 s pour
  générer les 2 100 assemblages de la fixture).
