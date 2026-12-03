# Journal de la v3 (branche `complexification-modele`)

Plan suivi : `docs/plan_complexification.md`. Une entrée par tâche terminée : ce qui a été fait,
sortie des vérifications, mesures. Chaque écart au plan reçoit un identifiant **NDxx**, repris
dans le tableau ci-dessous et dans le rapport (`docs/rapport_v3.md`).

## Écarts au plan

| id | tâche | écart | raison, mesure |
|---|---|---|---|
| ND01 | T4 | PPO : G = 8 tirages par assemblage au lieu de 16 (mini-lots de 64 gardés) | règle de T4 : 1 581 itérations en 4 h avec G = 16 (9,1 s par itération, 7 processus, politique uniforme) ; avec G = 8, ~4,6 s, ~3 100 itérations |
| ND02 | T5 | 10 processus de calcul au lieu de 7 (la règle sur G reste jugée à 7 ; à 10, G = 16 donnerait encore moins de 2 000 itérations en 4 h) | oracle 3 fois plus cher que prévu (2 000 résolutions par oracle à n = 12) ; débit mesuré en T4 : 35,3 résolutions/s avec 10 processus, 29,6 avec 7, 31,9 avec 12 |
| ND03 | T7 | plausibilité : ΔT_crit tiré dans [15, 40] K au lieu de [15, 60] K (un seul ajustement, la plage de puissance est gardée) | au départ, 19,0 % des composants dépassent (20 % requis) et 9,3 % sont à moins de 5 K (15 % requis) ; aucune mise à l'échelle de la puissance (0,2 à 5 fois) ne satisfait les trois critères : la part à 5 K plafonne à 15,2 % (facteur 2,15), où le 95e centile de ΔT_f vaut 233 K (> 200) ; après ajustement (recalculé) : 28,7 % et 15,05 % |
| ND04 | T6 | densité de puissance maximale et indicateur de danger P/(2 h̄ A ΔT_crit,min) passés en log1p | valeurs brutes très étalées (densités de 500 à 750 000 W/m²) ; transformation monotone, 0 reste 0 sans composant |
| ND05 | T7 | branche poussée sur `origin` le 1er décembre à 21h37 (commits jusqu'à T6), alors que le plan dit de ne jamais pousser | demande explicite de l'utilisateur ; `main` n'est pas touché |
| ND06 | T10 | budget PPO : 120 min au lieu de 4 h (6 000 itérations au plus) ; PPO tourne en même temps que l'oracle du test au début | Fares demande que tout soit terminé dans 3 à 4 h (00:00) ; la règle « pas d'apprentissage » (1 500 itérations) risque de ne pas être atteinte |
| ND07 | T9 | imitation sur les 50 assemblages de calibration de T7, dont l'action de l'oracle est déjà calculée (35 apprentissage, 5 arrêt précoce, 10 tenus à l'écart), au lieu de 350 assemblages d'entraînement | 350 oracles = ~700 000 résolutions (~4 h) ; même la variante à départ unique (~75 min) ne tenait plus dans le délai ; la règle « < 30 % → revoir les entrées » n'est pas appliquée (pas le temps de refaire T6) |
| ND08 | T11 | politique aléatoire : 16 tirages par assemblage au lieu de 64 | délai |
| ND09 | T8, T11 | oracle sur le test avec les départs uniformes 1, 2, 3 (+ l'action de la GNN en T11) au lieu des 5 | délai : l'oracle complet du test aurait demandé ~2 h de plus ; sur les 50 assemblages de calibration, {1, 2, 3} retrouve l'oracle complet dans 98 % des cas, perte moyenne 0,01 % de la marge ({1, 3} : 88 %, 0,23 % ; {1} seul : 74 %, 0,56 %) |
| ND10 | T10 | relance 1 de PPO (règle « pas d'apprentissage ») à l'itération 1 500 : politique neuve, lr = 1e-3 au lieu de 3e-4 | à l'itération 1 500, r déterministe sur les 50 assemblages de suivi = −0,362, moins bien que le meilleur uniforme (−0,264) ; relance à 72,7 min cumulées, il reste ~47 min de budget (ND06) |
| ND12 | T9 complète | après le rapport : cibles par descente à départ unique (niveau 1) au lieu de l'oracle complet ; tenus à l'écart = les 50 assemblages de calibration de T7 (actions de l'oracle complet lues dans `calibration.json`) au lieu de 50 graines d'entraînement ; arrêt précoce sur le r de l'argmax (graines 0 à 49) au lieu de l'entropie croisée ; pertes douces et regret en plus de l'entropie croisée ; courbe d'apprentissage | départ unique : 74 % d'oracles exacts, 99,4 % de la marge, ~430 résolutions au lieu de ~1 900 ; tenus à l'écart : 50 résolutions au lieu de ~100 000 pour un oracle sur 50 graines d'entraînement ; voir la section « T9 complète » |
| ND11 | T10 | seconde relance « pas d'apprentissage » (erreur de mise en œuvre : la règle se redéclenchait à l'itération 1 500 de chaque entraînement, même avec lr déjà à 1e-3) ; la politique du deuxième entraînement est perdue ; le troisième entraînement (lr 1e-3) reçoit 25 min de plus (budget 145 min au lieu de 120) | à 117,7 min, deuxième entraînement à r déterministe −0,317 sur le suivi ; sans ces 25 min, le modèle final n'aurait eu que ~70 itérations ; règle corrigée dans `src/train.py` (une seule fois) |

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

## T4. Mesure des coûts

- `scripts/bench.py` réécrit → `results/v3/bench.json`. Assemblages de mesure : graines
  9 000 000 et suivantes (hors des plages v3), 6 assemblages × (une référence, chaque niveau
  uniforme, 10 actions mélangées) à n = 12 et à n = 5 ; débit sur des lots de 16 assemblages ×
  16 actions mélangées (une itération PPO à politique uniforme), références déjà sur disque.
- Le profil d'une résolution (n = 12, actions mélangées) montrait Gmsh `generate` à 57 % du temps.
  Deux changements, sans effet sur la physique :
  - **Gmsh sans lissage final** (`Mesh.Smoothing = 0`) : maillage 35 % plus rapide, même nombre
    de nœuds, qualité moyenne des triangles 0,968 au lieu de 0,975 (4 assemblages × 6 actions).
    Delaunay (5) + sans lissage serait 2 fois plus rapide mais donne 9 % de nœuds en plus et une
    qualité de 0,911 : écarté. `SOLVER_VERSION` passe à v3.1 (nouvelle empreinte des caches).
  - les nœuds de chaque plaque du maillage grossier ne sont plus calculés (inutiles pour les
    termes ; ~10 ms par résolution).
- Mesures après ces changements (moyennes, un processus) :

  | | n = 12 | n = 5 |
  |---|---|---|
  | référence fine | 0,30 s | 0,26 s |
  | tout niveau 1 / 2 / 3 / 4 | 0,110 / 0,059 / 0,045 / 0,044 s | 0,082 / 0,041 / 0,038 / 0,028 s |
  | action mélangée (N moyen) | 0,121 s (1 939 nœuds) | 0,091 s (1 395) |

  Avant : référence 0,59 s, action mélangée 0,197 s à n = 12.
- Débit en parallèle (actions mélangées, n = 10–12) : **29,6 résolutions/s avec 7 processus**
  (35,3 avec 10, 31,9 avec 12, pour information ; 20,1 avec 7 avant les changements). Le gain du
  parallélisme est ~3,6 pour 7 processus (6 cœurs physiques, portable).
- Mise à jour PPO seule (GNN K = 11, 64 neurones, B = 16, G = 16, 4 passes, mini-lots de 64,
  un fil) : 0,47 s.
- **Règle sur G** : une itération à G = 16 coûte 256 / 29,6 + 0,47 = 9,1 s, soit **1 581
  itérations en 4 h < 2 000** → **G passe à 8 (ND01)**. Les mini-lots restent à 64 (2 par passe) :
  la règle ne change que G. Itération à G = 8 : ~4,3 + ~0,25 = ~4,6 s, ~3 100 itérations en 4 h
  (les tirages deviennent moins chers si la politique se concentre sur des niveaux grossiers).
- 📏 Projections (débit 29,6 /s pour n = 10–12, ~40 /s pour n = 5 ; oracle supposé à ~1 000
  résolutions nouvelles par assemblage et par réglage de poids, à mesurer en T5) :

  | étape | volume | durée projetée |
  |---|---|---|
  | T5, validation de l'oracle | 20 × 3 125 actions à n = 5 | ~26 min |
  | T7, par tour | 100 références ; oracle 50 assemblages × 9 réglages (~270 000 résolutions si 40 % sont partagées entre réglages) ; H1 et H2 (~12 000) | ~2,6 h |
  | T8 | 2 100 références ; oracle sur 100 assemblages de test (~100 000) | ~1 h |
  | T9 | oracle sur 350 assemblages (~350 000) | ~3,3 h (budget 1 h 30 : à revoir en T5) |
  | T10 | G = 8 : ~4,6 s par itération | 4 h (budget atteint vers ~3 100 itérations) |
  | T11 | départs GNN de l'oracle (~30 000), aléatoire (6 400), H1, H2 | ~20 min |

  L'oracle est le poste critique : T5 mesure son coût réel et cherche à le réduire sans changer
  sa définition (arrêt d'une descente qui rejoint le chemin d'une autre, cache partagé).
- `uv run pytest -q` : 64 réussis (119 s).

## T5. Oracle et bases de comparaison

- `src/oracle.py` :
  - `Evaluator` : termes bruts par (assemblage, action), en mémoire et sur disque
    (`results/cache/v3_<empreinte>/termes/<graine>_<empreinte de l'assemblage>.pkl`, fusionnés à
    l'écriture), calculés en parallèle par paquets de 24 actions ; Tps, Err, Seuil et r s'en
    déduisent pour n'importe quels poids ;
  - `run_oracle` : descente plaque par plaque (meilleur des n (L − 1) voisins s'il améliore r de
    plus de 1e-12), départs = les L actions uniformes (+ l'action de la GNN si fournie), meilleure
    action trouvée. Toutes les descentes (assemblages × réglages × départs) avancent ensemble par
    tours, et les voisins manquants sont calculés en un lot. Une descente qui arrive sur une action
    déjà visitée par une autre (même assemblage, même réglage) s'arrête : la suite serait identique.
- `src/baselines.py` (aucune n'utilise la solution fine) :
  - uniformes ; **H1** (a sur les plaques à composant, b sur leurs voisines sans composant, c
    ailleurs : 125 réglages) ;
  - **H2** : résolution « tout au dernier niveau » (un nœud) ; T̂_j = maximum du champ grossier aux
    4 coins et au centre du composant ; score d'une plaque = plus petite marge T_crit,j − T̂_j (+∞
    sans composant) ; densité = puissance portée / aire ; niveau l_chaud si score ≤ t_m ou densité
    ≥ t_d, l_froid sinon. Grille : t_m ∈ {désactivé, 0, 5, 15, 40} K, t_d ∈ {désactivé, quartiles
    25/50/75 % des densités des plaques porteuses des assemblages de calibration}, l_chaud < l_froid
    (10 paires) : 200 réglages. Le coût de la résolution grossière est compté à part ;
  - aléatoire : 64 tirages par assemblage, graine dérivée de celle de l'assemblage.
- **Validation contre l'exhaustif** (`scripts/valider_oracle.py` → `results/v3/validation_oracle.json`) :
  20 assemblages à n = 5 (graines [700000, 700020), générateur v3 avec n = 5), L = 5, 3 125 actions
  chacun : 62 500 résolutions en 1 337 s (7 processus, 47 résolutions/s). L'oracle relit les tables
  pour les 9 réglages de la grille de T7, sans nouvelle résolution.
  - ✔ réglage de départ (β = 30, γ = 2) : **100 % de la marge exhaustive**, **optimum exact dans
    100 % des cas** (seuils 90 % et 70 %). Sur les 9 réglages : au moins 99,9 % de la marge et
    optimum exact dans au moins 95 % des cas (19/20 pour β = 100, γ = 2 ou 10). Les mouvements à
    deux plaques ne sont pas nécessaires.
  - à n = 5 : meilleur uniforme = niveau 2 ; r(optimum) = −0,0885 contre −0,1452, marge
    relative 0,39.
- 📏 Résolutions par oracle (un réglage) : **334 à n = 5** (4,3 pas par descente) ; **2 000 à
  n = 12** (de 1 503 à 2 490 ; 16 assemblages hors des plages v3, graines 9 000 000 à 9 000 015 ;
  9,8 pas en moyenne, 17 au plus ; 1,6 optimum local distinct par assemblage). Les descentes ne se
  rejoignent presque jamais avant la fin (80 descentes actives sur 80 jusqu'au 5e tour). Ces
  32 000 résolutions ont pris 651 s avec 7 processus (49 résolutions/s : les actions de l'oracle
  sont plus grossières que des tirages uniformes). Chaque départ uniforme seul donnerait l'action
  de l'oracle dans 75 à 88 % des cas (perte moyenne de r de 0,0002 à 0,001).
  La mesure prévue sur les 8 autres réglages à n = 12 a été arrêtée : T7 mesure ce partage sur ses
  propres assemblages au lieu de dépenser ~1 h de calcul sur des assemblages jetables.
- Projections recalées (oracle à 2 000 résolutions, ~58 résolutions/s avec 10 processus) : T7,
  par tour, 50 × 9 oracles moins le partage entre réglages, **2 à 4 h** ; T8, 100 oracles,
  ~1 h ; T9, 350 oracles, ~3,4 h, au-dessus du budget de 1 h 30 : à trancher en T9 (ND).
  D'où ND02 : 10 processus au lieu de 7.
- Tests (`tests/test_oracle.py`) : récompense séparable → optimum global depuis tous les départs ;
  récompense aléatoire → points finaux égaux à une descente écrite directement, optima locaux, le
  meilleur gardé ; départ supplémentaire utilisé ; grille de poids ; règles H1 et H2 ; tirages
  aléatoires reproductibles ; ✔ critères de validation relus dans le fichier de résultats.

## T6. Entrées de la GNN

- `src/graph.py` : supprimés « source », « log1p_q », « puissance_W » et les globales liées
  (log h, ΔT_crit unique, danger global). 24 grandeurs, aucune ne demande de résolution :
  - par plaque (19) : géométrie et contacts (7), matériau (log k, e, log ke) ; nombre de
    composants, puissance totale, puissance maximale, log1p de la densité de puissance maximale ;
    log du h moyen sur la plaque (grille 8 × 8) et position moyenne dans l'écoulement
    s(centre) / 100 mm ; log du Biot local avec ce h moyen ; plus petit ΔT_crit,j de ses
    composants et log1p de l'indicateur de danger P_plaque / (2 h̄ aire ΔT_crit,min), tous deux 0
    sans composant (ND04 pour les log1p) ;
  - globales (5) : n, puissance totale, nombre de composants, log h0, s0.
  « Plus petite marge au seuil de ses composants » est lue comme le plus petit
  ΔT_crit,j = T_crit,j − T_∞ : c'est la marge connue sans résolution.
- Vérifications :
  - ✔ pas de NaN ni d'infini sur les 2 000 assemblages d'entraînement
    (`tests/test_graph.py::test_entrees_finies_sur_le_jeu_d_entrainement`) ;
  - ✔ équivariance conservée (`tests/acceptance/test_graph_policy.py` : grandeurs indépendantes
    de la numérotation, composants renumérotés avec leur plaque ; P permutée comme les plaques ;
    blocs diagonaux) ;
  - grandeurs recalculées à la main (Biot, puissances, danger, ΔT_crit minimal) ; h moyen à 2e-3
    près d'une grille 200 × 200.

## T7. Calibration et critère de passage

- `src/calibration.py`, sur les seuls assemblages de calibration (graines [500000, 500100)) ;
  le jeu de test n'est pas lu. Durée : 20:08 → 23:09 (3 h), presque toute pour l'oracle sur
  9 réglages × 50 assemblages : 440 800 résolutions en 10 736 s (41 /s, 10 processus). Un
  réglage seul demande ~1 900 résolutions par assemblage : les 9 réglages en partagent ~49 %.
  Résultats : `results/v3/calibration.json`, `results/v3/calibration.log`.
- **Étape 1, plausibilité** (100 assemblages, 505 composants) :
  - au départ : ΔT_f médian 30,7 K ✔, 95e centile 108,7 K ✔ ; 19,0 % des composants au-dessus
    de leur T_crit ✘ (20 à 50 %) ; 9,3 % à moins de 5 K ✘ (≥ 15 %) ;
  - **ajustement (ND03)** : ΔT_crit tiré dans [15, 40] K au lieu de [15, 60] K. La plage de
    puissance est gardée : aucune mise à l'échelle des puissances (0,2 à 5 fois, calcul exact par
    linéarité) ne satisfait les trois critères (la part à 5 K plafonne à 15,2 % pour un facteur
    2,15, où le 95e centile de ΔT_f vaut 233 K > 200). Prévu par le calcul et vérifié en
    recalculant les références : **28,7 %** au-dessus, **15,05 %** à moins de 5 K, ΔT_f inchangé.
    Un ajustement sur les 3 permis.
- **Étape 2, poids** (50 premiers assemblages ; oracle à départs uniformes) :

  | (β, γ) | marge relative | part du seuil | niveaux de l'oracle 0 / 1 / 2 / 3 / 4 | meilleur uniforme | admissible |
  |---|---|---|---|---|---|
  | (10, 2) | 0,398 | 0,52 | 0,7 / 13,6 / 30,9 / 37,6 / 17,2 % | 2 | non (niveau 0) |
  | (10, 10) | 0,620 | 0,20 | 2,2 / 17,1 / 30,7 / 31,2 / 18,9 % | 1 | non |
  | **(10, 30)** | **0,647** | **0,53** | **4,0 / 19,2 / 29,2 / 30,3 / 17,2 %** | **1** | **oui** |
  | (30, 2) | 0,462 | 0,26 | 3,8 / 21,2 / 33,4 / 30,1 / 11,4 % | 2 | non (seuil) |
  | (30, 10) | 0,497 | 0,23 | 4,2 / 25,0 / 31,4 / 27,9 / 11,4 % | 1 | non (seuil) |
  | (30, 30) | 0,560 | 0,57 | 5,6 / 27,0 / 31,2 / 24,7 / 11,4 % | 1 | oui |
  | (100, 2) | 0,380 | 0,03 | 9,3 / 31,0 / 32,8 / 19,2 / 7,6 % | 1 | non (seuil) |
  | (100, 10) | 0,400 | 0,23 | 10,0 / 32,8 / 30,9 / 19,1 / 7,3 % | 1 | non (seuil) |
  | (100, 30) | 0,473 | 0,52 | 11,1 / 34,7 / 29,2 / 17,1 / 8,0 % | 1 | oui |

  **Retenu : β = 10, γ = 30** (plus grande marge relative parmi les 3 admissibles), selon la règle
  écrite à l'avance ; la contrainte sur les niveaux n'a pas eu à être retirée. β et γ passent donc
  de (30, 2) à (10, 30). Avec ce réglage : r̄(oracle) = −0,098, r̄(meilleur uniforme = niveau 1,
  2 mm) = −0,279 ; marge 0,180 = Tps 0,095 + Err −0,010 + Seuil 0,096 (53 %) : l'oracle échange un
  peu d'erreur contre beaucoup de temps et un meilleur seuil. r̄ de chaque uniforme : −1,000 /
  −0,279 / −0,475 / −0,896 / −2,465.
- **Étape 3, critère de passage** (mêmes 50 assemblages, β = 10, γ = 30) :
  - H1 réglé : (1, 2, 3) (2 mm sur les plaques à composant, 4 mm sur leurs voisines, 8 mm
    ailleurs) : r̄ = −0,2348, **24,3 %** de la marge ;
  - H2 réglé : t_m = 5 K, t_d = 463 W/m² (1er quartile), niveaux 1 / 2 : r̄ = −0,2327,
    **25,5 %** de la marge ; la résolution grossière coûte Tps = 7e-4 ;
  - ✔ (a) marge relative 0,647 ≥ 0,40 ; ✔ (b) la meilleure base (H2) prend 25,5 % < 50 %.
    **Critère réussi au premier tour** : le générateur n'est pas modifié au-delà de ND03.
- **Gel** : `config/v3.json` reçoit β = 10, γ = 30, ΔT_crit ∈ [15, 40] K et
  `"gel": {"apres": "T7", "empreinte_physique": "bde915c09e", "critere_de_passage_reussi": true}`.
  À partir d'ici, ni le générateur, ni les poids, ni le jeu de test ne changent.
- **Validation de l'oracle refaite pour la configuration gelée** (n = 5, ΔT_crit ∈ [15, 40]) : les
  champs (N, Err, M^g) ne dépendent pas de T_crit et changer la plage de ΔT_crit ne décale aucun
  tirage ; les termes déjà calculés ont donc été recopiés (vérifié : assemblages identiques hormis
  T_crit, 12 actions recalculées identiques à 0,0 près). Réglage (10, 30) : **99,96 % de la
  marge, optimum exact 19 fois sur 20** ; les 9 réglages : ≥ 99,96 % et ≥ 95 %. L'ancienne
  validation est gardée dans `validations_precedentes`. Le test vérifie maintenant que la
  validation porte sur la configuration en vigueur.
- Tests : `tests/test_calibration.py` (configuration gelée et cohérente avec la calibration ;
  règle des poids appliquée telle qu'écrite ; critère cohérent).

## T8. Références fines et oracle sur le test

- `scripts/oracle_test.py` : références fines des 2 000 assemblages d'entraînement et des 100 de
  test (158 s, 10 processus), puis oracle aux poids gelés sur les 100 assemblages de test.
- Premier lancement avec les 5 départs uniformes : arrêté après le premier tour (21 920
  résolutions, 10 min) quand le délai de 3 à 4 h a été fixé ; l'oracle complet aurait demandé
  ~2 h de plus. Relancé avec les départs uniformes **1, 2, 3 (ND09)** : sur les 50 assemblages
  de calibration, ces trois départs retrouvent l'oracle complet dans 98 % des cas, avec une perte
  moyenne de 0,01 % de la marge (mesure sur le cache, sans résolution). Le départ « action de la
  GNN » est ajouté en T11.
- 📏 90 895 résolutions nouvelles en 2 074 s (PPO tournait en même temps), 15 tours, **1 043
  résolutions par oracle** à 3 départs. r̄(oracle) sur le test = **−0,0998**. Départ gagnant :
  niveau 1 pour 71 assemblages, niveau 3 pour 17, niveau 2 pour 12.
- Sorties : `results/v3/oracle_test.json` (action, r, départ gagnant de chaque assemblage),
  `results/v3/oracle_test.log`. Les termes sont dans le cache, relus par T11.

## T9. Imitation de l'oracle (version réduite, ND07)

- Faute de temps (ND07), pas d'oracle sur 350 assemblages d'entraînement (~700 000 résolutions,
  ~4 h). `src/imitation.py --source calibration` reprend les 50 assemblages de calibration de T7,
  dont l'action de l'oracle aux poids gelés est déjà dans `results/v3/calibration.json` : 35 pour
  l'apprentissage, 5 pour l'arrêt précoce (entropie croisée de validation), 10 tenus à l'écart.
  Mêmes entrées, même GNN (K = 11, 64 neurones), normalisation sur les 2 000 assemblages
  d'entraînement ; Adam, lr 1e-3, lots de 16, patience 40 époques. Durée : ~1 min de calcul.
  Le mode complet (`--source entrainement`, avec `--depart-unique` pour des cibles 5 fois moins
  chères) est dans le code mais n'a pas été lancé.
- 📏 Résultats (`results/v3/imitation/imitation.json`) :

  | | perte de validation (ln 5 = 1,61) | part de la marge, 10 tenus à l'écart | plaques égales à l'oracle | assemblages égaux à l'oracle |
  |---|---|---|---|---|
  | avec graphe | 1,43 (époque 12 sur 53) | **−652 %** (r = −1,45) | 30 % | 0 / 10 |
  | sans graphe | 1,34 (époque 82 sur 123) | **−94 %** (r = −0,45) | 33 % | 0 / 10 |

  Sur leurs propres assemblages d'apprentissage : −266 % et −66 % de la marge.
- Lecture : avec 35 exemples, le réseau n'apprend presque rien (perte à peine sous celle de la loi
  uniforme), et l'argmax d'une loi presque plate place le niveau 0 sur quelques plaques, ce qui
  fait exploser Tps. Cette version réduite **ne donne ni référence supervisée ni plafond de
  représentation** ; elle ne permet aucune conclusion sur les entrées ou sur le graphe (en v2,
  200 exemples suffisaient pour 54 % de la marge). La règle « < 30 % → revoir les entrées » n'est
  pas appliquée (ND07). Les deux modèles sont gardés et évalués sur le test en T11.

## T10. Entraînement PPO

- `src/train.py` réécrit pour la v3 (committé par Fares, `1d37ab9`) : jeu fixe des 2 000
  assemblages d'entraînement, B = 16, **G = 8 (ND01)**, 4 passes, mini-lots de 64, écrêtage 0,2,
  lr 3e-4, grad_clip 0,5, avantages leave-one-out normalisés par assemblage, bonus 0,1365 sur
  l'entropie de la loi jointe ; GNN K = 11, 64 neurones, 24 entrées (T6). Termes en cache mémoire,
  résolutions sur 10 processus (ND02). Tranches de 60 min au plus avec `--resume`, PID dans
  `results/v3/train.pid`. **Budget ramené à 120 min (ND06)**.
- Journal toutes les 100 itérations (`results/v3/ppo/train_eval.csv`) : fraction de chaque niveau
  (moyenne des 100 itérations), entropie par plaque, r déterministe sur les 50 assemblages de
  suivi (graines 0 à 49), résolutions nouvelles par itération (128 sur 128 : le cache ne sert
  presque jamais, comme prévu par le plan).
- Règles de relance, automatiques :
  - effondrement : seuls les niveaux 1 à 4 sont surveillés (le niveau 0 sert dans 4,0 % des choix
    de l'oracle en calibration, sous 5 %). Le niveau 4 est tombé vers 1 % des tirages dès
    l'itération ~80, mais il a oscillé autour de 1 % (69 % des itérations sous 1 % entre 100 et
    640) sans jamais rester dessous 500 itérations de suite : pas de relance ;
  - **pas d'apprentissage** : à l'itération 1 500 (72,7 min), r déterministe sur le suivi =
    −0,362 contre −0,264 pour le meilleur uniforme → **relance 1 (ND10)** : politique neuve,
    lr = 1e-3, ~47 min de budget restant.
  - deuxième relance, à l'itération 1 500 du deuxième entraînement (117,7 min ; r déterministe
    −0,317) : **erreur de mise en œuvre (ND11)**, la règle se redéclenchait alors que lr valait
    déjà 1e-3. Elle a remplacé la politique du deuxième entraînement par une politique neuve.
    Le troisième entraînement a reçu 25 min de plus (budget 145 min) ; règle corrigée (une seule
    fois).
- Actions uniformes sur les 50 assemblages de suivi : −1,000 / **−0,264** / −0,362 / −0,695 /
  −2,324 (tout à 1, 2, 4, 8 mm, un nœud).
- Entraînement 1 (lr 3e-4) : r déterministe sur le suivi −0,695 (itération 1, = tout à 8 mm),
  puis **−0,362 (= tout à 4 mm) à presque toutes les mesures**, au mieux −0,326 (itération 900).
  Entraînement 2 (lr 1e-3) : −0,264 à l'itération 1 (= tout à 2 mm), puis −0,362 presque partout,
  au mieux −0,308 (800), −0,317 à 1 500. **L'argmax de la politique est resté une action
  uniforme** : la politique a appris une loi des niveaux commune à toutes les plaques (tirages
  ~31 % niveau 1, ~47 % niveau 2, ~20 % niveau 3, ~1 % niveaux 0 et 4 ; entropie par plaque
  1,61 → ~1,05–1,10), pas où raffiner. r moyen des tirages : −0,384 sur les 200 premières
  itérations, −0,360 sur les 200 dernières (entraînement 1).
- Itérations à ~10 s tant que l'oracle du test tournait en même temps, puis 1,7–1,9 s.
- Entraînement 3 (lr 1e-3, 117,7 → 145,3 min) : 891 itérations ; r déterministe sur le suivi
  −0,362 (= tout à 4 mm) à **toutes** les mesures ; fin à −0,362.
- Bilan (`results/v3/ppo/train_summary.json`) : arrêt « budget », 145,3 min, 2 relances.
  ✔ **politique déterministe meilleure que l'aléatoire sur le suivi** : −0,362 contre −0,841
  (16 tirages par assemblage). Elle ne bat pas le meilleur uniforme (−0,264).
- Fichiers : `results/v3/ppo/` (journaux, `model.pt` = politique finale du troisième
  entraînement, journaux des 3 tranches) ; les points de reprise sont hors de git.

## T11. Évaluation sur le test

- `src/evaluate.py --departs 1,2,3 --aleatoire 16` (relit le cache ; ND08, ND09) →
  `results/v3/eval.json`, `results/v3/eval.log`, `figures/v3/erreur_cout.png`,
  `figures/v3/niveaux.png`, `figures/v3/courbes_entrainement.png`. La partie indépendante de PPO
  (uniformes, H1, H2, aléatoire, imitation : 1 855 résolutions) avait été précalculée pendant
  l'entraînement ; l'évaluation finale a pris ~1 min. L'action de la GNN étant « tout à 4 mm »
  presque partout, le départ « GNN » de l'oracle se confond avec le départ uniforme 2 (le
  compteur `oracle_depart_gnn_gagnant` = 11 désigne ce départ).
- 📏 100 assemblages de test, marge relative de l'oracle **0,595** (r̄ = −0,0998 contre −0,2465
  pour le meilleur uniforme, tout à 2 mm) :

  | méthode | r̄ | part de la marge |
  |---|---|---|
  | oracle | −0,0998 | 100 % |
  | H1 | −0,1934 | 36,2 % |
  | H2 | −0,1948 | 35,2 % |
  | meilleur uniforme (2 mm) | −0,2465 | 0 % |
  | GNN PPO (argmax) | −0,3728 | −86,1 % |
  | GNN PPO stochastique | −0,3999 | −104,6 % |
  | GNN imitation sans graphe | −0,4052 | −108,3 % |
  | aléatoire | −0,8099 | −384,1 % |
  | GNN imitation | −0,8190 | −390,3 % |

  Écarts appariés : GNN PPO − meilleur uniforme −0,126 (e.t. 0,038, mieux sur 62 assemblages) ;
  − H1 −0,179 (0,038) ; − H2 −0,178 (0,038) ; − imitation +0,446 (0,081) ; imitation − sans graphe
  −0,414 (0,096). Par n (part de la marge, H1 / H2 / GNN PPO) : n = 10 : 33 / 37 / −93 % ;
  n = 11 : 31 / 25 / −116 % ; n = 12 : 47 / 47 / −38 %. Taux de dépassements manqués : 0 % pour
  l'oracle et le meilleur uniforme, 1 % pour H1 et H2, 3 % pour la GNN PPO ; aucune fausse alerte
  pour aucune méthode ; verdict juste sur 100 % des assemblages pour l'oracle, H1, H2, le meilleur
  uniforme, 97 % pour la GNN PPO.
- Tests : `tests/test_resultats_v3.py` (✔ T10 : politique meilleure que l'aléatoire sur le
  suivi ; T11 : `eval.json` complet et cohérent, tout au niveau 0 = référence, oracle ≥ GNN).

## T12. Rapport

- `docs/rapport_v3.md` : alertes, changements par rapport à la v2, calibration, validation de
  l'oracle, entraînement, résultats sur le test, conclusions, fichiers et commandes.
- T13 (seconde graine, sensibilité à L, PPO sans graphe) : non fait, faute de temps.

## T9 complète : préparation (2 décembre)

Suite de la piste 1 du rapport : la version réduite (ND07, 35 exemples) ne disait rien. Protocole
revu (ND12), code dans `src/imitation_complete.py`, en deux étapes lancées séparément.

- **Cibles** (`cibles --n N`) : pour les graines d'entraînement 0 à N − 1, descente plaque par
  plaque depuis un seul départ uniforme, le niveau 1, choisi par la règle « auto » (celui qui
  retrouve le plus souvent l'oracle complet sur les 50 assemblages de calibration, tableau
  ci-dessous). C'est la valeur par défaut de `--depart` ; `--depart auto` refait le choix (il faut
  l'oracle complet de la calibration : ~95 000 résolutions sans le cache). Pour chaque assemblage :
  action finale a*, r, r du meilleur uniforme, et coûts par plaque
  C[l, i] = r(a*) − r(a* avec la plaque i au niveau l) (`oracle.plate_costs`), déjà dans le cache
  puisque la descente a essayé ces voisins avant de s'arrêter. Écrit dans
  `results/v3/imitation_complete/cibles.json` par paquets de 100 ; relancer avec un N plus grand
  ne calcule que les graines manquantes.
- 📏 Sur les 50 assemblages de calibration (lu dans le cache, aucune résolution) :

  | départ unique | oracles exacts | part de la marge | résolutions par assemblage |
  |---|---|---|---|
  | niveau 0 | 70 % | 98,4 % | 561 |
  | **niveau 1 (retenu)** | **74 %** | **99,4 %** | **430** |
  | niveau 2 | 60 % | 99,0 % | 341 |
  | niveau 3 | 66 % | 97,6 % | 345 |
  | niveau 4 | 52 % | 83,8 % | 420 |

  Oracle complet : ~1 900 résolutions. Au point final de l'oracle, le second meilleur niveau d'une
  plaque coûte en médiane 0,0025 de r ; 26 % des plaques ont un second choix à moins de 0,001
  (quasi-égalités, surtout entre 4 mm, 8 mm et un nœud), alors que pour les plaques à 1 mm le
  second choix coûte en médiane 0,062.
- **Apprentissage** (`apprentissage`) : même GNN (K = 11, 64 neurones, 24 entrées), Adam lr 1e-3,
  lots de 16 assemblages. Trois pertes : `dure` (entropie croisée vers a*), `douce:T` (entropie
  croisée vers q ∝ exp(−C/T), T = 0,001 et 0,003), `regret` (Σ_l P(l) C[l, i]). Graines 0 à 49 :
  arrêt précoce et choix de la perte sur le r de l'argmax (mesuré toutes les 5 époques, patience
  10 mesures, 300 époques au plus) ; graines 50 et plus : apprentissage ; 50 assemblages de
  calibration : tenus à l'écart, comparés à l'oracle complet (actions lues dans `calibration.json`,
  identiques à celles du cache pour les 50), au meilleur uniforme, à H1 et à H2.
  Chaque perte sur tous les assemblages d'apprentissage, puis, avec la perte retenue, courbe
  d'apprentissage (125, 250, 500, 1 000, 2 000 assemblages, au plus ce qui est disponible) et
  ablation sans graphe. Mesures : r et part de la marge sur la calibration, et sur 200 assemblages
  d'apprentissage par rapport à leurs cibles (la GNN reproduit-elle ses propres cibles ?).
  Sorties : `imitation.json`, `model.pt`, `model_sans_graphe.pt`, journaux `cibles.log` et
  `apprentissage.log`.
- 📏 Coûts : ~11 s par assemblage pour les cibles avec 10 processus (500 assemblages ≈ 1 h 30,
  2 000 ≈ 6 h) ; ~23 ms par lot de 16 assemblages pour l'apprentissage (~0,7 s par époque avec
  450 assemblages).
- `src/evaluate.py` : option `--figures` (dossier des figures), pour évaluer le nouveau modèle sur
  le test sans écraser les figures du rapport.
- Autre machine : le cache (`results/cache/`) n'est pas dans git. Les deux étapes n'en ont pas
  besoin (elles recalculent les références fines, ~0,3 s chacune) ; `evaluate.py` refait l'oracle
  du test sans le cache (~105 000 résolutions) : évaluer sur la machine qui a le cache.
- Vérifications : `tests/test_imitation.py` (coûts par plaque exacts pour une récompense séparable,
  positifs au point final d'une descente quelconque ; valeurs des trois pertes, la perte douce
  tend vers la dure quand T → 0) ; essai complet à petite échelle (6 assemblages, dossier
  temporaire) : cibles par paquets et reprise, apprentissage, références sur la calibration
  (oracle −0,0983, meilleur uniforme −0,2787, H1 24 %, H2 26 % de la marge, comme en T7), puis
  `evaluate.py` sur ce modèle : oracle, H1, H2 et GNN PPO identiques au rapport.
