# Rapport : réparer la GNN, la pré-entraîner sur un professeur, puis PPO

Branche `reparation-gnn` ; plan : `docs/plan_reparation_gnn.md`. Configuration physique v3 gelée,
inchangée (`config/v3.json`, empreinte `bde915c09e`) ; le jeu de test n'a servi à aucun choix.

**En bref.** La GNN de la v3 n'apprenait pas parce qu'elle était morte : 11 couches tanh sans
connexion résiduelle, une couche saturée à 100 %, un gradient nul sur les premières couches, une
sortie qui ne dépendait pas des composants. Avec un réseau résiduel à 3 couches, pré-entraîné sur un
professeur « un pas » (le meilleur changement de chaque plaque depuis « tout à 2 mm », ~46 résolutions
par assemblage) puis réglé par PPO, la politique **prend 61 % de la marge sur le test** (oracle 100 %,
meilleur uniforme 0 %, ancienne GNN −86 %) et **bat H1 et H2** (+0,04 en r, z ≈ 2,7, sur 85
assemblages sur 100), sans aucune résolution et sans dépassement manqué. Le pré-entraînement seul
donne 41 % (au niveau de H1 et H2) ; **PPO ajoute +0,030 ± 0,008** (z = 3,6). Surtout, **PPO de zéro
avec le seul réseau réparé**, mêmes réglages que la v3, **prend 54 %** et bat aussi H1 et H2
(+0,03, z ≈ 2,6) en 43 min : l'architecture était l'obstacle principal. Le graphe n'apporte rien de
mesurable au professeur seul. Une seule graine par entraînement, 100 assemblages de test.

## 1. Pourquoi la GNN v3 n'apprenait pas

Mesuré sur le modèle PPO de la seconde machine (6 000 itérations, sans limite de temps : même échec
que le rapport v3) et sur le modèle local ; figure `figures/v3/reparation/diagnostic_couches.png`,
chiffres `results/v3/diagnostic_couches.json` (`scripts/diagnostic_couches.py`).

- **Le réseau est mort.** 11 couches tanh sans connexion résiduelle ni normalisation. Après PPO, la
  couche 8 est saturée à 100 % : toutes les plaques de tous les assemblages y ont le même vecteur
  (dispersion entre plaques 0,000) ; les couches 1 à 8 reçoivent un gradient de ~1e-15, sous
  l'epsilon d'Adam (1e-8) : elles ne bougent plus.
- **Dès l'initialisation**, avant toute saturation, la couche 1 ne reçoit que ~2e-10 fois le
  gradient de la tête, et la dispersion entre plaques tombe de 0,82 (entrées) à 0,13 en trois
  couches. Le réseau ne voit pas ses entrées dès le départ ; le lr n'y est pour rien (le premier
  entraînement, à 3e-4, plafonne de la même façon dès l'itération 100).
- **Conséquence en sortie** : P(niveau <= 1) vaut 0,34 sur les plaques avec et sans composant ; la
  seule différence entre plaques vient du terme A msg(Z) appliqué à un Z identique pour toutes, qui
  ne dépend que du contact total (corrélation 0,91 avec P(niveau 2)). PPO a appris la loi moyenne
  des niveaux, pas où raffiner.
- **Le mérite est un second obstacle, secondaire** : sous la loi de PPO, une seule plaque porte en
  moyenne 72 % de la variance de r ; le rapport signal/bruit d'un tirage pour le choix d'une plaque
  est de ~0,1. T7 montre qu'il ralentit l'apprentissage sans l'empêcher.
- **Mais r est presque séparable par plaque** : depuis « tout à 2 mm », appliquer ensemble le
  meilleur changement de chaque plaque prend 88 % de la marge de l'oracle sur les 50 assemblages de
  calibration, pour ~46 résolutions par assemblage contre ~2 000 pour l'oracle.
- Ne sont pas des causes : le budget (6 000 itérations, même plateau), le coefficient d'entropie.

## 2. Réseau résiduel et test sur H1 (G1)

`src/policy.py`, architecture « residuelle » : Z^(0) = enc(X̃), Z^(k) = LayerNorm(Z^(k-1) +
upd_k([Z^(k-1), Ã msg_k(Z^(k-1))])), scores = rho([Z^(K), X̃]), K = 3. Test de non-régression :
`tests/test_policy_residuelle.py`.

H1 (2 mm sur les plaques à composant, 4 mm sur leurs voisines, 8 mm ailleurs) est une fonction
exacte des entrées et du graphe. Imitation sur les graines d'entraînement 0 à 1 599, mesure sur
1 600 à 1 999, aucune résolution (`scripts/imitation_h1.py`, `results/v3/h1/imitation_h1.json`) :

| réseau | plaques justes (tenues à l'écart) | composant | voisine | loin |
|---|---|---|---|---|
| profond K = 11 (v3) | 39,7 % | 38,1 % | 37,6 % | 45,2 % |
| **résiduel K = 3** | **100,0 %** | 100,0 % | 100,0 % | 100,0 % |
| résiduel K = 0 (sans graphe) | 80,8 % | 100,0 % | 77,4 % | 57,6 % |

L'ancien réseau n'apprend pas même une règle exacte ; le nouveau l'apprend parfaitement ; sans
graphe, la règle « voisine » est hors de portée : le passage de messages sert.

## 3. Professeur « un pas » (T1)

Pour chacun des 2 000 assemblages d'entraînement : coûts de chaque niveau pour chaque plaque autour
de « tout à 2 mm » (les autres plaques restant à 2 mm), puis l'action où chaque plaque prend son
meilleur niveau (`src/imitation_complete.py cibles --un-pas`). 92 175 résolutions en 28 min.

- gain moyen sur « tout à 2 mm » : +0,119 (médiane +0,099) ; la cible fait moins bien que « tout à
  2 mm » sur 2 % des assemblages (interactions entre plaques) ;
- niveaux des cibles 5 / 11 / 30 / 31 / 22 % (oracle sur le test : 3 / 19 / 29 / 30 / 19 %) ;
- sur 46 % des plaques, un autre niveau coûte moins de 0,002 : les cibles « dures » sont en partie
  arbitraires, d'où les pertes douce (vers exp(-C/T)) et regret (Σ P C).

## 4. Pré-entraînement (T5, G2)

`src/imitation_complete.py apprentissage`, réseau résiduel K = 3, 1 950 assemblages d'apprentissage
(graines 50 à 1 999), arrêt précoce sur le r de l'argmax des graines 0 à 49 ; tenus à l'écart : les
50 assemblages de calibration, comparés à l'oracle complet (`results/v3/professeur_un_pas/imitation.json`).

| | r (calibration) | part de la marge |
|---|---|---|
| oracle | −0,098 | 100 % |
| perte dure | −0,155 | 69 % |
| **perte douce:0.003 (retenue : meilleur r sur les graines d'arrêt)** | **−0,182** | **53 %** |
| perte regret | −0,230 | 27 % |
| douce:0.003, sans graphe | −0,210 | 38 % |
| H2 / H1 (réglés sur ces assemblages) | −0,233 / −0,235 | 26 % / 24 % |
| meilleur uniforme (tout à 2 mm) | −0,279 | 0 % |

- **G2 réussi** (≥ 50 %), de justesse. La perte est choisie par la règle écrite à l'avance (r sur les
  graines d'arrêt), pas sur la calibration ; avec 50 assemblages de chaque côté, l'écart entre dure
  (69 %) et douce (53 %) est dans le bruit.
- Écarts appariés sur la calibration : +0,096 ± 0,021 contre le meilleur uniforme (43 mieux,
  7 moins bien), +0,053 ± 0,026 contre H1, +0,050 ± 0,026 contre H2, +0,028 ± 0,034 contre la
  version sans graphe.
- Courbe d'apprentissage : 32 / 31 / 43 / 53 % de la marge pour 250 / 500 / 1 000 / 1 950
  assemblages : elle monte encore, plus de cibles aideraient.
- Chaque apprentissage prend 0,3 à 1,6 min ; l'arrêt précoce choisit des époques très tôt (5 à 45),
  signe que le r sur 50 assemblages d'arrêt est bruité.
- En sortie, le modèle distingue les plaques : P(niveau <= 1) vaut 0,35 avec composant et 0,13
  sans ; dispersion entre plaques 0,76 en dernière couche (0,52 pour l'ancien réseau, et due au
  seul contact total).

## 5. PPO : réglage fin depuis le professeur (T6) et de zéro avec le réseau réparé (T7)

### T6, réglage fin depuis le professeur

`src/train.py --architecture residuelle --K 3 --init results/v3/professeur_un_pas/model.pt
--ecart-init 0.1 --sans-relance --lr 1e-4 --iterations 2000 --budget-minutes 70` (entropie 0,1365,
G = 8 : réglages v3). Journal : `results/v3/ppo_ft/`. La température de départ vaut 0,108 : le
modèle « douce » était plus étalé que 10 % d'écart, ses scores ont été multipliés par ~9.

**Arrêt à 1 020 itérations au lieu de 2 000** : la machine a été mise en veille ~1 h 20 pendant
l'entraînement, et le budget est compté en heure réelle.

| itération | r déterministe (suivi, 50 assemblages d'entraînement) | entropie par plaque | P(niveau <= 1) avec / sans composant |
|---|---|---|---|
| 1 (le professeur) | −0,166 | 0,24 | 0,35 / 0,08 |
| 200 | −0,151 | 0,52 | 0,42 / 0,15 |
| 700 (meilleure mesure : `model_meilleur.pt`, évalué sur le test) | **−0,141** | 0,58 | 0,44 / 0,14 |
| 1 000 | −0,150 | 0,64 | 0,43 / 0,15 |
| 1 020 (fin, `model.pt`) | −0,137 | 0,61 | — |

Meilleur uniforme sur le suivi : −0,264. PPO améliore le professeur surtout pendant les 200
premières itérations, puis oscille ; le r moyen des tirages reste à ~−0,133. Le KL joint par
itération vaut 0,08 à 0,10 (~0,01 par plaque) et la moitié des échantillons sont écrêtés : le ratio
joint sur 10 à 12 plaques freine les mises à jour. L'entropie remonte de 0,24 à 0,64 nat sous le
bonus de la v3.

### T7, PPO de zéro avec le réseau réparé

`src/train.py --architecture residuelle --K 3 --sans-relance --iterations 3000 --budget-minutes 43`
(journal `results/v3/ppo_residuelle/`). **Réglages PPO de la v3 inchangés** (lr 3e-4, entropie
0,1365, G = 8, B = 16, écrêtage 0,2) : par rapport à l'échec du rapport v3, seule l'architecture
change. Budget calculé pour finir à 19 h 35 (fin de soirée imposée).

**Arrêt au budget après 1 587 itérations** (43 min).

| itération | r déterministe (suivi) | entropie par plaque | P(niveau <= 1) avec / sans composant |
|---|---|---|---|
| 1 | −0,253 | 1,61 | 0,40 / 0,40 |
| 100 | −0,225 | 1,14 | 0,48 / 0,20 |
| 300 | −0,181 | 1,08 | 0,45 / 0,20 |
| 600 | −0,151 | 1,01 | 0,43 / 0,19 |
| 900 (meilleure mesure : `model_meilleur.pt`, évalué sur le test) | **−0,151** | 1,07 | 0,39 / 0,19 |
| 1 500 | −0,154 | 1,02 | 0,41 / 0,18 |

Meilleur uniforme sur le suivi −0,264, professeur −0,166, professeur + PPO −0,141 (meilleure mesure).
Sur le test : **54 % de la marge** (section 6).

Avec l'ancien réseau et les mêmes réglages, r déterministe restait à −0,362 (« tout à 4 mm ») pendant
6 000 itérations et P(niveau <= 1) était le même avec et sans composant. **Avec le réseau résiduel,
PPO apprend seul** : il dépasse le meilleur uniforme dès l'itération 100 et distingue les plaques à
composant dès le début. L'architecture était donc bien l'obstacle principal ; le mérite partagé
entre 10 à 12 plaques ralentit l'apprentissage sans l'empêcher.

## 6. Résultats sur le test (T8)

100 assemblages de test (graines [600000, 600100)), jamais utilisés pour un choix ; oracle : départs
uniformes 1, 2, 3 et l'action de chaque GNN évaluée (ND09), ~1 750 résolutions par assemblage.
`src/evaluate.py` (`results/v3/eval_reparation.json`, figures `figures/v3/reparation/`, dont
`part_de_la_marge.png`) ; tableaux : `scripts/tableaux_reparation.py`.

| méthode | r | part de la marge | Tps | Err [K] | Seuil | dépassements manqués | verdict juste | niveaux 0/1/2/3/4 |
|---|---|---|---|---|---|---|---|---|
| oracle | −0,099 | 100 % | 0,048 | 0,117 | 0,001 | 0 % | 100 % | 4 / 18 / 29 / 30 / 20 % |
| **GNN professeur + PPO (réglage fin)** | **−0,156** | **61 %** | 0,049 | 0,112 | 0,003 | 0 % | 100 % | 4 / 19 / 35 / 30 / 12 % |
| **GNN réparée, PPO de zéro** | **−0,166** | **54 %** | 0,040 | 0,140 | 0,003 | 1 % | 100 % | 3 / 15 / 36 / 40 / 6 % |
| **GNN professeur** | −0,186 | 41 % | 0,049 | 0,169 | 0,003 | 1 % | 99 % | 6 / 9 / 35 / 31 / 18 % |
| GNN professeur, sans graphe | −0,190 | 38 % | 0,037 | 0,159 | 0,004 | 0 % | 100 % | 4 / 9 / 48 / 27 / 11 % |
| H1 | −0,193 | 36 % | 0,063 | 0,109 | 0,003 | 1 % | 100 % | 0 / 39 / 36 / 24 / 0 % |
| H2 | −0,195 | 35 % | 0,057 | 0,112 | 0,004 | 1 % | 100 % | 0 / 31 / 69 / 0 / 0 % |
| GNN imitation de H1 | −0,193 | 36 % | 0,063 | 0,109 | 0,003 | 1 % | 100 % | 0 / 39 / 36 / 24 / 0 % |
| meilleur uniforme (2 mm) | −0,246 | 0 % | 0,144 | 0,062 | 0,003 | 0 % | 100 % | tout au niveau 1 |
| ancienne GNN PPO (v3) | −0,373 | −86 % | 0,025 | 0,190 | 0,010 | 3 % | 97 % | tout au niveau 2 |
| aléatoire (16 tirages) | −0,810 | −382 % | 0,165 | 0,489 | 0,018 | 5 % | 96 % | 20 % chacun |

**Écarts appariés** (moyenne sur les 100 assemblages ± erreur type ; assemblages où la première
méthode fait mieux / moins bien) :

| | écart de r | z | mieux / moins bien |
|---|---|---|---|
| GNN professeur + PPO − meilleur uniforme | +0,091 ± 0,014 | 6,3 | 96 / 4 |
| GNN professeur + PPO − H1 | +0,037 ± 0,015 | 2,6 | 85 / 15 |
| GNN professeur + PPO − H2 | +0,039 ± 0,015 | 2,7 | 85 / 15 |
| **GNN professeur + PPO − GNN professeur** | **+0,030 ± 0,008** | **3,6** | 64 / 28 |
| GNN PPO de zéro − meilleur uniforme | +0,080 ± 0,011 | 7,4 | 92 / 8 |
| GNN PPO de zéro − H1 | +0,027 ± 0,011 | 2,5 | 76 / 24 |
| GNN PPO de zéro − H2 | +0,028 ± 0,011 | 2,7 | 73 / 27 |
| GNN professeur + PPO − GNN PPO de zéro | +0,011 ± 0,011 | 0,9 | 58 / 39 |
| GNN PPO de zéro − GNN professeur | +0,020 ± 0,012 | 1,6 | 60 / 39 |
| GNN professeur − meilleur uniforme | +0,060 ± 0,015 | 4,0 | 83 / 17 |
| GNN professeur − H1 | +0,007 ± 0,015 | 0,5 | 64 / 36 |
| GNN professeur − H2 | +0,009 ± 0,015 | 0,6 | 58 / 42 |
| GNN professeur − sans graphe | +0,004 ± 0,018 | 0,2 | 52 / 48 |
| GNN professeur + PPO − ancienne GNN PPO | +0,217 ± 0,044 | 4,9 | 91 / 9 |

**Par n** (part de la marge) :

| n | assemblages | professeur + PPO | PPO de zéro | professeur | sans graphe | H1 | H2 |
|---|---|---|---|---|---|---|---|
| 10 | 35 | 52 % | 52 % | 31 % | 27 % | 33 % | 37 % |
| 11 | 34 | 65 % | 52 % | 44 % | 36 % | 31 % | 25 % |
| 12 | 31 | 67 % | 60 % | 47 % | 55 % | 46 % | 46 % |

Lecture :
- **La GNN réglée par PPO prend 61 % de la marge** et bat nettement H1 et H2 (+0,04, z ≈ 2,7,
  85 assemblages sur 100), sans résolution, sans dépassement manqué et avec un verdict juste
  partout. Elle n'égale l'action de l'oracle sur aucun assemblage, mais en reproduit 57 % des
  niveaux de plaque.
- **PPO de zéro, avec le seul réseau réparé, prend 54 %** et bat aussi H1 et H2 (+0,03, z ≈ 2,6), en
  1 587 itérations (43 min) ; il est à peine en dessous du professeur + PPO (−0,011 ± 0,011, non
  significatif). C'est la preuve la plus directe que l'architecture était l'obstacle : mêmes
  réglages PPO que la v3, qui faisait −86 %.
- **PPO apporte une vraie part du gain** : +0,030 ± 0,008 sur le professeur seul (41 % → 61 %), alors
  que la politique de départ était la même ; PPO garde la même résolution (Tps 0,049) mais réduit
  l'erreur (Err 0,169 → 0,112 K) en mettant plus de 2 mm et moins de « un nœud » (niveaux 1 et 4).
- Le professeur seul fait aussi bien que H1 et H2 (+0,01, non significatif), en dessous des 53 % de
  la calibration (50 assemblages, bruité).
- **Le graphe n'apporte rien de mesurable au professeur** sur le test (+0,004 ± 0,018). Avec ces 24
  entrées (dont des grandeurs globales copiées dans chaque sommet), l'information des voisines
  compte peu pour imiter un professeur qui évalue chaque plaque les autres fixées ; on ne l'a pas
  mesuré pour la politique PPO.
- L'imitation de H1 reproduit H1 exactement (test d'architecture, pas une méthode).

## 7. Écarts au plan

- T3 : script nommé `scripts/imitation_h1.py` (et non `test_h1.py`, que pytest aurait ramassé).
- T4 : option `--ecart-init` ajoutée après l'essai de fumée. Une politique pré-entraînée est presque
  déterministe (entropie 0,001 par plaque) : les 8 tirages d'un assemblage étaient identiques
  (16 résolutions nouvelles par itération au lieu de 128) et l'avantage nul. La température de
  départ est choisie pour qu'une plaque s'écarte de son argmax avec une probabilité 0,1 ; l'argmax
  ne change pas.
- T6 : coefficient d'entropie de la v3 (0,1365) au lieu de 0,01. Avec 0,01, l'exploration retombait
  de 0,45 à 0,38 nat par plaque en 3 itérations ; `model_meilleur.pt` (meilleur r déterministe du
  suivi, mesuré dès l'itération 1) protège la politique de départ.
- Seconde machine indisponible : T7 tourne sur la même machine, après la première évaluation. Pour
  tout finir à 20 h, son budget est calculé pour s'arrêter à 19 h 35 : 43 min, 1 587 itérations
  (3 000 prévues).
- T6 : 1 020 itérations au lieu de 2 000 (mise en veille de la machine, budget en heure réelle).
- T8 : lancé deux fois (sans puis avec la GNN de T7) ; l'action de chaque GNN est un départ de
  l'oracle, donc l'oracle du second passage est très légèrement meilleur (Err 0,117 K contre 0,119 K,
  même r à 1e-3 près) ; les parts de la marge des autres méthodes sont inchangées.
  `results/v3/eval_reparation_sans_t7.json` garde le premier passage.

## 8. Fichiers et commandes

| étape | commande | sorties |
|---|---|---|
| T1 | `uv run python src/imitation_complete.py cibles --un-pas --n 2000 --dossier results/v3/professeur_un_pas` | `results/v3/professeur_un_pas/cibles.json` |
| T3 | `uv run python scripts/imitation_h1.py` | `results/v3/h1/` |
| T5 | `uv run python src/imitation_complete.py apprentissage --dossier results/v3/professeur_un_pas --architecture residuelle --K 3 --pertes dure,douce:0.003,regret --tailles 250,500,1000` | `results/v3/professeur_un_pas/` |
| T6 | `uv run python src/train.py --architecture residuelle --K 3 --init results/v3/professeur_un_pas/model.pt --ecart-init 0.1 --sans-relance --lr 1e-4 --iterations 2000 --budget-minutes 70 --dossier results/v3/ppo_ft` | `results/v3/ppo_ft/` |
| T7 | `uv run python src/train.py --architecture residuelle --K 3 --sans-relance --iterations 3000 --budget-minutes 43 --dossier results/v3/ppo_residuelle` | `results/v3/ppo_residuelle/` |
| T8 | `uv run python src/evaluate.py --departs 1,2,3 --aleatoire 16 --gnn professeur=... --gnn professeur_sans_graphe=... --gnn ppo_ft=results/v3/ppo_ft/model_meilleur.pt --gnn imitation_h1=results/v3/h1/model.pt --gnn ppo_residuelle=results/v3/ppo_residuelle/model_meilleur.pt --sortie results/v3/eval_reparation.json --figures figures/v3/reparation` | `results/v3/eval_reparation.json`, `figures/v3/reparation/` |
| T9 | `uv run python scripts/diagnostic_couches.py` ; `uv run python scripts/figure_marge.py` ; `uv run python scripts/tableaux_reparation.py` | figures et tableaux du rapport |
