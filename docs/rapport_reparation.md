# Rapport : réparer la GNN, la pré-entraîner sur un professeur, puis PPO

Branche `reparation-gnn` ; plan : `docs/plan_reparation_gnn.md`. Configuration physique v3 gelée,
inchangée (`config/v3.json`, empreinte `bde915c09e`) ; le jeu de test n'a servi à aucun choix.

**En bref.** *(à compléter avec le test)*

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
- **Le mérite est un second obstacle** : sous la loi de PPO, une seule plaque porte en moyenne 72 %
  de la variance de r ; le rapport signal/bruit d'un tirage pour le choix d'une plaque est de ~0,1.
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

## 6. Résultats sur le test (T8)

*(à compléter)*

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
- Seconde machine indisponible : T7 tourne sur la même machine, après la première évaluation,
  ramené à 3 000 itérations.
