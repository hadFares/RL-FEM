# Rapport v3 : un problème plus proche du cas industriel, et ce qu'y apporte la politique apprise

Branche `complexification-modele`.

> La GNN de ce rapport (architecture « profonde », K = 11) ne fonctionnait pas ; elle est remplacée
> par la GNN résiduelle de `docs/rapport_reparation.md` (branche `reparation-gnn`). Ses modèles,
> résultats (`results/v3/ppo/`, `results/v3/imitation/`, `results/v3/eval.json`), figures, son code et le
> journal de la v3 (écarts NDxx) ont été retirés du dépôt le 4 décembre 2026 ; tout reste dans
> l'historique git (commit `be087e5`). Ce rapport est gardé pour la physique v3, la calibration et
> le diagnostic de l'échec.

**En bref.** La v3 rend le problème nettement plus difficile pour les heuristiques : sur les
100 assemblages de test (10 à 12 plaques, 2 à 8 composants, 5 niveaux de maillage), l'oracle fait
**60 % mieux** que le meilleur maillage uniforme, et les meilleures règles simples (H1 sur les
composants, H2 avec une résolution grossière) n'en prennent que **35 à 36 %**. Mais la politique
GNN entraînée par PPO **n'a pas appris** à s'en servir : son argmax est « tout à 4 mm » sur presque
tous les assemblages, ce qui la place **sous** le meilleur uniforme (−86 % de la marge, écart
apparié −0,126 ± 0,038) et sous H1 et H2 (−0,18 ± 0,04). L'entraînement a été coupé à 145 min au
lieu de 4 h pour tenir le délai, avec deux relances (dont une due à une erreur de ma part), et
l'imitation, qui devait servir de diagnostic, n'a été faite que sur 35 exemples. Le critère de
passage est réussi ; l'échec porte sur l'apprentissage, pas sur la formulation du problème.

## 1. Alertes

- **Résultat négatif pour la politique apprise** : sur le test, la GNN PPO (argmax) fait
  r̄ = −0,373, contre −0,247 pour le meilleur uniforme (tout à 2 mm), −0,193 pour H1, −0,195 pour
  H2 et −0,100 pour l'oracle. Elle choisit « tout à 4 mm » presque partout (section 5).

- **Critère de passage réussi** (T7, au premier tour) : sur les assemblages de calibration,
  l'oracle fait 65 % mieux que le meilleur uniforme, et les meilleures règles simples (H1, H2,
  réglées sur ces mêmes assemblages) n'en prennent que 24 et 26 %. Le problème v3 n'est donc plus
  « trop simple ».
- **Points validés touchés** (tous par les règles écrites dans le plan) : β et γ passent de
  (30, 2) à **(10, 30)** par la règle de T7 ; ΔT_crit est tiré dans [15, 40] K au lieu de
  [15, 60] K (ND03, étape de plausibilité) ; G = 8 au lieu de 16 (ND01, règle de T4). α = 1,
  la forme de la récompense, δ, τ, l'exposant, la GNN et la loi produit sont inchangés ; le jeu de
  test n'a servi à aucun choix.
- **Délai de 3 à 4 h demandé à minuit** : plusieurs simplifications, toutes notées (ND06 à ND09) :
  PPO 120 min au lieu de 4 h ; imitation réduite à 35 exemples (et inexploitable) ; oracle du test
  avec 3 départs uniformes au lieu de 5 (perte mesurée en calibration : 0,01 % de la marge) ;
  16 tirages pour la politique aléatoire au lieu de 64. T13 n'est pas fait.
- **Erreur de mise en œuvre dans PPO (ND11)** : une seconde relance « pas d'apprentissage », qui
  n'aurait pas dû avoir lieu, a remplacé la politique du deuxième entraînement ; le troisième a reçu
  25 min de plus. La règle est corrigée.
- **Une seule graine**, 100 assemblages de test, un entraînement court : les conclusions sur PPO
  sont fragiles dans les deux sens.
- La branche a été poussée sur `origin` à ta demande (ND05), alors que le plan disait de ne jamais
  pousser ; je n'ai rien poussé moi-même.

## 2. Ce qui change par rapport à la v2, et pourquoi

Le constat est dans `docs/reformulation_probleme.md` : en v2, un maillage grossier partout
(« tout G ») était déjà presque optimal (l'optimum exhaustif ne faisait que 24 % mieux sur le
test, et donnait le même verdict de dépassement sur 100 % des assemblages). Les champs étaient
lisses à l'échelle de la maille grossière, l'espace d'actions petit (au plus 3⁶ = 729 actions) et
presque séparable. La v3 change le problème, pas la méthode :

| | v2 | v3 |
|---|---|---|
| plaques | 3 à 6 | **10 à 12** |
| sources | une plaque entière, q uniforme | **2 à 8 composants rectangulaires de 2 à 10 mm**, posés sur des plaques non isolantes |
| convection | h uniforme | **h(s) = h0 (1 + s/s0)^(−1/2)**, décroissant le long d'un écoulement de direction aléatoire |
| niveaux de maillage | 3 codés en dur (1 mm, 5 mm, un nœud) | **L = 5, hyperparamètre** : 1, 2, 4, 8 mm, un nœud |
| espace d'actions | ≤ 729 | 5¹⁰ à 5¹² (~10⁷ à 2,4 × 10⁸) |
| seuil | max de chaque plaque, un T_crit par assemblage | **max de chaque composant, un T_crit par composant** |
| référence pour évaluer | optimum exhaustif | **oracle** : descente plaque par plaque multi-départs, validée contre l'exhaustif à n = 5 |
| bases | tout F / G / U, aléatoire | chaque uniforme, meilleur uniforme, **H1** (règle sur composants), **H2** (règle à résolution grossière), aléatoire |
| avant d'entraîner | rien | **critère de passage** mesuré sur des assemblages de calibration |

Ce qui ne change pas : la forme de la récompense r = −(α Tps + β Err + γ Seuil), avec
Tps = (N/N_f)^(3/2), Err relatif (÷ ΔT_f) et la sigmoïde du seuil (δ = 5 K, τ = 2 K) ; α = 1 ;
la GNN équivariante (K = 11 ≥ diamètre, 64 neurones), la loi produit sur les plaques, PPO avec les
réglages de la v2 (sauf G, ND01) ; le jeu de test n'a servi à aucun choix.

Deux idées guident ces choix. Un composant de 2 à 10 mm crée un détail plus petit que les mailles
grossières (4 et 8 mm, un nœud) : c'est ce que la v2 n'avait pas. Un T_crit par composant rend le
terme de seuil local : il faut résoudre finement là où un composant est proche de son seuil, ce
qu'aucune règle sur le seul matériau ne sait. La convection variable rend les plaques hétérogènes.

Points techniques nouveaux (détails dans le journal, T1 à T6) :
- la puissance d'un composant est répartie sur les triangles au prorata exact des aires
  d'intersection (le composant n'est pas dans la géométrie Gmsh) : la puissance injectée vaut
  Σ P_j à 1e-14 près pour tout maillage, et un maillage grossier étale la source ;
- h(s) est évalué aux points de quadrature, sur les faces et la tranche ; le bilan d'énergie est
  exact à ~1e-13 ; un composant couvrant exactement une plaque avec h uniforme redonne le champ de
  l'ancienne formulation à 1e-10 près ;
- M_j^g est le maximum de T_g interpolé sur les nœuds de référence du composant, comme Err ;
- les termes bruts (N, Err en K, M^g) de chaque (assemblage, action) sont mis en cache, dans un
  dossier qui porte l'empreinte de la configuration physique : r se recalcule pour n'importe quels
  poids sans nouvelle résolution ;
- Gmsh maille sans lissage final (35 % plus rapide, même nombre de nœuds).

## 3. Calibration et critère de passage

Sur les seuls assemblages de calibration (graines [500000, 500100)), en trois étapes écrites à
l'avance (`results/v3/calibration.json`, 3 h de calcul).

**Plausibilité physique** (100 assemblages, 505 composants). Au départ, ΔT_f médian 30,7 K et
95e centile 108,7 K conviennent, mais seuls 19,0 % des composants dépassent leur T_crit (20 à 50 %
demandés) et 9,3 % en sont à moins de 5 K (15 % demandés). Aucune mise à l'échelle des puissances
ne règle les trois critères à la fois : la part « à moins de 5 K » plafonne à 15,2 % quand le
95e centile de ΔT_f dépasse déjà 200 K. Un seul ajustement, sur ΔT_crit, tiré dans [15, 40] K au
lieu de [15, 60] K (**ND03**) : 28,7 % de dépassements et 15,05 % de composants proches du seuil,
vérifié en recalculant les références.

**Poids** (50 assemblages, oracle et meilleur uniforme pour chacun des 9 réglages) :

| (β, γ) | marge relative | part du seuil dans la marge | niveaux de l'oracle 0 / 1 / 2 / 3 / 4 | admissible |
|---|---|---|---|---|
| (10, 2) | 0,40 | 0,52 | 0,7 / 13,6 / 30,9 / 37,6 / 17,2 % | non (niveau 0 < 3 %) |
| (10, 10) | 0,62 | 0,20 | 2,2 / 17,1 / 30,7 / 31,2 / 18,9 % | non |
| **(10, 30)** | **0,65** | **0,53** | **4,0 / 19,2 / 29,2 / 30,3 / 17,2 %** | **oui, retenu** |
| (30, 2), départ | 0,46 | 0,26 | 3,8 / 21,2 / 33,4 / 30,1 / 11,4 % | non (seuil < 1/3) |
| (30, 10) | 0,50 | 0,23 | 4,2 / 25,0 / 31,4 / 27,9 / 11,4 % | non (seuil) |
| (30, 30) | 0,56 | 0,57 | 5,6 / 27,0 / 31,2 / 24,7 / 11,4 % | oui |
| (100, 2) | 0,38 | 0,03 | 9,3 / 31,0 / 32,8 / 19,2 / 7,6 % | non (seuil) |
| (100, 10) | 0,40 | 0,23 | 10,0 / 32,8 / 30,9 / 19,1 / 7,3 % | non (seuil) |
| (100, 30) | 0,47 | 0,52 | 11,1 / 34,7 / 29,2 / 17,1 / 8,0 % | oui |

La règle retient **β = 10, γ = 30**. Avec le réglage de départ (30, 2), le terme de seuil ne
portait que 26 % de la marge : il ne jouait pas le rôle central voulu. Avec (10, 30), le meilleur
uniforme est « tout à 2 mm » (r̄ = −0,279 ; tout à 1, 4, 8 mm, un nœud : −1,000, −0,475, −0,896,
−2,465), l'oracle fait −0,098, et la marge (0,180) vient pour moitié du temps de calcul (+0,095)
et pour moitié du seuil (+0,096), l'oracle acceptant un peu plus d'erreur moyenne (−0,010).
L'oracle utilise les cinq niveaux, aucun n'étant marginal.

**Critère de passage** (mêmes 50 assemblages, H1 et H2 réglés dessus, donc à leur avantage) :

| | valeur | seuil | |
|---|---|---|---|
| (a) marge relative de l'oracle | 0,647 | ≥ 0,40 | ✔ |
| (b) part de la meilleure base, H2 (2 mm si marge ≤ 5 K ou densité ≥ 463 W/m², 4 mm sinon) | 25,5 % | < 50 % | ✔ |
| H1 (2 mm sur les plaques à composant, 4 mm sur leurs voisines, 8 mm ailleurs) | 24,3 % | | |

Le critère passe au premier tour : le générateur n'a pas été modifié davantage. La configuration a
été gelée (`config/v3.json`, empreinte `bde915c09e`). L'oracle a été revalidé à n = 5 pour cette
configuration : 99,96 % de la marge exhaustive, optimum exact 19 fois sur 20.

## 4. Validation de l'oracle

L'oracle part de chacune des L = 5 actions uniformes (plus l'action de la GNN en évaluation),
change à chaque pas le niveau de la plaque qui améliore le plus r, s'arrête quand plus aucun
changement d'une seule plaque n'améliore, et garde la meilleure action trouvée. Il a besoin de la
solution fine : c'est une référence, pas une méthode utilisable.

Contre la recherche exhaustive, sur 20 assemblages à n = 5 (3 125 actions chacun, graines
[700000, 700020), même générateur avec n = 5) :

| réglage (β, γ) | part de la marge exhaustive | optimum exact | résolutions par oracle |
|---|---|---|---|
| (30, 2), configuration de départ | **100 %** | **100 %** | 334 |
| les 9 réglages de la grille, configuration de départ | ≥ 99,9 % | ≥ 95 % | 326 à 338 |
| **(10, 30), configuration gelée** (ΔT_crit ∈ [15, 40]) | **99,96 %** | **95 %** (19/20) | 329 |

Les critères (≥ 90 % de la marge, optimum exact dans ≥ 70 % des cas) sont largement remplis ; les
mouvements à deux plaques prévus en secours n'ont pas été nécessaires.

À n = 12, l'oracle coûte **~2 000 résolutions** par assemblage et par réglage (1 500 à 2 500 ; 16
assemblages hors des plages v3), avec des descentes de ~10 pas (17 au plus), soit environ 3 fois
plus que prévu par le plan : c'est ce qui a imposé 10 processus au lieu de 7 (ND02). Chaque
départ uniforme seul retrouve l'action de l'oracle dans 75 à 88 % des cas : les départs multiples
servent, mais la perte quand un seul suffit est faible. Sur les 50 assemblages de calibration
(β = 10, γ = 30), les départs {1, 2, 3} retrouvent l'oracle complet dans 98 % des cas, avec une
perte moyenne de 0,01 % de la marge : c'est l'oracle utilisé sur le test (ND09), plus l'action de
la GNN comme départ supplémentaire.

## 5. Entraînement

PPO avec les réglages de la v2, sauf G = 8 tirages par assemblage (ND01), sur le jeu fixe de
2 000 assemblages d'entraînement ; GNN K = 11, 64 neurones, 24 entrées. Le budget prévu (4 h) a été
ramené à 120 min pour tenir le délai (ND06), puis porté à 145 min (ND11, voir plus bas).
Courbes : `figures/v3/courbes_entrainement.png` (dernier entraînement) ; journal complet :
`results/v3/ppo/train_log.csv` et `train_eval.csv`.

**Le résultat principal de l'entraînement est négatif : la politique n'a pas appris à distinguer
les plaques.** Sur les 50 assemblages de suivi (graines d'entraînement 0 à 49), les actions
uniformes valent : tout à 1 mm −1,000, **2 mm −0,264**, 4 mm −0,362, 8 mm −0,695, un nœud −2,324.

| entraînement | lr | itérations | r déterministe sur le suivi (itérations 100 à 1 500) | fin |
|---|---|---|---|---|
| 1 | 3·10⁻⁴ | 1 500 (0 → 72,7 min) | −0,362 la plupart du temps, au mieux −0,326 | relance « pas d'apprentissage » (ND10) |
| 2 | 10⁻³ | 1 500 (72,7 → 117,7 min) | −0,362 la plupart du temps, au mieux −0,308 | seconde relance, erronée (ND11) |
| 3 | 10⁻³ | 891 (117,7 → 145 min) | −0,362 à toutes les mesures (tout à 4 mm), −0,362 à la fin | budget |

- **r déterministe = −0,362 est exactement « tout à 4 mm »** : l'argmax de la politique est resté
  une action uniforme pendant presque tout l'entraînement (au départ aussi : −0,695 = tout à 8 mm
  pour le premier, −0,264 = tout à 2 mm pour le deuxième). Les tirages se sont stabilisés vers
  31 % de niveau 1, 47 % de niveau 2, 20 % de niveau 3 et ~1 % pour les niveaux 0 et 4 (entropie
  par plaque ~1,05 à 1,10 contre ln 5 = 1,61 au départ), la même loi pour toutes les plaques : PPO a
  appris quel niveau convient en moyenne, pas où raffiner. Le r moyen des tirages ne progresse
  presque pas (−0,384 sur les 200 premières itérations, −0,360 sur les 200 dernières du premier
  entraînement).
- La règle d'effondrement n'a pas joué : le niveau 4 (17 % des choix de l'oracle) est tombé vers
  1 % des tirages dès l'itération ~80, mais il a oscillé autour de 1 % sans y rester 500 itérations
  de suite.
- **Erreur de mise en œuvre (ND11)** : la règle « pas d'apprentissage » s'est redéclenchée à
  l'itération 1 500 du deuxième entraînement, alors que lr valait déjà 10⁻³ ; cette seconde
  relance ne changeait rien et a remplacé la politique du deuxième entraînement (alors à −0,317)
  par une politique neuve. Pour ne pas évaluer une politique de 8 itérations, le troisième
  entraînement a reçu 25 min de plus (budget porté à 145 min). La règle est corrigée dans
  `src/learning/train.py` (une seule fois).
- Le cache ne sert presque à rien pendant PPO (128 résolutions nouvelles sur 128 tirages par
  itération), comme le prévoyait le plan ; une itération coûte ~1,8 s seule, ~10 s pendant que
  l'oracle du test tournait en parallèle.

## 6. Résultats sur le test

100 assemblages de test (graines [600000, 600100)), jamais utilisés pour un choix ; tout est relu
dans le cache par `src/evaluation/evaluate.py` (`results/v3/eval.json`). Oracle : départs uniformes 1, 2, 3
et action de la GNN (ND09) ; ~1 050 résolutions par assemblage. Part de la marge =
(r − r(meilleur uniforme)) / (r(oracle) − r(meilleur uniforme)) ; le meilleur uniforme est le
niveau 1 (2 mm), choisi en calibration.

| méthode | r | part de la marge | Tps | Err relatif | Err [K] | Seuil | dépassements manqués | verdict juste | niveaux 0/1/2/3/4 |
|---|---|---|---|---|---|---|---|---|---|
| oracle | **−0,100** | 100 % | 0,048 | 0,0025 | 0,119 | 0,001 | 0 % | 100 % | 3 / 19 / 29 / 30 / 19 % |
| H1 (1, 2, 3) | −0,193 | 36 % | 0,063 | 0,0026 | 0,109 | 0,003 | 1 % | 100 % | 0 / 39 / 36 / 24 / 0 % |
| H2 (5 K, 463 W/m², 1, 2) | −0,195 | 35 % | 0,057 | 0,0027 | 0,112 | 0,004 | 1 % | 100 % | 0 / 31 / 69 / 0 / 0 % |
| meilleur uniforme (2 mm) | −0,247 | 0 % | 0,144 | 0,0014 | 0,062 | 0,003 | 0 % | 100 % | tout au niveau 1 |
| tout à 4 mm | −0,373 | −86 % | 0,025 | 0,0043 | 0,190 | 0,010 | 3 % | 97 % | tout au niveau 2 |
| **GNN PPO (argmax)** | **−0,373** | **−86 %** | 0,025 | 0,0043 | 0,190 | 0,010 | 3 % | 97 % | 0 / 0 / 100 / 0 / 0 % |
| GNN PPO stochastique (16 tirages) | −0,400 | −105 % | 0,053 | 0,0042 | 0,182 | 0,010 | 3 % | 98 % | 0 / 29 / 53 / 16 / 2 % |
| GNN imitation sans graphe | −0,405 | −108 % | 0,024 | 0,0067 | 0,281 | 0,010 | 2 % | 99 % | 0 / 25 / 0 / 75 / 0 % |
| aléatoire (16 tirages, ND08) | −0,810 | −384 % | 0,165 | 0,0109 | 0,489 | 0,018 | 5 % | 96 % | 20 % chacun |
| GNN imitation | −0,819 | −390 % | 0,006 | 0,0103 | 0,445 | 0,024 | 4 % | 96 % | tout au niveau 3 |
| tout à 8 mm / un nœud / 1 mm | −0,819 / −2,120 / −1,000 | | | | | | 4 / 14 / 0 % | 96 / 87 / 100 % | |

Aucune méthode ne donne de fausse alerte : un maillage grossier sous-estime toujours les pics.

**Écarts appariés** (moyenne sur les 100 assemblages ± erreur type ; nombre d'assemblages où la
première méthode fait mieux / moins bien) :

| | écart de r | z | mieux / moins bien |
|---|---|---|---|
| GNN PPO − meilleur uniforme | −0,126 ± 0,038 | −3,3 | 62 / 38 |
| GNN PPO − H1 | −0,179 ± 0,038 | −4,7 | 36 / 64 |
| GNN PPO − H2 | −0,178 ± 0,038 | −4,7 | 31 / 67 |
| GNN PPO − GNN imitation | +0,446 ± 0,081 | +5,5 | 100 / 0 |
| GNN imitation − sans graphe | −0,414 ± 0,096 | −4,3 | 9 / 90 |

« Tout à 4 mm » bat « tout à 2 mm » sur 62 assemblages sur 100, mais perd beaucoup sur les autres
(composants proches du seuil ou points chauds mal résolus) : c'est ce compromis moyen que PPO a
appris, sans la distinction par plaque qui permettrait de garder le 4 mm là où il suffit.

**Ventilation par n** (part de la marge) :

| n | assemblages | oracle r | H1 | H2 | GNN PPO |
|---|---|---|---|---|---|
| 10 | 35 | −0,099 | 33 % | 37 % | −93 % |
| 11 | 34 | −0,116 | 31 % | 25 % | −116 % |
| 12 | 31 | −0,082 | 47 % | 47 % | −38 % |

**Front erreur–coût** (`figures/v3/erreur_cout.png`) : l'oracle, H1 et H2 sont sous la courbe des
actions uniformes (moins d'erreur à coût égal) ; l'oracle accepte plus d'erreur moyenne que « tout
à 2 mm » (0,12 K contre 0,06 K) pour un coût trois fois moindre, en gardant le seuil juste. La GNN
PPO est posée sur le point « tout à 4 mm ». Usage des niveaux : `figures/v3/niveaux.png`.

**Sans résolution contre une résolution.** La GNN décide sans aucune résolution ; H2 en fait une,
grossière (« tout un nœud », Tps ≈ 7·10⁻⁴, négligeable devant le Tps de son action, 0,057). Ici,
cette résolution grossière vaut plus que tout ce que la GNN a appris : H2 prend 35 % de la marge,
la GNN −86 %. Il reste à montrer qu'une GNN bien entraînée peut faire mieux que H2 sans résolution.

## 7. Conclusions

**Ce qu'on peut affirmer.**
- Le problème v3 laisse une vraie marge à une politique : sur le test, l'oracle fait r̄ = −0,100 contre −0,247 pour le meilleur
  uniforme, une marge relative de **0,60** (0,65 sur les assemblages de calibration ; en v2, 0,24
  au-dessus de tout G). L'écart vient pour
  moitié du temps de calcul et pour moitié du seuil, ce qui était le but (en v2, le seuil ne
  départageait presque rien).
- Les règles simples n'en prennent qu'une petite partie : H1 (règle sur composants) et H2 (règle à
  une résolution grossière), réglées sur les assemblages de calibration, prennent
  36 % (H1) et 35 % (H2) de la marge sur le test. Placer des composants plus petits que les mailles
  grossières, avec un T_crit chacun, a donc rendu le problème difficile pour les heuristiques
  évidentes, comme le demandait le constat.
- L'oracle (descente plaque par plaque) reste une très bonne référence : il retrouve l'optimum
  exhaustif à n = 5, mais il lui faut ~1 000 à 2 000 résolutions par assemblage à n = 12, avec la
  solution fine. Ce n'est pas une méthode utilisable, et c'est exactement la place que pourrait
  prendre une politique apprise.
- **PPO, tel qu'il a tourné ici (≤ 145 min, G = 8), n'a pas appris de politique qui dépende de
  la plaque** : son argmax est une action uniforme (tout à 4 mm la plupart du temps).
  Sur le test, elle fait −86 % de la marge (−0,126 ± 0,038 contre le meilleur
  uniforme, −0,18 ± 0,04 contre H1 et H2) : une politique qui ne regarde pas les plaques ne peut
  pas faire mieux qu'une action uniforme, et elle a choisi la mauvaise (4 mm au lieu de 2 mm).

**Ce qui reste incertain.**
- Une seule graine, un entraînement court (3 fois moins que prévu, coupé par deux relances), 100
  assemblages de test : l'échec de PPO dit que ce réglage ne suffit pas, pas que le problème est
  hors de portée d'une politique apprise.
- Le diagnostic de représentation manque : l'imitation de l'oracle, qui devait dire si la GNN et
  ses 24 entrées peuvent représenter de bonnes actions, n'a été faite que sur 35 exemples
  (ND07) et n'a rien appris. On ne sait donc pas si le blocage vient de l'optimisation (attribution
  du mérite : une seule récompense pour 10 à 12 décisions à 5 choix, avec 8 tirages par assemblage)
  ou de la représentation (GNN profonde, K = 11, sans connexion résiduelle).
- L'oracle du test n'utilise que 3 départs uniformes (ND09) ; la perte mesurée en calibration est
  négligeable (0,01 % de la marge).

**Pistes, dans l'ordre où je les ferais.**
1. L'imitation complète prévue par le plan, sur quelques centaines d'assemblages d'entraînement,
   avec des cibles à départ unique (5 fois moins chères, ~1 h ; le code est prêt :
   `src/imitation.py --depart-unique auto`). C'est le diagnostic qui manque, et un bon point de
   départ pour PPO (pré-entraînement).
2. Donner du mérite plaque par plaque : Err est une moyenne par plaque et Seuil une moyenne par
   composant, on peut donc décomposer r et donner à chaque plaque l'avantage de sa part (ou une
   ligne de base contrefactuelle par plaque) au lieu d'un avantage commun.
3. Plus de tirages par assemblage (G = 16) et un entraînement plus long, une fois le coût d'une
   itération réduit (maillage par plaque mis en cache, ou moins de processus en concurrence).
4. Une GNN moins profonde avec connexions résiduelles, et, à l'image de H2, les températures
   d'une résolution grossière en entrée : une politique qui « voit » une résolution grossière
   pourrait combiner l'avantage de H2 et celui du graphe.

## 8. Fichiers et commandes

Configuration : `config/v3.json` (gelée en T7, empreinte physique `bde915c09e` ; tous les caches
vont dans `results/cache/v3_<empreinte>/`, hors de git, et se recalculent).

| étape | commande | sorties |
|---|---|---|
| tests | `uv run pytest -q` | |
| T3, statistiques du générateur | `uv run python scripts/graphes.py` ; `uv run python plots/v3_generateur.py` | `results/v3/graphes.json`, `figures/v3/generateur.png` |
| T2, figure de contrôle | `uv run python plots/v3_exemple.py 1` | `figures/v3/exemple_assemblage.png` |
| T4, coûts | `uv run python scripts/bench.py` | `results/v3/bench.json` |
| T5, validation de l'oracle | `uv run python scripts/valider_oracle.py` | `results/v3/validation_oracle.json` |
| T7, calibration (refuse de tourner sur une configuration gelée) | `uv run python src/baselines/calibration.py` | `results/v3/calibration.json` |
| T8, références et oracle du test | `uv run python scripts/oracle_test.py --departs 1,2,3` | `results/v3/oracle_test.json` |
| T9 à T11, imitation, PPO et évaluation de l'ancienne GNN | résultats retirés (voir la note en tête) | |

Code : `src/problem/assembly.py` (plaques, composants, h(s)), `src/problem/generator.py`, `src/problem/mesh.py`
(L niveaux), `src/problem/heat.py` (composants au prorata des aires, h aux points de quadrature),
`src/problem/env.py` (référence, termes bruts, récompense v3), `src/baselines/oracle.py` (cache des termes, oracle),
`src/baselines/baselines.py` (uniformes, H1, H2, aléatoire), `src/learning/graph.py` (entrées de la GNN),
`src/learning/policy.py`, `src/learning/ppo.py`, `src/learning/train.py`, `src/evaluation/evaluate.py`,
`src/baselines/calibration.py`, `src/config.py` (configuration, empreinte physique).
