# Le problème actuel est trop simple : constat et pistes de reformulation

## 1. Le constat

Dans sa formulation actuelle, le problème laisse très peu de place à une politique apprise
(GNN + PPO). Un maillage grossier partout (« tout G ») est déjà presque optimal :

- Sur les 100 assemblages de test (3 à 6 plaques), l'optimum exhaustif ne fait que **24 %**
  mieux que tout G, en récompense v2 (Err relatif, β = 30).
- Tout G donne le bon verdict de dépassement de T_crit sur **100 %** des assemblages de test.
  Le terme de seuil, censé être l'objectif central, ne départage presque rien.
- La politique v2 comble 63 % de cette marge (rapport v2, section 5). Le résultat est réel
  (4,6 erreurs types au-dessus de tout G), mais il porte sur une marge petite.

Le peu de marge qui existe n'est pourtant pas trivial à prendre (mesures du 1er décembre 2026,
sur les tables exhaustives existantes) :

- **Aucune règle simple ne bat tout G.** Testé : « niveau X sur la source, Y sur ses
  voisines, Z ailleurs », avec ou sans U sur les plaques très conductrices (60 règles,
  la meilleure choisie sur les tables d'entraînement). « F sur la source, G ailleurs »
  fait −192 % de la marge : F coûte trop cher pour ce qu'il rapporte.
- **L'optimum raffine surtout ailleurs que sur la source** : F sur 30 % des plaques sources
  mais aussi sur 13 % des autres plaques, soit ~45 plaques non sources contre ~30 plaques
  sources sur le test.
- **Le graphe est utile.** Avec l'adjacence mise à zéro (même réseau, mêmes entrées), le
  réseau n'apprend même pas l'optimum sur ses données d'apprentissage (74 à 92 %, contre 100 %)
  et fait moins bien que tout G sur le test en imitation (−285 % de la marge). Avec le gradient
  exact : 7 % et 13 % contre 51 % et 24 % pour la GNN. Une seule graine par configuration.

La difficulté vient donc du problème, pas de la méthode : **la marge à prendre est petite.**

## 2. Pourquoi le problème est si facile

**Les champs de température sont lisses à l'échelle de la maille G (5 mm).**

- La chaleur se propage sur une longueur L = √(k e / 2h). Pour 66 % des plaques, L dépasse
  la taille de la plaque : ces plaques sont presque isothermes (60 assemblages générés).
- Une seule source par assemblage, uniforme sur toute une plaque : le champ ne contient
  aucun détail plus petit que la plaque.
- **Des gradients plus forts ne suffisent pas.** Avec moins de très bons conducteurs et une
  convection plus forte, la variation de température dans une plaque passe de 13 % à 38 %
  de l'échauffement en médiane. Pourtant, la marge de tout G *baisse* (de 0,35 à 0,23 sur
  40 assemblages, la descente plaque par plaque servant de référence). Un champ qui varie
  fortement mais régulièrement reste bien représenté par G. Ce que G rate, ce sont les
  détails plus petits que sa maille.

**L'espace d'actions est petit et presque séparable.**

- Avec au plus 3⁶ = 729 actions, l'optimum se calcule exactement.
- Une descente plaque par plaque (changer un niveau à la fois, en partant de tout G) prend
  95 à 99 % de la marge avec 11 à 27 résolutions, et trouve l'optimum exact dans 91 à 99 %
  des cas (tables exhaustives, n = 3 à 6).

**Conséquence pour le RL.** Dans ce cadre, PPO marche (c'est la meilleure méthode testée :
63 % de la marge, contre 46 % pour l'imitation de l'optimum), mais il n'est pas nécessaire :
les bonnes réponses se calculent, par énumération ou par recherche locale.

## 3. Le problème réel, lui, n'est pas simple

Le projet vient d'un besoin industriel. D'après le mail du professeur, Maya HTT (simulation
thermique) décrit l'idéalisation comme « un gros point de friction », avec « énormément de
travail manuel ». La différence avec notre modèle jouet :

| | modèle actuel | modèle thermique industriel |
|---|---|---|
| taille | 3 à 6 plaques | des centaines à des milliers de pièces |
| géométrie | rectangles 2D | CAO 3D, trous, congés, pièces minces, petits détails |
| choix d'idéalisation | 3 tailles de maille | suppression de détails, solide → coque, regroupement en nœuds, contacts équivalents, homogénéisation… |
| physique | conduction stationnaire linéaire, convection uniforme | rayonnement, écoulement, transitoire, résistances de contact, propriétés variables |
| sources | une, uniforme sur une plaque | des dizaines de composants de tailles et de puissances variées |
| quantités d'intérêt | température max par plaque | température de chaque composant, gradients, pics transitoires, plusieurs cas de charge |
| coût d'une résolution | 0,05 s | des minutes à des heures |

Ce qui rend le problème réel difficile, et que le modèle jouet a retiré :
1. **L'explosion combinatoire** : beaucoup de pièces, beaucoup d'options par pièce.
2. **Des détails plus petits que les mailles grossières** : composants, interfaces, zones minces.
3. **Des couplages** : simplifier une pièce change la température d'autres pièces, ce qui
   rend les règles locales insuffisantes.
4. **Un vérificateur cher** : une politique qui décide sans aucune résolution prend alors
   toute sa valeur (l'optimum et la descente ont besoin de la solution fine pour évaluer r :
   ce sont des oracles, pas des méthodes utilisables en pratique).

Le mail demandait aussi de « construire l'environnement proprement : il resservira pour la
suite ». Le problème actuel est ce premier environnement. L'objectif est maintenant de le
rapprocher du cas réel, jusqu'à ce qu'une politique apprise apporte une plus-value nette
sur les heuristiques simples.

## 4. Pistes de reformulation

**Retenues** (le plan détaillé est dans [plan_complexification.md](plan_complexification.md)) :
- **Plus de pièces** (10 à 12 pour commencer). Mesuré : la marge de tout G passe de 0,40 à n = 6 à 0,57
  à n = 12 (16 assemblages par n, descente comme référence). Il faudra K ≥ 10 (diamètre max
  mesuré : 10 à n = 12) et une évaluation par descente, l'optimum exhaustif n'étant plus
  calculable.
- **Plus de types de maillage** par pièce : le nombre de niveaux L devient un hyperparamètre.
- **Plusieurs sources** au lieu d'une seule.
- **Complexifier l'équation** : composants localisés et convection variable (section 5).

**Écartées :**
- **Budget de résolutions limité pour les méthodes de comparaison** : cela avantagerait
  artificiellement la politique apprise, alors qu'on veut montrer une plus-value réelle.
- **Action « regrouper des plaques voisines en un seul nœud »** : jugée peu convaincante.

**Règle pour toute nouvelle version.** Avant tout entraînement, vérifier sur un échantillon
(optimum exhaustif ou descente) que :
1. la marge au-dessus de tout G est nettement plus grande qu'aujourd'hui ;
2. les heuristiques évidentes de la nouvelle version ne la prennent pas déjà (par exemple
   « F sur les plaques qui portent une source »).

Figer ensuite le jeu de test et les critères, puis entraîner.

## 5. Complexifier l'équation

Critère tiré des mesures : un ajout doit créer des détails plus petits que les mailles
grossières, ou des couplages entre plaques. Des gradients plus forts mais lisses ne suffisent
pas.

**Retenu :**
- **Composants localisés** : plusieurs petits rectangles dissipatifs (quelques mm) posés sur
  les plaques, comme des puces sur une carte. Ils créent des points chauds plus petits que les
  mailles grossières.
- **Convection variable** : h décroît le long d'une direction d'écoulement tirée au hasard dans
  le générateur. Seul, l'effet est faible (le champ reste lisse), mais il rend les plaques plus
  hétérogènes et casse les règles fondées sur le seul matériau.

**Gardé en réserve :**
- **Résistances de contact aux interfaces** (saut de température entre plaques) : effet
  attendu fort et relationnel, mais il faut dédoubler les nœuds d'interface. À faire si la
  marge reste trop faible.
- **Régime transitoire** (puissance pulsée, quantité d'intérêt = pic de température) :
  extension à part entière, chaque résolution coûtant 50 à 100 fois plus.

**Écarté :** rayonnement vers l'ambiant et conductivité variable avec T. Ils rendent le
problème non linéaire sans créer de détails fins (le rayonnement vers l'ambiant lisse le champ).

## Annexe : provenance des mesures

Les mesures des sections 1, 2 et 4 viennent de scripts exploratoires lancés le 1er décembre
2026 sur les tables exhaustives de `results/cache/` (récompense v2) et sur des assemblages
neufs (graines 900000 et plus). Ces scripts ne sont pas dans le dépôt. Les échantillons sont
petits (16 à 60 assemblages pour les assemblages neufs) : les chiffres donnent des ordres de
grandeur, pas des résultats définitifs.
