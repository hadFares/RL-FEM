# Le planificateur « honnête »

Ce document explique la méthode du planificateur : l'idée, l'algorithme glouton qu'il utilise,
la manière dont il estime l'erreur sans solution fine, ce que coûte sa recherche, et les
résultats obtenus sur les 100 assemblages de test de la v3.

Code : [src/baselines/planificateur.py](../src/baselines/planificateur.py). Scripts :
[scripts/comparer_planificateur.py](../scripts/comparer_planificateur.py),
[scripts/choisir_planificateur.py](../scripts/choisir_planificateur.py),
[scripts/figure_comparaison.py](../scripts/figure_comparaison.py). Tests :
[tests/test_planificateur.py](../tests/test_planificateur.py).

---

## 1. À quoi sert le planificateur

Le pilote du projet prévoit de comparer la politique apprise par renforcement (le GNN entraîné
par PPO) à plusieurs bases de comparaison, dont un **planificateur** : une méthode qui **cherche**
la meilleure combinaison de niveaux de maillage, sans rien apprendre.

Les deux approches diffèrent par leur manière de décider :

| | Politique RL | Planificateur |
|---|---|---|
| Comment elle décide | elle regarde l'assemblage et **décide en une fois** | elle **essaie** des combinaisons, regarde les résultats, et s'améliore pas à pas |
| Apprentissage | une fois, sur des milliers d'assemblages | aucun : elle recommence à zéro pour chaque assemblage |
| Résolutions par assemblage | 1 | plusieurs (une par essai) |

Le planificateur sert à répondre à une question précise : **une recherche qui regarde des
résultats de calcul fait-elle mieux qu'une décision unique apprise à l'avance, et à quel prix ?**

---

## 2. Rappel du problème (v3)

### L'assemblage
- 10 à 12 plaques à plat, de matériaux différents, qui se touchent.
- Des **composants** (2 à 8 petits rectangles qui chauffent) posés sur certaines plaques.
  **Chaque composant a sa propre température critique T_crit.**
- L'air s'écoule dans une direction : le coefficient d'échange h diminue le long de l'écoulement.

### Les niveaux de maillage
Chaque plaque reçoit un niveau, lu dans `config/v3.json` :

| Niveau | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Taille des mailles | 1 mm | 2 mm | 4 mm | 8 mm | un nœud |

Le niveau 0 partout est le **maillage fin**, qui sert de **référence**. « Un nœud » réduit la
plaque à une seule température (en pratique, aux nœuds imposés par ses coins et ses voisines).

Une **combinaison** (ou action) donne un niveau à chaque plaque, par exemple
`(4, 4, 2, 3, 4, …)`.

### La note d'une combinaison
La récompense du projet ([src/problem/env.py](../src/problem/env.py), [docs/recompense.md](recompense.md)) :

  **r = −(α · Tps + β · Err + γ · Seuil)**,  avec α = 1, β = 10, γ = 30

Ce sont les poids de la configuration gelée après la calibration v3 (`config/v3.json`, empreinte
`bde915c09e`). La première version de ce document utilisait les poids d'avant la calibration
(β = 30, γ = 2) ; tous les résultats ci-dessous ont été recalculés avec les poids gelés.

- **Tps** = (N / N_f)^(3/2) : le coût de calcul, où N est le nombre de nœuds du maillage et N_f
  celui du maillage fin. Il vaut 1 pour le maillage fin.
- **Err** : l'écart moyen de température |T_f − T_g| par rapport au maillage fin, divisé par
  l'échauffement maximal ΔT_f.
- **Seuil** : pour chaque composant, l'écart entre « est-il proche ou au-delà de sa T_crit ? »
  selon le modèle simplifié et selon le maillage fin, mesuré par une fonction en S :
  S_j(T) = σ((T − (T_crit,j − δ)) / τ), avec δ = 5 K et τ = 2 K.

**Err et Seuil demandent la solution fine T_f.** C'est le point qui structure toute la méthode.

---

## 3. Pourquoi il faut chercher intelligemment

Avec 12 plaques et 5 niveaux, il y a **5¹² ≈ 244 millions** de combinaisons. Les essayer toutes
est impossible : chaque essai demande de mailler et de résoudre. Il faut une stratégie qui n'en
essaie que quelques-unes, bien choisies.

---

## 4. Les concepts de base

### 4.1 Le voisin : on tourne une seule molette

Une combinaison est comme un **cadenas à molettes** : une molette par plaque, 5 positions par
molette. Un **voisin** est la combinaison obtenue en **tournant une seule molette**, c'est-à-dire
en changeant le niveau d'une seule plaque :

```
combinaison actuelle :  (4, 4, 2, 4)
quelques voisins :      (3, 4, 2, 4)    plaque 1 : un nœud → 8 mm
                        (4, 4, 1, 4)    plaque 3 : 4 mm → 2 mm
                        (4, 4, 3, 4)    plaque 3 : 4 mm → 8 mm
```

Changer **une seule** plaque à la fois permet de mesurer **l'effet de cette plaque seule**. Si on
en changeait plusieurs, on ne saurait pas laquelle est responsable de l'amélioration.

Avec deux plaques, on peut ranger les combinaisons dans une grille : les voisins sont **dans la
même ligne ou la même colonne** (des pas de tour aux échecs).

```
                          plaque 2
               0       1       2       3       4
           ┌───────┬───────┬───────┬───────┬───────┐
        0  │ (0,0) │ (0,1) │ (0,2) │ [0,3] │ (0,4) │
           ├───────┼───────┼───────┼───────┼───────┤
        1  │ (1,0) │ (1,1) │ (1,2) │ [1,3] │ (1,4) │
           ├───────┼───────┼───────┼───────┼───────┤
plaque 1 2 │ (2,0) │ (2,1) │ (2,2) │ [2,3] │ (2,4) │
           ├───────┼───────┼───────┼───────┼───────┤
        3  │ [3,0] │ [3,1] │ [3,2] │ ★3,3★ │ [3,4] │
           ├───────┼───────┼───────┼───────┼───────┤
        4  │ (4,0) │ (4,1) │ (4,2) │ [4,3] │ (4,4) │
           └───────┴───────┴───────┴───────┴───────┘

  ★ ★ = combinaison actuelle (3, 3)
  [ ]  = ses 8 voisins : même ligne ou même colonne (2 plaques × 4 autres niveaux)
  ( )  = pas des voisins : il faudrait changer les deux plaques
```

### 4.2 La recherche locale et l'arbre de recherche

Une **recherche locale** part d'une combinaison et se déplace de voisin en voisin :
1. on évalue des voisins de la position actuelle ;
2. on va vers le meilleur, s'il est meilleur que la position actuelle ;
3. on recommence jusqu'à ce qu'aucun voisin ne soit meilleur.

Le chemin forme un **arbre de recherche** : la racine est le départ, les branches sont les
voisins essayés, et seule la meilleure branche est développée à chaque niveau.

```
(3,3,3,3)  départ
├── (2,3,3,3)   essai        ✔ meilleur → on y va
│   ├── (1,3,3,3)   essai
│   ├── (2,2,3,3)   essai    ✔ meilleur → on y va
│   │   ├── …                 plus aucun essai ne rapporte : STOP
│   ├── (2,3,2,3)   essai
│   └── (2,3,3,2)   essai
├── (3,2,3,3)   essai
├── (3,3,2,3)   essai
└── (3,3,3,2)   essai
```

### 4.3 L'algorithme glouton (greedy)

Un algorithme **glouton** fait, à chaque étape, **le choix qui paraît le meilleur tout de suite**,
sans anticiper la suite et **sans jamais revenir sur une décision**.

Le planificateur est un glouton **« à meilleure amélioration »** (*steepest ascent*) :
- à chaque étape, il évalue **tous** les pas permis (et non le premier qui améliore) ;
- il fait **le meilleur** ;
- il ne revient jamais en arrière.

Ses qualités : simple, rapide à expliquer, et chaque pas est justifié par une mesure. Ses
défauts (section 10) : il est **myope** (il ne voit qu'un pas devant) et ne corrige jamais une
erreur passée.

---

## 5. Oracle et planificateur honnête

Deux planificateurs utilisent le même squelette de recherche locale. **Ils ne diffèrent que par
la manière de juger qu'un voisin est meilleur.**

### 5.1 L'oracle (fait par Fares, [src/baselines/oracle.py](../src/baselines/oracle.py))
- Il calcule **d'abord le maillage fin**, donc il connaît la **vraie note r** de n'importe quelle
  combinaison.
- À chaque pas, il évalue les 48 voisins (12 plaques × 4 autres niveaux), en raffinant **ou en
  simplifiant**.
- Il part de plusieurs départs et garde le meilleur résultat. Sur le jeu de test : les
  uniformes 2, 4 et 8 mm, plus l'action de chaque GNN, soit environ 1 900 résolutions par
  assemblage.
- Validé contre la recherche exhaustive à 5 plaques, avec les poids gelés : il retrouve 99,96 % de
  la marge et l'optimum exact dans 19 cas sur 20, en environ 330 résolutions au lieu de 3 125.

Sur les 100 assemblages de test, il obtient r = −0,099 (−0,105 quand ses actions sont résolues
à nouveau sur une autre machine) : c'est l'estimation de la borne supérieure de la récompense,
détaillée dans [comparaison_finale.md](comparaison_finale.md), section 3.

Il **triche volontairement** : si on a la solution fine, on n'a plus besoin de modèle simplifié.
Il est inutilisable en pratique. Il sert de **plafond** : le meilleur résultat qu'on puisse
espérer.

### 5.2 Le planificateur honnête (ce document)
Il **n'a jamais le droit** de calculer ni de lire la solution fine. Il ne connaît que les
températures des combinaisons qu'il résout lui-même. Il doit donc **estimer** Err et Seuil.
C'est le sujet de la section suivante.

| | Oracle | Planificateur honnête |
|---|---|---|
| Calcule le maillage fin ? | oui, avant tout | **non, jamais** |
| Note utilisée | vraie récompense r | gain estimé (section 6) |
| Sens des pas | raffiner et simplifier | **raffiner seulement** |
| Départs | 5 uniformes + celui du GNN | un seul |
| Résolutions (12 plaques) | environ 2 000 | un budget (5 à 40) |
| Son coût compte ? | non (c'est une référence) | **oui** |
| Rôle | plafond | concurrent de la politique RL |

---

## 6. Estimer l'erreur sans solution fine

### 6.1 L'idée : regarder ce que change un raffinement

On a la solution de la combinaison actuelle **a**. On raffine une plaque d'un cran (par exemple
8 mm → 4 mm), ce qui donne le voisin **c**, et on le résout. On compare les deux champs :
- si les températures **bougent beaucoup**, le niveau précédent se trompait beaucoup : le
  raffinement était utile ;
- si elles **bougent à peine**, le niveau précédent suffisait.

C'est l'**hypothèse de convergence** des éléments finis : raffiner rapproche de la vérité, donc
quand raffiner ne change plus rien, on est proche de la vérité.

### 6.2 Les trois estimations

Toutes reprennent la forme des termes de la récompense, en remplaçant la solution fine par le
voisin raffiné.

**Erreur estimée** (fonction `compare`) :
1. le champ de a est **interpolé** sur les nœuds de c (le plus fin des deux maillages), pour
   comparer point par point ;
2. pour chaque plaque, on prend la moyenne de |T_c − T_a| sur ses nœuds, puis la moyenne sur
   **toutes** les plaques (raffiner une plaque modifie aussi ses voisines) ;
3. on divise par l'échauffement maximal (max T − T_inf) des solutions calculées jusqu'ici, à la
   place de ΔT_f.

**Seuil estimé** : pour chaque composant, son maximum M_j dans les deux champs (sur les nœuds de
c situés dans le rectangle du composant), puis

  |S_j(M_j^c) − S_j(M_j^a)|

avec **la même fonction S_j que la récompense** (`env.danger`, δ = 5 K, τ = 2 K), puis la moyenne
sur les composants. Il est grand quand le raffinement fait passer un composant près de sa T_crit
ou au-delà.

**Coût ajouté** : Tps(c) − Tps(a), avec Tps = (N / N_f)^(3/2). Le planificateur ne connaît pas
N_f, qu'il estime par la géométrie (section 6.3).

### 6.3 Le gain d'un pas

  **gain = β · (erreur estimée) + γ · (seuil estimé) − α · (coût ajouté)**

avec les poids de `config/v3.json`. En mots : **ce que le raffinement a corrigé, moins ce qu'il
coûte en plus**. Le gain est sur la même échelle que la récompense, ce qui rend la comparaison
avec l'oracle et la politique RL directe.

### 6.4 Estimer N_f sans mailler

Mailler l'assemblage à 1 mm coûterait presque autant que la référence : c'est Gmsh qui domine le
temps de calcul. On estime donc N_f par la géométrie (fonction `estimate_fine_nodes`) :

  N_f ≈ 2 · (aire totale) / (√3 · h²) + (périmètre total) / (2h),  avec h = 1 mm

Le premier terme compte les nœuds de triangles à peu près équilatéraux de côté h qui remplissent
l'aire. Le second ajoute les nœuds des bords. Sur les graines de test 600000 à 600004, l'écart au
vrai N_f est **inférieur à 1 %**.

---

## 7. L'algorithme, pas à pas

### 7.1 Pseudo-code

```
entrée : assemblage, configuration, budget B (nombre maximal de résolutions), niveau de départ d

N_f ← estimation géométrique                         (aucun maillage fin)
candidates ← plaques à composant + leurs voisines directes
a ← (d, d, …, d) ; résoudre a                        (1re résolution)

répéter :
    ordre ← candidates encore raffinables (niveau > 0),
            triées par marge croissante au seuil
    meilleur ← aucun
    pour chaque plaque i dans ordre :
        si le budget est épuisé : couper, sortir de la boucle
        c ← a avec la plaque i un cran plus fine ; résoudre c
        gain ← β·Err_estimée(a, c) + γ·Seuil_estimé(a, c) − α·(Tps(c) − Tps(a))
        garder c s'il a le plus grand gain du tour
    si aucun pas n'a un gain > 0 : arrêt
    a ← meilleur c                                   (on fait le pas)
    si le budget a été coupé : arrêt

sortie : a
```

### 7.2 Les choix de conception

| Élément | Choix | Pourquoi |
|---|---|---|
| Départ | **tout à 8 mm** (variante : tout en un nœud) | partir de 8 mm évite de remonter depuis zéro ; voir section 9 |
| Sens des pas | **raffiner seulement**, d'un cran à la fois | raffiner se mesure (on voit le changement) ; simplifier demanderait de connaître la vérité |
| Plaques candidates | plaques à composant + leurs voisines directes | c'est là que se jouent les T_crit ; les autres restent au niveau de départ |
| Ordre des essais | marge croissante au seuil (composants de la plaque et de ses voisines) | si le budget coupe un tour, les plaques les plus à risque ont été essayées |
| Choix du pas | le plus grand gain du tour (glouton à meilleure amélioration) | la décision la plus justifiée à chaque étape |
| Arrêt | plus aucun gain positif, toutes les candidates à 1 mm, ou budget épuisé | |
| Budget | 5, 10, 20, 40 résolutions, ou sans budget | trace la courbe coût / qualité |

### 7.3 Le budget

#### Définition
Le budget est le **nombre maximal de résolutions** que le planificateur a le droit de faire pour
un assemblage, **en comptant la résolution de départ**. Une résolution, c'est une combinaison
maillée avec Gmsh puis résolue par éléments finis : l'opération qui coûte cher.

Par exemple, avec un budget de 5, le planificateur a droit à la résolution de départ plus
4 essais, et pas un de plus.

#### Pourquoi un budget
Sans limite, le glouton continue tant qu'un raffinement rapporte plus qu'il ne coûte, d'après
sa propre estimation. Sur les assemblages de test, cela représente une centaine de résolutions
ou plus, soit 11 à 18 s, contre 0,69 s pour le maillage fin. Le budget sert à deux choses :
- **borner le coût** de la recherche, pour qu'il reste comparable aux autres méthodes ;
- **régler le compromis coût / qualité** : peu de budget donne une recherche bon marché mais un
  choix médiocre, beaucoup de budget un bon choix mais une recherche très chère. En faisant
  varier le budget (5, 10, 20, 40, sans), on trace une courbe et on voit s'il existe un réglage
  intéressant.

#### Comment il agit dans le code
- Le budget est vérifié **avant chaque nouvelle résolution** : il n'est donc **jamais dépassé**.
- S'il s'épuise **au milieu d'un tour**, le planificateur ne jette pas ce qu'il a déjà essayé :
  il fait le **meilleur pas déjà évalué** dans ce tour (si son gain est positif), puis s'arrête.
  Le résultat porte alors l'arrêt `"budget"`.
- Grâce au tri des candidates par marge au seuil (section 7.2), les essais faits avant la coupure
  sont ceux des plaques **les plus à risque**.
- **« Sans budget »** veut dire qu'on laisse le glouton s'arrêter seul (arrêt `"gain"` : plus
  aucun pas ne rapporte). Un garde-fou de 400 résolutions (`MAX_RESOLUTIONS`) évite une boucle
  sans fin ; il n'a jamais été atteint sur le jeu de test.
- Le coût d'une recherche compte **toutes** les résolutions faites dans la limite du budget
  (section 8). Une recherche à budget 5 coûte donc 5 résolutions, même si la combinaison choisie
  n'est que l'une d'entre elles.

#### Ce que permet chaque budget
Un tour coûte une résolution par plaque candidate encore raffinable, soit environ 10. Ordre de
grandeur :

| Budget | Ce que ça permet |
|---|---|
| 5 | le départ + 4 essais : le premier tour n'est pas fini, seules les 4 plaques les plus à risque sont essayées |
| 10 | environ 1 pas |
| 20 | environ 2 pas |
| 40 | environ 4 pas |
| sans | jusqu'à ce que plus rien ne rapporte : une centaine de résolutions ou plus |

#### Ce qui s'est passé sur le jeu de test
Avec les budgets 5 à 40, la recherche s'est arrêtée **à cause du budget** pour presque tous les
assemblages (au moins 93 sur 100, quel que soit le départ) : elle avait encore des raffinements
jugés utiles à faire. Sans budget, elle s'est arrêtée seule les 100 fois, après une médiane de
101 résolutions (départ 8 mm) ou 172 (départ un nœud). Le budget est donc bien le facteur qui
limite la qualité, et le coût de la recherche lui est directement proportionnel.

### 7.4 Un exemple illustratif

Quatre plaques (les chiffres sont illustratifs) :
- **P1** porte le composant C1 (T_crit = 85 °C), en aval de l'écoulement, donc mal refroidi ;
- **P2** est en métal, collée à P1 : c'est son dissipateur ;
- **P3** porte le composant C2 (T_crit = 100 °C), en amont, donc bien refroidi ;
- **P4** est en plastique, sans composant.

Départ : tout en un nœud, `(4, 4, 4, 4)`. On résout : C1 à 62 °C, C2 à 55 °C.

**Tour 1** (4 essais, chaque plaque un cran plus fine) :

| Essai | Effet observé | Gain |
|---|---|---|
| (**3**, 4, 4, 4) | C1 : 62 → **79 °C**, se rapproche de 85 | **grand** ← choisi |
| (4, **3**, 4, 4) | C1 : 62 → 59 °C | moyen |
| (4, 4, **3**, 4) | C2 : 55 → 58 °C, loin de 100 | petit |
| (4, 4, 4, **3**) | presque rien | négatif |

Avec P1 réduite à un nœud, la chaleur de C1 était « étalée » sur toute la plaque. Avec un vrai
maillage, le point chaud apparaît.

**Tour 2**, depuis `(3, 4, 4, 4)` : raffiner encore P1 fait passer C1 à 82 °C (gain grand) → on
garde `(2, 4, 4, 4)`.

**Tour 3**, depuis `(2, 4, 4, 4)` : raffiner P2, le dissipateur, fait redescendre C1 à 78 °C (gain
grand) → on garde `(2, 3, 4, 4)`.

**Tour 4** : tous les essais changent les températures de moins de 1 °C, aucun gain n'est
positif. **Arrêt sur `(2, 3, 4, 4)`** : détail moyen sur la plaque chaude, un peu sur son
dissipateur, un nœud ailleurs. Résolutions : 1 + 4 + 4 + 4 + 4 = 17, sans aucune solution fine.

### 7.5 Une trace réelle

Assemblage 600000 (12 plaques, 6 composants), départ en un nœud, sans budget :

| Tour | Pas fait | Gain | dont seuil estimé (γ · Seuil) |
|---|---|---|---|
| 1 | plaque 7 : 4 → 3 | 1,514 | 1,442 |
| 2 | plaque 7 : 3 → 2 | 0,318 | 0,298 |
| 3 | plaque 7 : 2 → 1 | 0,188 | 0,176 |
| 4 | plaque 2 : 4 → 3 | 0,168 | 0,069 |
| 5 | plaque 8 : 4 → 3 | 0,100 | 0,031 |
| … | … | de plus en plus petits | |
| 22 | dernier raffinement | 0,003 | 0,0004 |

Les gains **décroissent** à chaque pas : c'est le comportement typique d'un glouton. Les premiers
raffinements corrigent de grosses erreurs pour presque rien, les derniers corrigent des miettes.
Avec γ = 30, ce sont d'abord les **verdicts de seuil** qui guident la recherche : les trois
premiers pas raffinent la même plaque, qui porte un composant à 3,5 K au-dessus de sa T_crit
(verdict « dépasse » en jeu ; tous les autres composants sont à plus de 9 K sous la leur). Cette
recherche a demandé 216 résolutions (environ 12 s). Elle s'arrête sur
`(2, 2, 1, 4, 3, 1, 3, 0, 1, 3, 2, 4)`, qui ne diffère de l'action de l'oracle que sur 2 plaques
sur 12, sans avoir jamais vu la solution fine.

---

## 8. Le coût de la recherche

### 8.1 Ce qu'on compte
La politique RL **décide puis résout une fois**. Le planificateur **résout pour décider**. Son
coût est donc **la somme de toutes ses résolutions**, pas seulement celle de la combinaison
finale (qui a déjà été résolue pendant la recherche) :
- **Tps cumulé** = Σ (N / N_f)^(3/2) sur toutes les résolutions de la recherche (1 pour le
  maillage fin) ;
- **temps réel cumulé** : maillage Gmsh, assemblage et résolution de chaque essai, plus le temps
  des estimations.

### 8.2 Pourquoi les deux mesures
Tps ignore les coûts fixes. En temps réel, même la résolution la plus simple coûte environ
0,05 s, soit **7 à 15 % du maillage fin**, parce que Gmsh reconstruit la géométrie et le maillage
à chaque essai, quel que soit le niveau. **Une quinzaine de résolutions suffisent donc à égaler
le temps du maillage fin.** Tps fait paraître la recherche bon marché ; le temps réel montre son
vrai prix.

### 8.3 Le r effectif
Pour classer les méthodes en tenant compte de **tout** leur coût, on utilise la même récompense
avec le Tps cumulé à la place du Tps de la combinaison finale :

  **r effectif = −(α · Tps cumulé + β · Err + γ · Seuil)**

Pour une méthode à une seule résolution (maillage uniforme, politique RL), r effectif = r.

---

## 9. Résultats

### 9.1 Protocole
- **Jeu de test** : les 100 assemblages des graines 600000 à 600099 (`config/v3.json`).
- **Choix des réglages** (départ, budget, meilleur uniforme) : sur les 100 assemblages de
  **calibration** (graines 500000 à 500099), par r effectif moyen, **jamais sur le test**.
- La qualité de la combinaison finale est mesurée avec le maillage fin, que le planificateur n'a
  jamais vu.
- Temps réels mesurés avec 4 calculs en parallèle, dans les mêmes conditions pour toutes les
  méthodes.

### 9.2 Effet du départ et du budget (jeu de test)

Coûts : médianes. Erreur et r : moyennes. Sur 522 composants, 180 dépassent réellement leur
T_crit. « r (action seule) » note la combinaison finale comme si on la connaissait d'avance ;
« r effectif » compte le coût de toute la recherche (section 8.3).

| Méthode | Résolutions | Tps cumulé | Temps réel | Erreur | r (action seule) | r effectif | Manqués |
|---|---|---|---|---|---|---|---|
| Départ un nœud, budget 5 | 5 | 0,005 | 0,27 s | 1,18 K | −1,478 | −1,482 | 19 |
| Départ un nœud, budget 40 | 40 | 0,104 | 2,39 s | 0,63 K | −0,550 | −0,729 | 6 |
| Départ un nœud, sans budget | 172 | 5,9 | 18 s | 0,17 K | −0,174 | −7,89 | 0 |
| Départ 8 mm, budget 5 | 5 | 0,036 | 0,32 s | 0,34 K | −0,504 | −0,532 | 6 |
| **Départ 8 mm, budget 20** | 20 | 0,190 | 1,40 s | 0,27 K | −0,255 | **−0,452** | 3 |
| Départ 8 mm, budget 40 | 40 | 0,645 | 3,20 s | 0,19 K | −0,170 | −0,920 | 1 |
| Départ 8 mm, sans budget | 101 | 4,3 | 11 s | 0,08 K | **−0,126** | −5,95 | 0 |
| Tout uniforme à 2 mm | 1 | 0,144 | 0,17 s | 0,06 K | −0,246 | **−0,246** | 0 |
| Tout uniforme à 4 mm | 1 | 0,025 | 0,08 s | 0,19 K | −0,371 | −0,371 | 6 |
| Maillage fin | 1 | 1 | 0,69 s | 0 | −1 | −1 | 0 |

![Coût de la recherche selon le départ et le budget](../figures/v3/planificateur_couts.png)

#### Comment lire cette figure

Chaque courbe du planificateur code **deux informations à la fois**.

**La couleur indique le départ :**
- **bleu = départ un nœud** : la recherche commence avec toutes les plaques réduites à un nœud ;
- **vert d'eau = départ 8 mm** : la recherche commence avec toutes les plaques maillées à 8 mm.

**Le style indique ce qu'on compte comme coût :**
- **trait plein, points pleins = « toute la recherche »** : la **somme du coût de toutes les
  résolutions** faites pendant la recherche (le départ et tous les essais). C'est le **vrai prix
  payé** pour obtenir la réponse ;
- **pointillés, points creux = « action choisie seule »** : le coût d'**une seule résolution**,
  celle de la **combinaison finale**. C'est ce que coûterait cette combinaison si on la
  connaissait d'avance, sans avoir eu à la chercher.

Cela fait quatre courbes :

| | Toute la recherche (plein) | Action choisie seule (pointillé) |
|---|---|---|
| **Départ un nœud** (bleu) | bleu plein | bleu pointillé |
| **Départ 8 mm** (vert d'eau) | vert plein | vert pointillé |

Comparer deux courbes de cases opposées (par exemple bleu pointillé et vert plein) mélange deux
effets : le départ **et** la manière de compter.

**Exemple : budget 5, départ 8 mm.** La recherche fait 5 résolutions (valeurs approchées) :

| Résolution | Combinaison | Coût Tps |
|---|---|---|
| 1 | départ : tout à 8 mm | ≈ 0,006 |
| 2 | essai : plaque la plus à risque à 4 mm | ≈ 0,007 |
| 3 | essai : 2e plaque à 4 mm | ≈ 0,007 |
| 4 | essai : 3e plaque à 4 mm | ≈ 0,007 |
| 5 | essai : 4e plaque à 4 mm | ≈ 0,007 |
| | **toute la recherche = somme** | **≈ 0,036** (point vert plein) |
| | **action choisie seule** = le meilleur essai, déjà résolu | **≈ 0,008** (point vert creux) |

L'écart entre les deux est **le prix de la recherche** : les autres résolutions qu'il a fallu
payer pour trouver la bonne.

**Valeurs du graphique au budget 5** (Tps ; médianes pour « toute la recherche », moyennes pour
« action choisie seule ») :

| Courbe | Tps |
|---|---|
| bleu pointillé (un nœud, action choisie seule) | 0,0012 |
| bleu plein (un nœud, toute la recherche) | 0,005 |
| vert pointillé (8 mm, action choisie seule) | 0,0080 |
| vert plein (8 mm, toute la recherche) | 0,036 |

Ce qu'on lit :
- **plein contre pointillé, même couleur** : le coût de la recherche. Avec 5 résolutions, la
  recherche coûte environ 4 fois l'action choisie ;
- **vert contre bleu, même style** : l'effet du départ. Partir de 8 mm coûte plus cher, car
  chaque résolution est plus grosse (aucune plaque n'est réduite à un nœud), et l'action finale
  l'est aussi.

**Pourquoi le départ à 8 mm est quand même retenu.** Le panneau de gauche ne montre que le coût.
La qualité est dans le panneau de droite : au budget 5, l'erreur moyenne vaut 1,18 K avec le
départ un nœud et 0,34 K avec le départ à 8 mm. Le départ à 8 mm paie un peu plus cher mais
donne une réponse environ 3,5 fois plus précise : son r effectif est bien meilleur (section 9.3).

**Deux détails de lecture :**
- le panneau du **temps réel** (au milieu) ne montre que « toute la recherche ». L'action choisie
  seule y coûterait environ 0,05 à 0,08 s, une seule résolution ;
- dans le panneau **erreur contre coût** (à droite), le point plein et le point creux d'un même
  budget sont **à la même hauteur** : c'est la même combinaison finale, donc la même erreur.
  Seule leur position horizontale change, selon qu'on compte toute la recherche ou seulement
  l'action choisie.

### 9.3 Choix sur la calibration (r effectif moyen)

| Méthode | r effectif |
|---|---|
| **Tout uniforme à 2 mm** | **−0,277** ← meilleur uniforme |
| Tout uniforme à 4 mm | −0,440 |
| **Planificateur, départ 8 mm, budget 20** | **−0,508** ← meilleur planificateur |
| Planificateur, départ 8 mm, budget 10 | −0,537 |
| Planificateur, départ 8 mm, budget 5 | −0,626 |
| Planificateur, départ un nœud, budget 40 | −0,766 |
| Planificateur, départ 8 mm, budget 40 | −1,023 |
| Maillage fin | −1,000 |

Avec les anciens poids (β = 30, γ = 2), le meilleur planificateur était le budget 5 et le meilleur
uniforme 4 mm. Avec γ = 30, rater un verdict de seuil coûte plus cher : il faut plus de
résolutions pour s'en protéger, et le maillage uniforme doit être plus fin.

### 9.4 Comparaison finale (jeu de test)

Le planificateur est comparé ici aux autres méthodes du projet, toutes mesurées de la même façon.
Le détail (méthodes, borne de l'oracle, limites) est dans
[comparaison_finale.md](comparaison_finale.md).

| | Résolutions | Coût (Tps cumulé, moyenne) | Erreur | Manqués (sur 180) | Pénalité effective −r |
|---|---|---|---|---|---|
| Oracle (solution fine) | ≈ 1 900 | — | 0,12 K | 0 | 0,105 (action seule) |
| GNN : professeur + PPO | 1 | 0,049 | 0,11 K | 0 | **0,156** |
| GNN : PPO seul | 1 | 0,040 | 0,14 K | 1 | 0,164 |
| MLP par plaque | 1 | 0,046 | 0,10 K | 1 | 0,177 |
| Heuristique H1 | 1 | 0,063 | 0,11 K | 1 | 0,193 |
| Tout uniforme à 2 mm | 1 | 0,144 | 0,06 K | 0 | 0,246 |
| **Planificateur (8 mm, budget 20)** | 20 | 0,218 | 0,27 K | 3 | 0,452 |
| Maillage fin | 1 | 1 | 0 | 0 | 1,000 |

![Part du gain possible récupérée par chaque méthode](../figures/v3/affiche/en/part_de_la_marge.png)

![Coût et surchauffes ratées](../figures/v3/affiche/en/cout_securite.png)

### 9.5 Ce qu'on en retient
1. **Partir de 8 mm divise l'erreur par 2 à 3,5** à budget égal, par rapport au départ en un
   nœud.
2. **Le planificateur sait trouver de bonnes combinaisons sans la solution fine.** Sans budget,
   sa combinaison finale vaut r = −0,126 : bien mieux que tout maillage uniforme (−0,246 pour
   2 mm), mieux que la meilleure politique RL (−0,156) et proche de l'oracle (−0,105). Son
   estimation de l'erreur et du seuil, faite en comparant deux maillages, fonctionne.
3. **Mais la recherche coûte plus qu'elle ne rapporte.** Pour y arriver, il faut une centaine de
   résolutions : un Tps cumulé de 4,3 (plus que le maillage fin) et 11 s de calcul contre 0,69 s.
   Dès 10 résolutions, la recherche prend autant de temps réel que le maillage fin. Le meilleur
   réglage choisi sur la calibration (budget 20) reste battu par le simple « 2 mm partout ».
4. **Réponse à la question de la section 1.** Les politiques apprises font en **une seule
   résolution** presque aussi bien que le planificateur avec une centaine : la GNN professeur +
   PPO atteint −0,156, contre −0,126 pour le planificateur sans budget, pour un coût environ
   100 fois plus faible (Tps cumulé : médiane 0,040 contre 4,3). Ici, apprendre à décider en une fois est plus rentable que chercher.

---

## 10. Limites de la méthode

- **Myopie du glouton.** Il ne voit qu'un pas devant. Si deux plaques ne servent qu'**ensemble**
  (un composant et son dissipateur), chacune seule peut sembler inutile, et il peut ne jamais
  les raffiner.
- **Pas de retour en arrière.** Un raffinement inutile fait au début est gardé jusqu'au bout.
- **Un seul départ**, contrairement à l'oracle.
- **L'hypothèse de convergence peut tromper.** Plusieurs petits changements peuvent s'additionner
  en une erreur réelle plus grande que chacun d'eux, et faire manquer un dépassement de T_crit.
- **Seulement des raffinements** : le planificateur ne simplifie jamais une plaque. Les plaques
  hors candidates restent au niveau de départ.
- **Coût structurel.** Chaque essai paie le maillage Gmsh. Aucun réglage du planificateur ne
  supprime ce coût fixe : une méthode qui cherche reste chère.

---

## 11. Utilisation

### 11.1 Dans le code

```python
from config import load_config
from generator import generate_assembly
from planificateur import plan, start_level

cfg = load_config()
assemblage = generate_assembly(600000, cfg["generateur"])
res = plan(assemblage, cfg, budget=5, start=start_level(cfg, "8 mm"))

res.action          # niveau choisi pour chaque plaque
res.steps           # pas retenus, avec gain, erreur et seuil estimés
res.resolutions     # toutes les résolutions de la recherche : action -> (N, secondes)
res.seconds         # temps réel de la recherche
res.stop            # "gain", "budget" ou "fin"
```

### 11.2 Les scripts

| Commande | Rôle | Durée (4 processus) |
|---|---|---|
| `uv run python scripts/comparer_planificateur.py` | les deux départs × tous les budgets, uniformes et maillage fin, sur le jeu de test → `results/v3/planificateur.json`, `figures/v3/planificateur_couts.png` | ~15 min |
| `uv run python scripts/choisir_planificateur.py` | choix du meilleur planificateur et du meilleur uniforme sur la calibration → `results/v3/choix_planificateur.json` | ~4 min |
| `uv run python scripts/ajouter_politique.py --nom <nom> --actions <fichier.json>` | ajoute une méthode à une résolution (oracle, H1, GNN, MLP) à `results/v3/planificateur.json` | ~30 s |
| `uv run python scripts/figures_affiche.py` | figures de l'affiche finale → `figures/v3/affiche/en/`, `results/v3/affiche/tableau.csv` | quelques secondes |
| `uv run python scripts/figure_comparaison.py` | figure détaillée planificateur / uniforme / maillage fin / MLP → `figures/v3/comparaison_finale.png` | quelques secondes |
| `uv run pytest tests/test_planificateur.py` | 9 tests, dont un qui vérifie que le planificateur fonctionne même quand les fonctions de la solution fine sont rendues inutilisables | ~15 s |

### 11.3 Ajouter une politique

Il suffit d'écrire ses actions sur le jeu de test dans un fichier JSON
`{"600000": [niveau de chaque plaque], "600001": [...], ...}`, puis :

```
uv run python scripts/ajouter_politique.py --nom ma_politique --actions actions.json
```

Les actions utilisées dans la comparaison finale sont dans `results/v3/affiche/` (oracle, H1,
GNN) et `results/v3/mlp/actions_test_graine_1.json` (MLP, calculées sans torch par
`scripts/actions_mlp_numpy.py`). Pour qu'une nouvelle méthode apparaisse sur les figures, il faut
l'ajouter à la liste `METHODES` de `scripts/figures_affiche.py`.
