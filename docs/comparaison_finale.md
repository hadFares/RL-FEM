# Comparaison finale des méthodes (v3) et borne supérieure de la récompense

Ce document rassemble, sur un même jeu de test et avec une même mesure, les méthodes retenues pour
l'affiche et la présentation. Il donne aussi l'estimation de la borne supérieure de la récompense
fournie par l'oracle.

Scripts : [scripts/figures_affiche.py](../scripts/figures_affiche.py) (figures et tableau),
[scripts/ajouter_politique.py](../scripts/ajouter_politique.py) (mesure d'une politique à une
résolution), [scripts/comparer_planificateur.py](../scripts/comparer_planificateur.py)
(planificateur, uniformes, référence). Données : `results/v3/planificateur.json`,
`results/v3/affiche/tableau.csv`. Figures : `figures/v3/affiche/en/` (PNG et PDF, celles de l'affiche
finale `affiche/poster_en.tex`, en anglais, avec seulement la meilleure GNN).

---

## 1. Cadre commun

Toutes les méthodes résolvent **le même problème** avec **la même récompense** et sont évaluées
sur **les mêmes assemblages**. Le tableau ci-dessous indique où chacun de ces points est fixé ou
vérifié.

| | Valeur | Vérification |
|---|---|---|
| Problème | 10 à 12 plaques, 2 à 8 composants chacun avec sa T_crit, 5 niveaux (1, 2, 4, 8 mm, un nœud) | `config/v3.json`, empreinte physique `bde915c09e` (identique sur les branches complexification-modele, mlp-v3-calibre et reparation-gnn) |
| Récompense | r = −(Tps + 10·Err + 30·Seuil), δ = 5 K, τ = 2 K | configuration gelée après la calibration |
| Jeu de test | graines 600000 à 600099 (100 assemblages) | jamais utilisé pour un choix de réglage |

La récompense a trois termes :
- Tps = (N / N_f)^(3/2) mesure le coût de calcul ;
- Err est l'écart moyen |T_f − T_g| rapporté à l'échauffement ΔT_f ;
- Seuil = (1/m) Σ_j |S_j(M_j^g) − S_j(M_j^f)| mesure si le modèle simplifié donne le même verdict
  « le composant j dépasse ou non sa T_crit » que le maillage fin, avec
  S_j(T) = σ((T − (T_crit,j − δ)) / τ).

**Mesure commune.** Chaque action est résolue sur la même machine, avec le même code
(`one_resolution`), puis comparée à la référence fine. Pour une méthode à une seule résolution, la
pénalité vaut −r. Pour le planificateur, la pénalité « effective » compte le Tps de **toutes** ses
résolutions.

## 2. Méthodes retenues

| Méthode | Ce qu'elle fait | Réglage |
|---|---|---|
| Maillage fin | 1 mm partout : la référence (r = −1) | — |
| Tout à 2 mm | meilleur maillage uniforme | choisi sur la calibration |
| Heuristique H1 | niveau a sur les plaques qui portent un composant, b sur leurs voisines, c ailleurs | (a, b, c) = (2, 4, 8 mm), choisi sur la calibration |
| Planificateur | recherche gloutonne sans solution fine ([planificateur.md](planificateur.md)) | départ 8 mm, budget 20, choisi sur la calibration |
| MLP par plaque (PPO) | même petit réseau appliqué à chaque plaque, avec 5 caractéristiques de voisinage | graine 1 (meilleure aussi sur les assemblages de suivi de l'entraînement : −0,196 contre −0,200) |
| GNN : PPO seul | GNN résiduelle à 3 couches, PPO de zéro ([rapport_reparation.md](rapport_reparation.md)) | `results/v3/ppo_residuelle/` |
| GNN : professeur + PPO | même GNN, pré-entraînée sur le professeur « un pas », puis réglée par PPO | `results/v3/ppo_ft/` |
| Oracle | descente plaque par plaque à plusieurs départs, avec la solution fine | voir section 3 |

H2 et l'ancien GNN v3 (le « réseau mort », qui choisissait « tout à 4 mm ») ne sont pas retenus.

## 3. Borne supérieure : l'oracle sur le jeu de test

**Données.** Il y a deux exécutions de l'oracle sur les 100 assemblages de test.
- `results/v3/oracle_test.json` : départs uniformes 2, 4 et 8 mm, environ 1 043 résolutions par
  assemblage, 35 min de calcul. r moyen = **−0,0998**.
- `results/v3/eval_reparation.json` : les mêmes départs, plus l'action de chaque GNN comme départ
  supplémentaire, environ 1 883 résolutions par assemblage. r moyen = **−0,0991**.

**Méthode.** L'oracle part de chaque action de départ. À chaque pas, il change le niveau de la
plaque qui améliore le plus r. Il s'arrête quand plus aucun changement d'une seule plaque
n'améliore r, et garde la meilleure action trouvée. Contre la recherche exhaustive, sur
20 assemblages de 5 plaques, il retrouve 99,96 % de la marge et l'optimum exact dans 19 cas sur 20
(configuration gelée, [rapport_v3.md](rapport_v3.md), section 4).

**Ce que vaut la borne.** L'oracle donne une action **atteignable**. Ce n'est donc pas une borne
prouvée : l'optimum réel peut être un peu meilleur. C'est la meilleure **estimation** de la
récompense maximale dont on dispose. L'oracle a besoin de la solution fine et d'environ
1 900 résolutions : c'est une référence, pas une méthode utilisable.

**Sensibilité à la machine.** Les actions de l'oracle, résolues à nouveau sur une autre machine,
donnent **−0,1054** au lieu de −0,0991. Pour les autres méthodes, l'écart reste sous 0,002
(H1 : −0,1931 contre −0,1934 ; GNN professeur + PPO : −0,1556 contre −0,1559 ; MLP : identique).
Explication la plus probable : les maillages Gmsh diffèrent légèrement d'une machine à l'autre.
L'oracle essaie environ 1 900 actions et garde la meilleure, donc il retient aussi celles qui
profitent de ces petites variations. C'est surtout vrai quand un composant est à la limite de sa
T_crit, à cause du poids γ = 30 du terme Seuil. Exemple : l'assemblage 600044 vaut −0,149 sur la
machine de l'oracle et −0,345 ici. Les figures ci-dessous utilisent la valeur mesurée ici
(−0,1054), pour que toutes les méthodes soient mesurées de la même façon. Avec −0,0991, chaque
part de la marge baisse d'environ 3 points.

## 4. Résultats sur les 100 assemblages de test

**Part de la marge.** C'est la part du gain possible entre « tout à 2 mm » (0 %) et l'oracle
(100 %) : (pénalité(2 mm) − pénalité) / (pénalité(2 mm) − pénalité(oracle)).

| Méthode | Pénalité −r | Part de la marge | Coût (% du fin) | Erreur (K) | Surchauffes ratées (sur 180) | Mieux que H1 (sur 100) |
|---|---|---|---|---|---|---|
| Oracle | 0,105 | 100 % | 4,8 % | 0,12 | 0 | 97 |
| **GNN : professeur + PPO** | **0,156** | **64 %** | 4,9 % | 0,11 | **0** | **86** |
| GNN : PPO seul | 0,164 | 58 % | 4,0 % | 0,14 | 1 | 77 |
| MLP par plaque | 0,177 | 49 % | 4,6 % | 0,10 | 1 | 77 |
| Heuristique H1 | 0,193 | 37 % | 6,3 % | 0,11 | 1 | — |
| Tout à 2 mm | 0,246 | 0 % | 14,4 % | 0,06 | 0 | 4 |
| Planificateur (20 résolutions) | 0,452 | −147 % | 21,8 % (cumulé) | 0,27 | 3 | 1 |
| Maillage fin | 1,000 | −538 % | 100 % | 0 | 0 | 2 |

Sur 522 composants, 180 dépassent réellement leur T_crit. Le planificateur seul, si l'on ne
compte que sa dernière action (une résolution), vaut −0,255 (−7 %).

**À retenir.**
1. **Les trois politiques apprises font mieux que la meilleure règle écrite à la main (H1).** La
   GNN professeur + PPO récupère 64 % du gain possible. Elle fait mieux que H1 sur 86 assemblages
   sur 100, calcule environ 20 fois moins que le maillage fin et ne rate aucune surchauffe.
2. **Le graphe aide, à architecture saine.** Avec le même entraînement (PPO seul), la GNN fait
   58 % et le MLP par plaque 49 %. L'ancienne GNN (−86 %) ne perdait pas à cause du graphe mais
   parce que son réseau était mort ([rapport_reparation.md](rapport_reparation.md)).
3. **Chercher sans solution fine ne paie pas ici.** Les 20 résolutions du planificateur coûtent
   plus que ce que la recherche fait gagner. Même sa dernière action reste sous « tout à 2 mm »,
   parce qu'il estime l'erreur et le seuil sans la référence.
4. **Le terme Seuil est respecté.** Les méthodes apprises ratent au plus 1 surchauffe sur 180.

## 5. Figures

| Figure | Message | Public |
|---|---|---|
| `figures/v3/affiche/en/part_de_la_marge` | **figure principale** : quelle part du gain possible chaque méthode récupère | affiche et présentation |
| `figures/v3/affiche/en/cout_securite` | deux panneaux sur les mêmes lignes : coût, surchauffes ratées | affiche (résultats détaillés) |
| `figures/v3/affiche/en/exemple_maillages` | sur un assemblage de test, où H1, la GNN et l'oracle raffinent | présentation (intuition) |

Assemblage d'exemple : le 600022. Il a été choisi automatiquement, comme cas de gain médian de la
GNN sur H1 parmi les assemblages à 10 plaques où l'oracle fait mieux que la GNN, qui fait
elle-même mieux que H1. H1 met à 2 mm toutes les plaques qui portent un composant. La GNN et l'oracle se
comportent autrement :
- ils gardent 2 mm sur la plaque dont les deux composants sont à 3–6 K de leur T_crit, là où le
  verdict est incertain ;
- ils laissent à « un nœud » une plaque dont le composant dépasse sa T_crit de 25 K, car un
  maillage grossier y donne le même verdict ;
- ils grossissent les grandes plaques.

C'est le terme Seuil qui apparaît ici : on raffine là où la décision « dépasse ou non » est en
jeu, pas partout où il y a un composant.

## 6. Limites

- Une seule graine d'entraînement par GNN, et 100 assemblages de test. Les écarts entre les deux
  GNN et le MLP sont de l'ordre de l'erreur type (environ 0,01 en r).
- La borne de l'oracle est une estimation (section 3), sensible à la machine d'environ 0,006.
- Le MLP n'a pas pu être relancé sur cette machine (torch indisponible sur macOS x86_64). Ses
  actions viennent d'une inférence numpy ([scripts/actions_mlp_numpy.py](../scripts/actions_mlp_numpy.py)),
  qui reproduit exactement la répartition des niveaux publiée par Karamba Touré.
