# Rapport v2 : pourquoi la nuit 1 a peu appris, et ce que change un nouvel entraînement

Branche `v2-recompense-et-entrainement`, partie de `nuit-ppo-gnn` (rien n'a été poussé, `main` n'a pas été touché). Nuit du 1er décembre 2026, de 02:10 à ~__FIN__.

<!-- RESUME -->

## 1. Alertes : ce qui s'écarte des points validés

- **La récompense change (F2 et §3.2, points validés).** Tu l'as autorisé explicitement. Err est maintenant **relatif** : Err / ΔT_f, où ΔT_f = max T_f − T_∞ est l'échauffement de la référence fine. **β passe de 0,1 K⁻¹ à 30, sans unité.**
  - « β le plus petit des poids » n'a plus de sens strict, puisque β n'a plus la même unité qu'α et γ.
  - Pour un assemblage d'échauffement médian (ΔT_f ≈ 26 K), β = 30 équivaut à β ≈ 1,15 K⁻¹, soit plus qu'α = 1. Pour un assemblage très chaud (ΔT_f = 680 K), il équivaut à 0,04 K⁻¹.
  - α = 1, γ = 2, l'exposant 3/2, δ et τ sont inchangés.
- **Le problème physique ne change pas.** Mêmes assemblages, mêmes graines, même jeu de test (100 assemblages, graines [600000, 600100)), même GNN, mêmes 19 entrées, même loi produit, même PPO. Seules la récompense et trois réglages de PPO changent (section 3). J'ai choisi de ne pas toucher au générateur : cela garde la comparaison avec la nuit 1 exacte, et l'analyse montre que la cause principale est ailleurs (section 2).
- **Tous les choix de la v2 ont été faits sur des données d'entraînement**, sans regarder le jeu de test : 240 tables exhaustives d'assemblages d'entraînement (graines 0 à 239), dont 40 tenues à l'écart pour la validation. Le jeu de test ne sert qu'à l'évaluation finale.
- **Un seul entraînement par configuration (une graine).** Dans le diagnostic par gradient exact, deux graines donnent 58 % et 68 % de la marge comblée : il faut lire les écarts de quelques points avec prudence.
- La configuration de la nuit 1 (`config/nuit.json`) et ses résultats (`results/`, `figures/`, `docs/rapport_nuit.md`) ne sont pas modifiés. La v2 a ses propres fichiers : `config/v2.json`, `results/v2/`, `figures/v2/`. Le code accepte les deux configurations, et les 47 tests de la nuit 1 passent toujours.

## 2. Pourquoi la nuit 1 a peu appris

Rappel : sur le test, la GNN de la nuit 1 faisait r = −0,0547, contre −0,0564 pour tout G et −0,0450 pour l'optimum. Elle comblait ~15 % de l'écart et ne choisissait jamais F.

Pour séparer les causes, j'ai calculé les tables exhaustives (les 3^n actions) de 240 assemblages d'entraînement (`scripts/tables_entrainement.py`, ~30 min avec 8 processus). Sur ces tables, on peut recalculer la récompense pour n'importe quels poids sans nouvelle résolution. On peut aussi entraîner la GNN avec le **gradient exact** de l'espérance de la récompense, Σ_a π(a|s) r(s, a), qui supprime tout le bruit d'échantillonnage de PPO (`scripts/gradient_exact.py` : 200 tables pour l'apprentissage, 40 pour la validation).

### Cause 1, la principale : l'optimisation s'effondre sur « tout G », même avec un gradient parfait

Avec le gradient exact et sans bonus d'entropie, la politique converge vers « tout G » en moins de 50 époques, puis ne bouge plus. C'est vrai pour les deux récompenses, avec ou sans entrées supplémentaires, et avec les deux normalisations : 0 % de la marge comblée, même sur les assemblages d'apprentissage.

Le mécanisme est le suivant :
1. Au départ, la politique est presque uniforme.
2. *En moyenne sur toutes les plaques*, choisir F coûte très cher (Tps) et choisir U est risqué (Err, Seuil) : le gradient fait donc baisser P(F) et P(U) partout en même temps, avant que le réseau ait appris *sur quelles plaques* F ou U paient.
3. Une fois P(G) ≈ 1, le gradient du softmax s'annule (il est proportionnel à π(1 − π)), et la politique reste bloquée sur ce plateau.

Ce que coûte la perte d'un niveau se mesure sur les tables d'entraînement, avec la meilleure action qui n'utilise jamais ce niveau :

| récompense | sans F | sans U |
|---|---|---|
| nuit 1 | **26 %** de la marge | 80 % |
| v2 | 5 % | **96 %** |

**Une politique qui ne choisit jamais F ne pouvait donc pas combler plus d'environ un quart de la marge de la nuit 1** ; la GNN de la nuit 1 en a comblé 15 % sur le test.

C'est exactement ce qu'on voit dans le journal de la nuit 1. F représentait 36 % des tirages à l'itération 1, 7,6 % à l'itération 10, 5 % à l'itération 50, puis 0,2 % à partir de l'itération 100, et n'est jamais revenu. Le bonus d'entropie de 0,1 a seulement gardé U en vie (~30 %).

| gradient exact, Err relatif, β = 30 | marge comblée, assemblages vus | assemblages non vus |
|---|---|---|
| sans bonus d'entropie | 0 % | 0 % |
| bonus 0,05 | 0 % | 0 % |
| **bonus 0,2** | **91 %** | **58 %** (graine 0), **68 %** (graine 1) |
| bonus 0,5 | 84 % | 61 % |

La « marge comblée » vaut (r(politique) − r(tout G)) / (r(optimum) − r(tout G)), avec la politique jouée en argmax.

### Ce n'est pas un problème de représentation

Entraînée par **imitation** de l'action optimale (entropie croisée plaque par plaque), la même GNN reproduit l'optimum sur **100 %** des assemblages d'apprentissage. Elle généralise à **54 %** de la marge sur les assemblages non vus, avec seulement 200 exemples (PPO en voit 2 000). Le réseau et les 19 entrées suffisent donc. La loi produit n'est pas en cause non plus : l'optimum déterministe est toujours représentable par une loi produit.

J'ai aussi essayé d'ajouter deux entrées tirées d'une résolution tout U, qui coûte ~0,01 s et donne la température de chaque plaque. Elles n'aident pas, et nuisent même à la généralisation : 45 à 51 % de la marge sur les assemblages non vus avec le gradient exact (contre 58 à 68 % sans), et 25 % en imitation (contre 54 %). Je les ai écartées.

### Cause 2 : avec β = 0,1 K⁻¹, il y a peu à gagner, et ce peu est concentré sur quelques assemblages chauds

Sur les 240 tables d'entraînement (`scripts/analyse_v2.py`, `results/v2/analyse_recompense_train.json`) :

| récompense | r(optimum) | r(tout G) | marge relative | F / G / U dans l'optimum | tout G optimal | marge portée par 10 % des assemblages | bruit porté par 10 % des assemblages |
|---|---|---|---|---|---|---|---|
| nuit 1 : Err en K, β = 0,1 | −0,047 | −0,073 | 0,36 | 4,6 / 62,9 / 32,5 % | 18 % | **79 %** | **39 %** |
| Err en K, β = 1 | −0,144 | −0,349 | 0,59 | 15,5 / 70,3 / 14,2 % | 27 % | 65 % | 49 % |
| **v2 : Err relatif, β = 30** | −0,146 | −0,244 | 0,40 | **16,7 / 69,5 / 13,8 %** | 22 % | **46 %** | **25 %** |
| Err relatif, β = 100 | −0,273 | −0,712 | 0,62 | 29,1 / 61,7 / 9,2 % | 5 % | 32 % | 23 % |

- **Marge relative** : (r(optimum) − r(tout G)) / |r(tout G)|, sur la meilleure action uniforme, qui est tout G dans tous les cas.
- **Bruit** : écart-type de r sous une politique non informée (F, G, U) = (5 %, 65 %, 30 %).

Lecture :
- Avec la récompense de la nuit 1, la marge se trouve presque entièrement dans quelques assemblages, ceux où il faut F sur la plaque chaude. Ce sont les plus rares et les plus difficiles à apprendre. F ne forme que 4,6 % des niveaux optimaux.
- La cause est que Err est en kelvins : il croît avec l'échauffement (corrélation 0,91 entre log Err et log ΔT_f, mesurée en T4). Les assemblages chauds dominent donc à la fois la récompense et le bruit du gradient. C'était la « limite connue » des consignes (§3.3).
- Augmenter β en kelvins agrandit la marge, mais concentre encore plus le bruit (49 % pour β = 1).
- Err relatif corrige les deux : il rend β comparable d'un assemblage à l'autre.

Le diagnostic par gradient exact le confirme. Avec la récompense de la nuit 1 et un bonus d'entropie de 0,2, on comble 81 % de la marge sur les assemblages vus, mais seulement **23 à 33 % sur les non vus**, contre 58 à 68 % avec Err relatif.

### Cause 3, secondaire : le temps ne départage presque pas G et U

Tps(tout G) ≈ 0,0125 et Tps(tout U) ≈ 0,0003. Le maillage G a déjà ~18 fois moins de nœuds que le fin, ce qui donne un gain de ~75 sur Tps. Passer de G à U ne fait donc gagner au plus que ~0,012. Avec β = 0,1, choisir entre G et U revient à comparer des centièmes, ce qui explique qu'il y ait si peu à gagner sur tout G. Je n'ai pas modifié ce point (niveaux de maillage, exposant), qui touche au problème lui-même (section 6).

## 3. Ce que change la v2

| | nuit 1 | v2 | pourquoi (mesures en section 2) |
|---|---|---|---|
| Err | moyenne des E_i, en K | moyenne des E_i / ΔT_f, sans unité | rend β comparable entre assemblages ; marge et bruit moins concentrés |
| β | 0,1 K⁻¹ | 30 | F 16,7 %, G 69,5 %, U 13,8 % dans l'optimum ; tout G optimal dans 22 % des assemblages seulement ; marge relative 0,40 |
| bonus d'entropie (loi jointe) | 0,1 | 0,2 | sous ~0,1, effondrement même avec le gradient exact ; 0,2 → 58 à 68 % de la marge sur les assemblages non vus |
| normalisation des avantages | sur le lot | par assemblage (écart-type de ses G tirages, ε = 1e-4) | chaque assemblage pèse autant dans le gradient, au lieu d'un poids proportionnel à l'étalement de ses récompenses |
| tirages par assemblage G | 8 | 16 (mini-lots de 64) | ligne de base leave-one-out moins bruitée, même nombre de mises à jour par itération |
| budget | 5 000 itérations, 150 min max | 6 000 itérations, 100 min max, 7 processus | une itération coûte ~2 fois plus |

**Inchangés** : assemblages, graines, jeu de test, α = 1, γ = 2, exposant 3/2, δ = 5 K, τ = 2 K, GNN (K = 5, 64 neurones cachés), 19 entrées, loi produit, PPO (écrêtage 0,2, 4 passes, lr 3·10⁻⁴, B = 16), argmax au déploiement.

**Ablation** : un second entraînement, lancé en parallèle, garde la récompense de la nuit 1 et prend les trois corrections d'optimisation de la v2 (`config/v2_ablation.json`). Il répond à la question : « corriger PPO aurait-il suffi ? »

<!-- SECTIONS 4-6 -->
