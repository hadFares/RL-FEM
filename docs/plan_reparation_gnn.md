# Plan : réparer la GNN, la pré-entraîner sur le professeur « un pas », puis PPO

But : des résultats présentables demain. Base : la branche `complexification-modele` avec le
travail en cours (`src/imitation_complete.py`, `oracle.plate_costs`, option `--figures` de
`src/evaluate.py`, `tests/test_imitation.py`). Le jeu de test ne sert à aucun choix. La configuration
physique gelée (`config/v3.json`, empreinte `bde915c09e`) n'est pas touchée : tous les nouveaux
réglages passent par des options en ligne de commande.

## 1. Ce qui a raté (rappel, mesuré le 2 décembre)

- **Réseau mort** (modèles PPO local et seconde machine) : 11 couches tanh sans résiduel ni
  normalisation. La couche 8 est saturée à 100 %, les couches 1 à 8 reçoivent un gradient de
  ~1e-15 (sous l'epsilon d'Adam, 1e-8). Dès l'initialisation, la couche 1 reçoit ~1e-9 fois le
  gradient de la tête. La sortie ne dépend pas des composants (P(niveau 2) = 0,474 avec, 0,471
  sans) mais du contact total (corrélation 0,91).
- **Mérite** : sous la loi de PPO, une seule plaque porte 72 % de la variance de r. Le rapport
  signal/bruit d'un tirage pour le choix d'une plaque est de ~0,1 en médiane.
- **Récompense presque séparable** : appliquer ensemble le meilleur changement de chaque plaque
  depuis « tout à 2 mm » prend 88 % de la marge de l'oracle (50 assemblages de calibration,
  médiane 93 %, pire −39 %), pour ~46 résolutions par assemblage contre ~2 000 pour l'oracle.
- Ne sont pas des causes : le budget (6 000 itérations, même plateau), le coefficient d'entropie.

## 2. Réévaluation des propositions

| proposition | décision | raison |
|---|---|---|
| A. Réseau résiduel (LayerNorm, K = 3, X envoyé à la tête) | **gardée** | bloquant : rien d'autre ne peut marcher sans ça ; du code seulement |
| B. Test d'architecture par imitation de H1 | **gardée** (T3) | H1 est une fonction exacte des entrées et du graphe : un réseau sain doit l'apprendre à ~100 %. Étiquettes gratuites sur 2 000 assemblages, ~5 min |
| Imitation de H1 comme point de départ de secours | **gardée** | sous-produit de T3, aucun coût en plus |
| Professeur « un pas » comme pré-entraînement | **gardée** (T1, T5) | 88 % de la marge comme cible, ~45 min de résolutions pour 2 000 assemblages ; c'est aussi un mérite par plaque exact, calculé une fois |
| Instrumentation de PPO, sans règle de relance | **gardée**, minimale (T4) | une relance repartirait d'une politique neuve et effacerait le pré-entraînement ; les nouvelles colonnes auraient montré l'échec en 5 min |
| PPO de zéro avec le réseau réparé | **gardée** (T7, seconde machine) | isole l'effet de l'architecture : c'est le résultat RL |
| PPO en réglage fin depuis le professeur | **gardée** (T6) | dit si PPO corrige les interactions que le professeur ignore (pire cas −39 %) |
| Oracle par descente complète comme cibles (mode actuel d'`imitation_complete`) | écartée pour demain | ~10 fois plus cher par assemblage (1 h 30 pour 500) pour quelques points de marge en plus |
| Test croisé sur les 50 cibles de l'oracle | écartée | redondant : T5 mesure déjà r exact sur ces 50 assemblages |
| H2 (imitation, entrée de résolution grossière) | écartée | décision du 2 décembre |
| Imitation auxiliaire décroissante pendant PPO | écartée | décision du 2 décembre |
| Mérite par plaque dans PPO (décomposer Tps, Err, Seuil) | écartée pour demain | il faudrait N et Err par plaque, donc changer `raw_terms` et refaire les caches ; c'est aussi une décision de modélisation |
| Contrefactuel par tirage, G = 16 | écartées | ×12 ou ×2 en calcul ; quand une plaque porte 72 % de la variance, doubler G aide peu |
| Écrêtage plaque par plaque | écartée pour demain | gain incertain, et un changement de plus brouille la comparaison PPO |
| Curriculum (n = 3 à 6) | écartée | l'obstacle était l'architecture ; ça ajouterait une phase d'entraînement |
| Plus de budget, autre lr, autre coefficient d'entropie | écartées | ne sont pas des causes |

## 3. Calendrier

Tout tourne sur une seule machine, celle qui a le cache (la seconde machine n'est pas disponible).

| créneau (départ 16 h 30) | calcul | travail en parallèle |
|---|---|---|
| 16:30 – 16:50 | — | T0, T1 (code) |
| 16:50 – 17:15 | T1 : cibles n = 1 000 (~22 min) | T2 (code) |
| 17:15 – 17:40 | T1 : cibles n = 2 000 (~22 min) | T3 : test H1 (~5 min, un seul fil, **G1**) |
| 17:40 – 18:10 | — | T4 (code) |
| 18:10 – 18:50 | T5 : pré-entraînement (**G2**) | code de T8 |
| 18:50 – 19:50 | T6 : réglage fin PPO (~55 min) | T9 : script de diagnostic |
| 19:50 – 20:30 | T8 : évaluation sur le test (sans ppo_residuelle) | — |
| 20:30 – 21:50 | T7 : PPO résiduel de zéro (~1 h 20) | T9 : rapport |
| 21:50 – 22:10 | T8 relancé avec ppo_residuelle (le reste est relu dans le cache) | — |

Le matin sert de marge.

## 4. Tâches

### T0. Base (5 min)

Commiter le travail en cours (imitation complète, `plate_costs`, `--figures`, tests) et les
résultats de la seconde machine (`results/v3/ppo_machine2/`, déjà restaurés). Créer la branche
`reparation-gnn`. `config/v3.json` n'est pas modifié ; la branche `ppo-machine2` n'est pas fusionnée
(elle changeait le budget et les processus dans la configuration).

### T1. Cibles du professeur « un pas » (20 min de code, ~45 min de calcul)

`src/imitation_complete.py`, étape `cibles`, nouvelle option `--un-pas` :
- base b = action uniforme au meilleur niveau de la calibration (niveau 1, tout à 2 mm) ;
- par paquet de 100 assemblages, **un seul** `ev.ensure` sur la base, ses n (L − 1) voisins de
  tous les assemblages du paquet. Appeler `plate_costs` assemblage par assemblage ne ferait que
  2 tâches de 24 actions, donc 2 processus occupés sur 10 ;
- C = `plate_costs(ev, k, b, rc)` (lu dans le cache), C⁺ = C − min_l C (≥ 0, nul au meilleur
  niveau de chaque plaque), cible a = argmin_l C ; `ev.ensure` sur a, puis r(a) ;
- on garde par assemblage `action` = a, `r` = r(a), `r_meilleur_uniforme` = r(b),
  `resolutions` = n (L − 1) + 2, `couts` = C⁺ : l'étape `apprentissage` les lit sans changement ;
- dans `cibles.json`, on ajoute `"mode": "un_pas"` ; on refuse de compléter un fichier d'un autre mode.

Test (`tests/test_imitation.py`, avec `FakeEvaluator`) : récompense séparable, l'action « un pas »
égale la cible et C⁺ ≥ 0.

```
uv run python src/imitation_complete.py cibles --un-pas --n 1000 --dossier results/v3/professeur_un_pas
uv run python src/imitation_complete.py cibles --un-pas --n 2000 --dossier results/v3/professeur_un_pas
```

Contrôle : la part moyenne de la marge de a au-dessus de b doit être du même ordre que les 88 %
de la calibration (`cibles.log`).

### T2. Réseau résiduel (30 min)

`src/policy.py`, nouvelle classe `ResGNNPolicy`, même interface que `GNNPolicy` (tampons
`x_mean`, `x_std`, `a_scale`, méthodes `set_normalization`, `logits`, `log_probs`, `forward`) :

```
X̃ = (X - x_mean) / x_std,   Ã = a_scale · A          (somme pondérée par le contact, comme avant)
Z⁰ = enc(X̃)                                          (MLP 24 -> 64 -> 64)
Zᵏ = LayerNorm(Zᵏ⁻¹ + upd_k([Zᵏ⁻¹, Ã msg_k(Zᵏ⁻¹)])),  k = 1..K   (sans tanh)
logits = rho([Zᴷ, X̃])                                 (dernière couche × 0,01, biais nul)
```

- attribut `architecture` (`"profonde"` pour `GNNPolicy`, `"residuelle"` pour la nouvelle) ;
  `make_policy(in_dim, K, hidden, L, architecture="profonde")` choisit la classe ;
- `train.model_record` enregistre `architecture` ; `evaluate.load_policy` la relit
  (`"profonde"` par défaut, donc les anciens modèles se chargent sans changement) ;
- K = 3 par défaut pour l'architecture résiduelle. `cfg["K"]` (11) reste tel quel : le test du
  générateur s'en sert (diamètre ≤ K).

Tests (`tests/test_policy_residuelle.py`) : équivariance par permutation des plaques ; P de forme
(L, n), colonnes de somme 1 ; à l'initialisation, norme du gradient de la première couche ÷ norme
de celui de la tête > 1e-3 (l'ancienne architecture donne ~1e-9 : c'est le test de non-régression
de l'échec).

### T3. Test d'architecture sur H1 (30 min de code, ~5 min de calcul) → G1

`scripts/imitation_h1.py` (pas `test_h1.py` : pytest le ramasserait) : étiquettes `baselines.h1_action(a, *cal["H1"])` sur les graines
d'entraînement 0 à 1 999, sans résolution. Apprentissage sur 0 à 1 599, mesure sur 1 600 à 1 999.
Entropie croisée, Adam 1e-3, lots de 32 graphes, 20 époques. Trois réseaux : profond K = 11
(actuel), résiduel K = 3, résiduel K = 0 (sans graphe). Mesure : accord plaque par plaque sur les
assemblages tenus à l'écart, global et par type de plaque (composant, voisine, loin). On garde
le résiduel K = 3 dans `results/v3/h1/model.pt` (départ de secours) ; on écrit `results/v3/h1/imitation_h1.json`.

**G1** : résiduel K = 3 ≥ 95 % (≥ 90 % sur les voisines). Attendu : profond nettement plus bas ;
sans graphe incapable de distinguer « voisine » de « loin », ce qui mesure l'apport du graphe.
Si G1 échoue : 30 min de débogage au plus, puis repli sur le résiduel K = 0.

### T4. PPO : options, instrumentation, meilleur point (40 min)

`src/train.py` :
- options `--architecture`, `--K`, `--init <model.pt>` (charge les poids, refuse si l'architecture
  ou K diffèrent), `--sans-relance` (désactive les deux règles), `--lr`, `--entropie`,
  `--iterations`, `--budget-minutes` (remplace `budget.minutes_entrainement` et la tranche de
  60 min : un seul lancement) ;
- journal par itération (`train_log.csv`) : `frac_ecretee` (part des échantillons avec
  |ratio − 1| > écrêtage) et `kl` (moyenne de logp_old − logp_new), sur la dernière passe ;
- toutes les 100 itérations (`train_eval.csv`) : `p01_composant` et `p01_sans` = P(niveau ≤ 1)
  moyen sur les plaques avec et sans composant du suivi, et `argmax_non_uniforme` = part des
  assemblages de suivi dont l'argmax n'est pas une action uniforme ;
- `model_meilleur.pt` est réécrit quand r déterministe sur le suivi s'améliore.

### T5. Pré-entraînement sur le professeur (~40 min de calcul) → G2

`src/imitation_complete.py`, étape `apprentissage` : options `--architecture` et `--K` passées à
`make_policy`. Le reste existe déjà : arrêt précoce sur le r des graines 0 à 49, comparaison à
l'oracle, au meilleur uniforme, à H1 et à H2 sur les 50 assemblages de calibration, courbe
d'apprentissage, ablation sans graphe.

```
uv run python src/imitation_complete.py apprentissage --dossier results/v3/professeur_un_pas \
    --architecture residuelle --K 3 --pertes dure,douce:0.003,regret --tailles 250,500,1000
```

**G2** : part de la marge sur la calibration ≥ 50 % (H1 24 %, H2 26 % sur ces assemblages).
- Si la courbe monte encore entre 1 000 et 1 950 assemblages, c'est un résultat à montrer, sans
  rallonger les cibles.
- Si G2 échoue : T6 part de `results/v3/h1/model.pt`.

### T6. Réglage fin PPO depuis le professeur (machine 1, ~55 min)

```
uv run python src/train.py --architecture residuelle --K 3 --init results/v3/professeur_un_pas/model.pt \
    --sans-relance --lr 1e-4 --entropie 0.01 --iterations 2000 --budget-minutes 70 --dossier results/v3/ppo_ft
```

lr et entropie sont réduits : avec un avantage commun dont le rapport signal/bruit par plaque est de
~0,1, les réglages v3 effaceraient la politique de départ. Le modèle retenu est
`model_meilleur.pt` (meilleur r déterministe sur le suivi, des assemblages d'entraînement).

### T7. PPO de zéro, réseau résiduel (après la première évaluation, ~1 h 20)

```
uv run python src/train.py --architecture residuelle --K 3 --sans-relance --iterations 3000 \
    --budget-minutes 90 --dossier results/v3/ppo_residuelle
```

3 000 itérations au lieu de 6 000 : le plateau v3 apparaissait dès 100 itérations, et les colonnes
de T4 disent vite si la politique distingue les plaques. On peut prolonger pendant la nuit avec
`--resume` si la courbe monte encore.

Réglages PPO de la v3 (lr 3e-4, entropie 0,1365, G = 8) : seule l'architecture change par rapport
au rapport v3. Lecture à 200–500 itérations : `p01_composant` doit se séparer de `p01_sans`.
Sinon, l'architecture seule ne suffit pas à PPO (problème de mérite), ce qui est aussi un résultat.

### T8. Évaluation sur le test (30 min de code, 20 à 40 min de calcul)

`src/evaluate.py` : option répétable `--gnn nom=chemin/model.pt`. Pour chaque modèle, l'argmax est
ajouté aux méthodes, en tenant compte de `sans_graphe` dans le fichier du modèle. Les actions des
trois GNN principales (professeur, ppo_ft, ppo_residuelle) servent de départs supplémentaires à
l'oracle (règle de ND09). On ajoute les écarts appariés de chaque GNN contre le meilleur uniforme,
H1 et H2. L'ancien PPO reste la valeur par défaut de `--ppo` : il est relu dans le cache.

```
uv run python src/evaluate.py --departs 1,2,3 --aleatoire 16 \
    --gnn professeur=results/v3/professeur_un_pas/model.pt \
    --gnn professeur_sans_graphe=results/v3/professeur_un_pas/model_sans_graphe.pt \
    --gnn ppo_ft=results/v3/ppo_ft/model_meilleur.pt \
    --gnn ppo_residuelle=results/v3/ppo_residuelle/model_meilleur.pt \
    --gnn imitation_h1=results/v3/h1/model.pt \
    --sortie results/v3/eval_reparation.json --figures figures/v3/reparation
```

### T9. Figures et rapport (1 h)

- `scripts/diagnostic_couches.py` : saturation, dispersion entre plaques et gradient par couche,
  pour l'ancien modèle (local et seconde machine) et le nouveau. Il reprend le script de diagnostic
  du 2 décembre et produit la figure qui montre pourquoi l'ancienne GNN était morte.
- `docs/rapport_reparation.md` : diagnostic ; G1 (tableau H1) ; pré-entraînement (calibration,
  courbe, sans graphe) ; PPO de zéro et réglage fin (courbes, colonnes de T4) ; tableau du test avec
  écarts appariés.

## 5. Réglages choisis par défaut (à contester avant T2)

- K = 3, résiduel + LayerNorm, X envoyé à la tête, agrégation par somme pondérée par le contact.
- Base du professeur : tout à 2 mm ; 1 000 puis 2 000 assemblages.
- Pertes essayées : dure, douce:0.003, regret ; la retenue est choisie par la règle déjà codée
  (r sur les graines 0 à 49).
- Réglage fin : lr 1e-4, entropie 0,01, 2 000 itérations. PPO de zéro : réglages v3 inchangés.
- Une seule graine par entraînement PPO (à dire dans le rapport).

## 6. Ce qu'on présente demain

1. Pourquoi PPO v3 a échoué : figure couche par couche, sortie qui dépend du contact et pas des composants.
2. Le réseau réparé apprend H1 et l'ancien non (G1).
3. Pré-entraînement sur le professeur : part de la marge sur le test, contre H1, H2 et l'oracle ;
   apport du graphe (sans graphe) ; courbe d'apprentissage.
4. PPO : de zéro avec le réseau réparé, et en réglage fin depuis le professeur.
