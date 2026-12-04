# Rapport de la nuit du 30 novembre au 1er décembre 2026 : politique GNN entraînée par PPO

Branche `nuit-ppo-gnn`. Les consignes, le plan, le journal de la nuit et les tests d'acceptation
(`tests/acceptance/`) ont été retirés du dépôt le 4 décembre 2026 ; ils restent dans l'historique
git (commit `be087e5`). Toutes les tâches T0 à T9 sont faites ; aucune n'est bloquée.

En bref : la chaîne complète tourne (récompense, recherche exhaustive, GNN équivariant, PPO, évaluation). La politique apprend quelque chose, mais peu. Sur 100 assemblages de test, elle fait r = −0,0547, contre −0,0564 pour « tout G » et −0,0450 pour l'optimum exhaustif : elle comble environ 15 % de l'écart entre tout G et l'optimum. Elle ne choisit jamais le niveau F, et c'est là qu'est 70 % de ce qui lui manque.

## 1. Alertes

**A1. Signal d'apprentissage faible ; le critère du plan ne le mesure pas bien.**
Le critère de T7 (r de la politique déterministe > r de la politique aléatoire, sur 50 assemblages d'entraînement) est rempli : −0,0840 contre −0,4314. Mais « tout G » le remplit aussi (−0,0869), et c'était déjà l'argmax de la politique à l'initialisation. Il ne prouve donc pas l'apprentissage. Mesures plus exigeantes :
- sur les 50 assemblages de suivi (entraînement, `scripts/diagnostic_suivi.py`) : argmax −0,0840, tout G −0,0869, loi stochastique −0,0876, meilleure action « un seul U, le reste G » choisie par oracle −0,0835 ;
- sur le test : r(gnn) − r(tout G) = +0,0017 (erreur type 0,0007 sur 100 assemblages appariés), positif mais petit ; la GNN est meilleure que tout G sur 55 assemblages, moins bonne sur 10, égale sur 35.

La politique discrimine bien entre G et U : P(U) va de 0,001 à 0,88 selon la plaque, et l'argmax choisit U sur 30 % des plaques. En revanche, **P(F) ≤ 0,006 partout**. F est tombé à moins de 1 % des tirages en ~200 itérations, puis n'est jamais revenu. Or l'optimum met F sur au moins une plaque dans 16 des 100 assemblages de test, et ces 16 assemblages portent 70 % de l'écart de la GNN à l'optimum (§5).

Pas de relance : le plan les réserve à l'absence de signal, et le signal est présent au sens du plan. Le budget de relance (2 relances, 150 min) n'a donc pas servi : 29 min utilisées sur 150.

**A2. Loi produit (NV02).** Les consignes demandent de signaler si l'entraînement semble bloqué à cause de la loi produit. Rien ne le montre : l'optimum déterministe est toujours représentable par une loi produit (son argmax), et la GNN égale l'optimum sur 42 % des assemblages de test. Le blocage observé porte sur le niveau F, coûteux et utile seulement sur la plaque chaude des assemblages chauds. Cela ressemble plutôt à un problème d'exploration et d'attribution du mérite (une seule récompense pour toute l'action jointe) qu'à un défaut de la loi produit.

**A3. Fichier de référence modifié (ND02).** `tests/acceptance/_reference.py` a été modifié : `basis.probes` y est maintenant appelé par paquets de 256 points au lieu d'un seul bloc. Le calcul est identique ; l'appel en bloc demandait 0,78 Go et 0,53 Go pour deux actions mélangées, exactement les deux cas qui avaient échoué faute de mémoire (~2,4 Go engageables sur la machine). Après la modification, test_env donne 12 passed.

**A4. Écarts au plan qui touchent à l'entraînement.** Hyperparamètres modifiés avant le lancement, comme le permet le §4.4, car l'entropie s'effondrait (1,10 → 0,011 en 42 itérations) :
- le bonus d'entropie porte sur l'entropie de la loi jointe et non sur la moyenne par plaque (ND09) ;
- son coefficient passe de 0,01 à 0,1 (ND10) ;
- le nombre d'itérations passe de 3 000 à 5 000, le plafond de 150 min restant le même (ND11).

Le champ `quand` de ce changement, dans `config/nuit.json` et `results/train_summary.json`, indique « 01:40 ». C'est une erreur d'horaire : le test de fumée a eu lieu avant le lancement de 00:51.

**A5. Autres écarts.**
- torch et pytest n'étaient pas installés : ajoutés avec uv, ce qui modifie `pyproject.toml` et `uv.lock` (ND01).
- `pythonpath = ["src"]` est ajouté à la configuration de pytest (ND08).
- L'exposant de Tps mesuré vaut 1,21, contre 3/2 dans la récompense, gardé comme demandé (NV03).

**A6. Dégénérescence : aucune.** La calibration n'est pas dégénérée dès β = 0,1 (tout F optimal dans 0 % des assemblages, tout U dans 0 %), donc β = 0,1 est gardé. Un cas non visé par la règle du §3.3 : tout G est optimal dans 30 % des assemblages de calibration, et c'est une base très forte (§5).

**A7. Interruption sans conséquence.** La session Claude Code qui conduisait la nuit s'est fermée vers 00:57, cause inconnue, pendant l'entraînement. L'entraînement et le calcul des tables de test ont continué seuls jusqu'au bout. Une autre session a repris le suivi à 01:05, puis a fait T7 (clôture), T8 et T9. Aucune donnée n'a été perdue.

**A8. Bases du pilote hors périmètre (NV19).** Le raffinement par estimateur, l'heuristique de regroupement et le planificateur prévus par le pilote n'ont pas été implémentés cette nuit.

## 2. Plage de n retenue (à valider par Fares)

**n ∈ [3, 6]** pour l'entraînement et le test (suggestion des consignes) ; **n ∈ [3, 4]** pour la calibration (§3.3).

- Jeu d'entraînement : 2 000 assemblages fixes (graines [0, 2000)), avec 462, 501, 515 et 522 assemblages pour n = 3, 4, 5 et 6.
- Diamètres des 2 000 graphes : 1 → 14, 2 → 691, 3 → 794, 4 → 434, 5 → 67. Le diamètre maximal est 5, donc **K = 5** (F7).
- Pourquoi 6 au plus : la recherche exhaustive reste faisable (3^6 = 729 actions). Les tables exhaustives des 100 assemblages de test ont pris ~25 min avec 4 processus.
- Jeu de test : 100 assemblages (graines [600000, 600100)), tous exhaustifs.

Rien n'a été testé au-delà de n = 6 : la généralisation à de plus grands assemblages reste à mesurer (§6).

## 3. Points non validés appliqués ou choisis

### Points du document de consignes (NV01 à NV22)

- **NV01 (F2) : Err normalisé par n.** Appliqué : Err = (1/n) Σ E_i (`err_normalise_par_n: true`). Mesure : avec β = 0,1, tout G paie en moyenne β·Err = 0,022 sur le test.
- **NV02 (F4) : pas de loi autorégressive.** Appliqué. Rien n'indique que la loi produit soit la cause du faible apprentissage (alerte A2).
- **NV03 (§3.1) : exposant 3/2 gardé, mesuré sans modifier la récompense.** Appliqué. Exposant mesuré : 1,21 (R² = 0,999) pour le temps de résolution en fonction de N (même assemblage, N de 301 à 19 838 nœuds) ; 1,17 sur les mesures standard avec N ≥ 500 ; 0,95 pour le temps total (maillage + assemblage + résolution).
- **NV04 (§3.1) : un nœud d'interface compte dans chaque pièce qui le contient.** Appliqué dans `src/problem/env.py`, qui l'indique dans sa docstring.
- **NV05 (§3.1) : Seuil non normalisé par n.** Appliqué (`seuil_normalise_par_n: false`).
- **NV06 (§3.1) : δ = 5 K, τ = 2 K.** Appliqué.
- **NV07 (§3.2) : α = 1, γ = 2, β = 0,1 au départ.** Appliqué, et β est resté à 0,1 après la calibration.
- **NV08 (§3.3) : protocole de calibration de β.** Appliqué : 30 assemblages, graines [500000, 500030), n ∈ [3, 4], 48 s avec 5 processus. Non dégénéré au premier essai, donc aucun ajustement de β (alerte A6, valeurs au §4).
- **NV09 (§4.1) : contenu de x_i.** 19 grandeurs, celles du §4.1 sans ajout.
  - Propres à la plaque (14) : largeur, hauteur, aire, périmètre, bord libre, degré, longueur totale de contact, log k, e, log(k·e), indicateur de source, log(1 + q), puissance, log Bi.
  - Globales (5) : log h, ΔT_crit, puissance totale, n, log du rapport de danger.
  - Choix de forme : longueurs en cm, e en mm, q entré en log(1 + q) car q = 0 hors de la source, rapport de danger entré en log.
- **NV10 (§4.2) : PPO pour un bandit.** Appliqué : avantage r − b(s), sans actualisation ni GAE, et ratio d'importance sur l'action jointe (somme des log-probabilités des plaques), objectif écrêté standard (`src/learning/ppo.py`).
- **NV11 (§4.3) : ligne de base leave-one-out.** Appliquée avec G = 8, puis normalisation sur le lot (moyenne 0, écart-type 1, ε = 1e-8). La référence fine est calculée une fois par assemblage.
- **NV12 (§4.4) : hyperparamètres.**
  - Gardés : B = 16, G = 8, 4 passes, mini-lots de 32, écrêtage 0,2, Adam à 3·10⁻⁴, norme du gradient écrêtée à 0,5.
  - Modifiés, à cause de l'effondrement de l'entropie (ND09, ND10) : bonus d'entropie de la loi jointe, coefficient 0,01 → 0,1.
  - Réglages comparés sur 80 itérations : avec l'entropie moyenne par plaque, toutes les combinaisons de (lr, coefficient) parmi (3e-4, 0,01), (1e-4, 0,05), (1e-4, 0,1), (3e-4, 0,1) font tomber l'entropie sous 0,035 dès 40 itérations ; avec l'entropie jointe, on obtient 0,004 pour (3e-4, 0,01), 0,054 pour (1e-4, 0,1), et 0,41 à 0,58 pour (3e-4, 0,1).
- **NV13 (§5.2) : budget et données.**
  - Jeu fixe de 2 000 assemblages, avec un cache des récompenses par (graine, action) : 48 078 récompenses en fin d'entraînement.
  - Références fines sur disque, partagées entre processus ; 5 processus « spawn » avec un seul fil BLAS (ND05).
  - Budget : 5 000 itérations (ND11), 150 min au plus. Réalisé : 5 000 itérations en 29,2 min (1,1 s par itération au début, ~0,35 s à la fin grâce au cache).
- **NV14 (§5.3) : plage de n.** [3, 6] (section 2).
- **NV15 (§5.4) : architecture.**
  - K = 5, taille cachée 64 : 102 275 paramètres.
  - msg_k et ρ : MLP à une couche cachée ReLU ; upd_k : MLP suivi de tanh, qui borne Z (précaution, pas nécessaire aux tests).
  - Dernière couche de ρ multipliée par 0,01 à l'initialisation, pour partir d'une loi presque uniforme.
- **NV16 (§5.5) : implémentation.** PyTorch seul (2.15, CPU), A dense ; les lots de graphes de tailles différentes sont traités avec une matrice A diagonale par blocs.
- **NV17 (§5.6) : mise à l'échelle.** X est standardisé avec la moyenne et l'écart-type du jeu d'entraînement. A est multiplié par 1/(longueur de contact moyenne) = 0,0521 mm⁻¹, ce qui garde A_ij > 0 exactement quand il y a contact. Les deux sont stockés dans le modèle : la politique prend les (A, X) bruts.
- **NV18 (§6) : déroulé de la nuit.** Suivi dans l'ordre, T0 à T9, avec la chaîne complète sur n ≤ 6 d'abord. Je n'ai pas essayé de plus grands assemblages.
- **NV19 (§7) : protocole d'évaluation.** Appliqué sur 100 assemblages de test, tous exhaustifs. La politique aléatoire est évaluée par son espérance exacte (moyenne sur les 3^n actions). J'ai ajouté l'espérance exacte de la GNN stochastique (ND12). Les bases du pilote (estimateur, regroupement, planificateur) sont hors périmètre (alerte A8).
- **NV20 (§8) : livrables.**
  - Code et tests : `src/`, `tests/`, `scripts/`.
  - Configuration : `config/nuit.json`.
  - Modèle : `results/model.pt`.
  - Résultats : `results/train_log.csv`, `results/train_eval.csv`, `results/train_summary.json`, `results/eval.json`.
  - Figures : `figures/courbes_entrainement.png`, `figures/erreur_cout.png`, à la racine du dépôt et non dans `docs/figures/`.
  - Ce rapport.
- **NV21 (§0) : règles générales.** Appliquées. Exemples : le cache de T_f est indexé par l'assemblage entier, parce que le code du générateur donne des assemblages différents pour une même graine selon n_range (ND06) ; et pour les cas non couverts, l'option la plus simple a été choisie (ND07, ND08).
- **NV22 (PLAN.json) : plan vérifiable.** Appliqué, avec ses interfaces, ses tests d'acceptation, le budget de 7 h, le mode fin de nuit et le hook Stop. Deux remarques :
  - le critère de signal d'apprentissage est trop faible (alerte A1) ;
  - `tests/acceptance/_reference.py` a été modifié pour la mémoire (ND02) ; aucun autre test d'acceptation n'a été modifié.

### Décisions prises pendant la nuit (ND01 à ND13)

- **ND01 : installation de torch 2.15.0+cpu et pytest 9.2.0** avec uv. T0 les supposait installés, ce qui n'était pas le cas (`ModuleNotFoundError`). Machine : 12 cœurs logiques, ~5,8 Go de RAM, pas de GPU.
- **ND02 : `_reference.py` appelle `probes` par paquets de 256 points.** Mesure : 0,78 Go et 0,53 Go pour un appel en bloc ; plus aucun échec faute de mémoire, calcul identique (alerte A3).
- **ND03 : interpolation P1 maison dans `src/problem/env.py`** au lieu de `probes`, pour la même raison de mémoire : localisation pièce par pièce par arbre k-d, puis coordonnées barycentriques. Vérifiée contre la référence par test_env (écart relatif 1e-6) et contre `probes` à 1e-10 (`tests/test_env_unitaire.py`, voir ND13).
- **ND04 : champs ajoutés à `config/nuit.json`** : `n_range_calibration`, `n_max_exhaustif`, `politique`. Le format permettait des champs supplémentaires.
- **ND05 : un seul fil BLAS dans tous les scripts d'entrée.** Mesure : un processus qui importe gmsh et scikit-fem engage 1 030 Mo avec 12 fils, contre 53 Mo avec un seul (pic 143 Mo), à vitesse égale.
- **ND06 : cache de T_f indexé par l'assemblage entier** (graine, plaques, h, T_inf, T_crit) plutôt que par la graine seule, et borné à 32 assemblages par processus.
- **ND07 : action tout fin.** Tps = 1, Err = 0, Seuil = 0 sont renvoyés directement, sans remailler : c'est la référence par définition.
- **ND08 : `pythonpath = ["src"]` dans la configuration de pytest.** `tests/acceptance/test_ppo.py`, lancé seul, ne trouvait pas `policy`. Le test n'a pas été modifié.
- **ND09 : bonus d'entropie sur la loi jointe** (somme des entropies des plaques, moyenne sur les assemblages). C'est l'entropie de la loi dont PPO écrête le ratio. Moyennée par plaque, elle pesait environ 40 fois moins que le terme PPO.
- **ND10 : coefficient d'entropie 0,01 → 0,1** (maximum permis par test_garde), lr inchangé. Mesures : voir NV12. Pendant l'entraînement, l'entropie par plaque est passée de 0,50 (itérations 1 à 500) à 0,40 (4 501 à 5 000), sans s'effondrer.
- **ND11 : 5 000 itérations au lieu de 3 000**, car une itération prenait ~1 à 1,7 s au lieu des ~3 s estimées. Le plafond de 150 min est resté.
- **ND12 : ajouts à l'évaluation.** Une méthode `gnn_stochastique` (espérance exacte de la politique stochastique sous la loi produit, lue dans les tables exhaustives) et des champs supplémentaires dans `eval.json` : `r_par_n`, `repartition_niveaux`, `gnn_egal_optimum`, `gnn_egal_tout_G`, `front_pareto`, `actions_gnn`. Test propre : `tests/test_evaluate.py::test_politique_stochastique`. Le script `scripts/diagnostic_suivi.py` (alerte A1) ne lit que des assemblages d'entraînement.
- **ND13 : `tests/test_env.py` renommé `tests/test_env_unitaire.py`.** Il portait le même nom que `tests/acceptance/test_env.py`, ce qui faisait échouer la collecte de `uv run pytest -q` (commande verif de T9 : « import file mismatch »). Les tests d'acceptation ne sont pas touchés. Après le renommage : 47 passed.

## 4. Valeurs mesurées

**Temps de résolution** (`results/bench.json`, n ∈ {3, 4, 5, 6, 8}, médiane de 3 appels)

| niveau | maillage | assemblage | résolution | N |
|---|---|---|---|---|
| tout F | 0,12–0,25 s | 0,03–0,05 s | 0,009–0,019 s | N_f = 3 200 à 6 400 |
| tout G | ~0,02 s au total | | | N ≈ N_f / 18 |
| tout U | ~0,01 s au total | | | 13 à 37 nœuds |

- L'évaluation de T_g aux nœuds fins prend 3 à 19 ms.
- Le bilan d'énergie a un écart relatif maximal de 5,5·10⁻¹² sur 50 résolutions.

**Exposant de Tps** : 1,21 (R² = 0,999) pour la résolution seule ; 0,95 pour le temps total. La récompense garde 3/2.

**Échelle de Err** (30 assemblages de calibration)

| action | min | médiane | max |
|---|---|---|---|
| tout U | 0,033 K | 1,41 K | 49,7 K |
| tout G | 0,004 K | 0,16 K | 12,9 K |
| échauffement ΔT_f (pour situer) | 1,6 K | 26 K | 679 K |

Effet de la limite connue (Err est en kelvins) : la corrélation entre log Err(tout U) et log ΔT_f vaut 0,91, donc β pèse bien plus sur les assemblages chauds. Ce n'est pas corrigé, comme demandé. Sur le test, les 39 assemblages « chauds » (max T_f > T_crit − δ) portent 81 % de l'écart de la GNN à l'optimum.

**Calibration** : non dégénérée à β = 0,1, β_final = 0,1.
- Répartition des niveaux dans les actions optimales : F 5,7 %, G 64,2 %, U 30,2 %.
- Écart moyen à l'optimum : tout G 0,044, tout U 0,543, tout F 0,938.
- r optimal : médiane −0,027, de −0,375 à −0,005.

**K** = 5 (diamètre maximal des graphes d'entraînement).

**Entraînement** (`figures/courbes_entrainement.png`)
- Durée : 5 000 itérations en 29,2 min.
- r moyen des tirages : −0,090 (itérations 1 à 500) → −0,074 (4 501 à 5 000).
- r de la politique déterministe sur les 50 assemblages de suivi : −0,0874 (itérations 1 à 450) → −0,0840 à la fin.
- Fractions F/G/U dans les tirages, en fin d'entraînement : 0,002 / 0,69 / 0,31.
- r aléatoire sur les assemblages de suivi : −0,4314.

## 5. Évaluation

100 assemblages de test (graines [600000, 600100), n ∈ [3, 6], tous exhaustifs). Moyennes sur les assemblages. Les taux de dépassements manqués et de fausses alertes sont comptés par plaque.

| méthode | r | Tps | Err [K] | Seuil | dépassements manqués | fausses alertes | verdict juste | écart à l'optimum |
|---|---|---|---|---|---|---|---|---|
| gnn (argmax) | −0,0547 | 0,0088 | 0,234 | 0,0113 | 0 | 0 | 1,000 | 0,0097 |
| gnn stochastique (espérance) | −0,0592 | 0,0106 | 0,252 | 0,0117 | 0,0001 | 0,00006 | 1,000 | 0,0142 |
| tout F | −1,0000 | 1 | 0 | 0 | 0 | 0 | 1 | 0,9550 |
| tout G | −0,0564 | 0,0125 | 0,218 | 0,0110 | 0 | 0 | 1,000 | 0,0114 |
| tout U | −0,3954 | 0,0003 | 2,298 | 0,0827 | 0,075 | 0,0055 | 0,980 | 0,3504 |
| aléatoire (espérance exacte) | −0,4064 | 0,2613 | 0,763 | 0,0344 | 0,025 | 0,0036 | 0,993 | 0,3614 |
| optimum exhaustif | −0,0450 | 0,0138 | 0,181 | 0,0066 | 0 | 0 | 1 | 0 |

r moyen selon n :

| n | gnn | tout G | optimum | gnn − tout G |
|---|---|---|---|---|
| 3 | −0,0426 | −0,0453 | −0,0374 | +0,0027 |
| 4 | −0,0435 | −0,0461 | −0,0393 | +0,0026 |
| 5 | −0,0712 | −0,0724 | −0,0556 | +0,0013 |
| 6 | −0,0678 | −0,0675 | −0,0509 | −0,0003 |

**Interprétation**

- **Tout G est une base très forte.** Avec ces poids, il est à 0,011 de l'optimum en moyenne et ne manque aucun dépassement sur le test. La GNN fait mieux, mais de peu : +0,0017 ± 0,0007 (erreur type). Elle comble ~15 % de l'écart et égale l'optimum sur 42 % des assemblages. Son avantage diminue avec n et disparaît à n = 6.
- **Ce qu'elle a appris** : mettre U sur environ 28 % des plaques (l'optimum : 31 %). Cela réduit Tps de 30 % par rapport à tout G (0,0088 contre 0,0125), contre une hausse modérée de Err (0,234 contre 0,218 K). Sur la courbe erreur–coût (`figures/erreur_cout.png`), la GNN est à gauche de tout G, près du front de Pareto exhaustif.
- **Ce qui lui manque : le niveau F.** L'optimum met F sur 3,6 % des plaques ; la GNN, jamais. Les 16 assemblages où l'optimum utilise F portent 70 % de l'écart de la GNN à l'optimum : écart moyen 0,043 sur ces 16 assemblages, contre 0,0035 sur les 84 autres, où tout G est à 0,0052. L'écart est très concentré : sa médiane n'est que de 0,0005.
- **Sécurité.** Le verdict par assemblage est juste à 100 % pour la GNN, sans dépassement manqué ni fausse alerte. C'est aussi le cas de tout G sur ce jeu de test, donc ce critère ne les départage pas ici. Tout U manque 7,5 % des dépassements.
- **Loi stochastique** : son espérance est moins bonne que l'argmax (−0,0592) et un peu moins bonne que tout G. L'argmax au déploiement (F3) est donc le bon choix.
- **Limites.** Un seul entraînement (une graine), 100 assemblages de test, n ≤ 6. Les écarts entre GNN et tout G sont de l'ordre de 2 à 3 erreurs types.

## 6. Ce qui reste à faire

1. **Valider** la plage n ∈ [3, 6] (section 2) et les points NV01 à NV22 et ND01 à ND13 (section 3), en particulier ND09 et ND10 (forme et poids du bonus d'entropie).
2. **Faire choisir F à la politique sur les plaques chaudes.** Pistes, à décider avec Fares, car certaines touchent aux points validés :
   - ajouter à x_i une estimation bon marché de la température de chaque plaque, par exemple le résultat d'une résolution tout U (~0,01 s) ;
   - plus de tirages par assemblage (G) sur les assemblages chauds, ou un curriculum ;
   - la loi autorégressive prévue en repli (F4) ;
   - un coefficient d'entropie plus faible avec un lr différent : les deux relances permises n'ont pas été utilisées (29 min sur 150).
3. **Remplacer le critère de signal d'apprentissage** du plan par une comparaison à la meilleure action uniforme (tout G ici) plutôt qu'à l'aléatoire.
4. **Mesurer la variance entre entraînements** (plusieurs graines) et la généralisation à n > 6 (sans optimum exhaustif, en comparant à tout G et tout F).
5. **Trancher l'exposant de Tps** : 1,21 mesuré pour la résolution seule, 0,95 pour le temps total, contre 3/2 dans la récompense.
6. **Limite connue de Err** (en kelvins, dépend de la puissance de la source) : 81 % de l'écart de la GNN à l'optimum vient des assemblages chauds. Une normalisation par ΔT_f est à discuter.
7. **Bases du pilote** non implémentées : raffinement par estimateur, heuristique de regroupement, planificateur.
8. **Corriger** l'horaire « 01:40 » du changement d'hyperparamètres dans `config/nuit.json` (alerte A4).
