# Consignes : imitation de l'oracle sur une autre machine (T9 complète)

Rédigé le 2 décembre 2026 pour l'agent qui lance ce calcul sur une autre machine que celle de
Fares. Dépôt `hadFares/RL-FEM`, branche `complexification-modele`.

> Fares a demandé de lancer l'imitation de l'oracle sur une autre machine **[✔ VALIDÉ PAR FARES]**.
> Le protocole (pertes, rôle des graines, départ unique, tailles de la courbe ; voir
> `docs/journal_v3.md`, ND12 et section « T9 complète ») a été proposé par Claude
> **[⚠ NON VALIDÉ PAR FARES — choix de Claude]** : l'appliquer tel quel, sans le modifier.

## Ce que fait le calcul

`src/imitation_complete.py` entraîne une GNN à imiter un oracle qui choisit le niveau de maillage
de chaque plaque d'un assemblage. Étape 1 (`cibles`) : l'oracle sur 500 assemblages
d'entraînement, environ 430 résolutions par éléments finis chacun ; c'est la partie longue.
Étape 2 (`apprentissage`) : entraînement de la GNN avec quatre pertes, courbe d'apprentissage et
variante sans graphe. Détails dans la docstring du script.

## À faire, dans l'ordre

1. Récupérer la branche (`uv` doit être installé) :
   ```
   git fetch origin
   git checkout complexification-modele
   git pull
   ```
2. Installer l'environnement et vérifier : `uv sync`, puis
   `uv run pytest -q tests/test_imitation.py` (3 tests réussis attendus).
3. Choisir N, le nombre de processus de calcul : le nombre de fils logiques de la machine moins 2.
   Sur la machine de Fares (6 cœurs, 12 fils, 6 Go de mémoire), 10 processus était le meilleur
   réglage.
4. Étape 1 : `uv run python src/imitation_complete.py cibles --n 500 --processus N`
   - ~1 h 30 sur la machine de Fares avec 10 processus (~11 s par assemblage). Le journal
     `results/v3/imitation_complete/cibles.log` donne l'avancement et le temps restant tous les
     100 assemblages.
   - Si le calcul s'interrompt, relancer la même commande : les paquets terminés sont gardés.
   - Empêcher la mise en veille de la machine pendant le calcul.
5. Étape 2 : `uv run python src/imitation_complete.py apprentissage --processus N` (~20 à 30 min).
6. Rendre les résultats (section suivante).

Garder `--n 500`, sauf si Fares a donné une autre valeur. L'étape 1 dure en proportion de n
(2 000 assemblages : ~6 h sur la machine de Fares).

## À rendre

- Le dossier `results/v3/imitation_complete/` : `cibles.json`, `cibles.log`, `imitation.json`,
  `apprentissage.log`, `model.pt`, `model_sans_graphe.pt` (quelques Mo en tout).
- Le pousser sur la branche `complexification-modele`, en un seul commit qui ne contient que ce
  dossier (par exemple « results: imitation complète, 500 assemblages »). Sans droit d'écriture
  sur le dépôt, envoyer le dossier à Fares.
- Un compte rendu court : processeur, nombre de fils, N, durée de chaque étape, les dernières
  lignes de `apprentissage.log` (perte retenue, courbe, écarts appariés) et tout incident.

## À ne pas faire

- Ne pas modifier le code, `config/v3.json`, ni d'autres options que `--n` et `--processus`.
- Ne pas lancer `src/evaluate.py` : l'évaluation sur le jeu de test se fait sur la machine de
  Fares, qui a le cache des résolutions (ailleurs, elle referait ~105 000 résolutions).
- Ne lancer aucun autre script du dépôt (PPO, calibration, oracle du test).
- Ne committer ni `results/cache/` (déjà ignoré par git) ni aucun autre fichier.
- Si une commande échoue (exception, test en échec, résultat incohérent) : s'arrêter et rapporter
  le message d'erreur complet, sans corriger le code. Seule exception : installer une
  bibliothèque système manquante (section suivante).

## Problèmes connus

- Linux sans écran : si `import gmsh` échoue (`libGLU.so.1` introuvable, ou une autre bibliothèque
  X11), installer les paquets système `libglu1-mesa libxrender1 libxcursor1 libxft2 libxinerama1`
  (Debian, Ubuntu), puis relancer.
- Les caches (`results/cache/`) se créent tout seuls et occupent quelques centaines de Mo au plus.
