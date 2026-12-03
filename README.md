# Site du projet

Page unique publiée sur GitHub Pages par `.github/workflows/pages.yml`.

- `index.html` : la page (HTML, CSS et JS dans un seul fichier, sans dépendance).
- `img/` : figures de la v3 (problème, choix de chaque méthode sur l'assemblage de test 600064,
  entraînement du MLP et de la GNN), produites à partir des résultats des branches
  `complexification-modele`, `reparation-gnn`, `mlp-v3-calibre` et `planificateur` de
  [hadFares/RL-FEM](https://github.com/hadFares/RL-FEM).
- `data/v3_exemple.json` : données de la figure interactive d'ouverture (géométrie de l'assemblage
  600064, choix de chaque méthode et champ de température calculé avec chaque maillage).

## Résultats affichés

Les chiffres de la section « Résultats » (tableau `RES` dans le script de `index.html`) sont les
moyennes sur les 100 assemblages de test (graines 600000 à 600099), avec la configuration v3
gelée après calibration (β = 10, γ = 30). La GNN est le modèle « professeur + PPO » de la branche
`reparation-gnn` (`results/v3/ppo_ft/model_meilleur.pt`), l'oracle celui de la même évaluation
(`results/v3/eval_reparation.json`). Le planificateur y est évalué sans modification de son code,
avec cette même configuration.

## Voir le site en local

    python -m http.server

depuis ce dossier, puis ouvrir http://localhost:8000 (ouvrir `index.html` directement ne marche
pas : le navigateur bloque le chargement des fichiers JSON).
