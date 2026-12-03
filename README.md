# Site du projet

Page unique publiée sur GitHub Pages par `.github/workflows/pages.yml`.

- `index.html` : la page (HTML, CSS et JS dans un seul fichier, sans dépendance).
- `img/` : figures de la v3 (problème, choix de chaque méthode sur l'assemblage de test 600064,
  entraînement du MLP, comparaison MLP / heuristique), produites à partir des résultats des
  branches `complexification-modele`, `mlp-v3-calibre` et `planificateur` de
  [hadFares/RL-FEM](https://github.com/hadFares/RL-FEM).
- `data/` : données des figures interactives de l'annexe (version v2), produites par
  `scripts/export_site_data.py` (~30 s).

## Résultats affichés

Les chiffres de la section « Résultats » (tableau `RES` dans le script de `index.html`) sont les
moyennes sur les 100 assemblages de test (graines 600000 à 600099), avec la configuration v3
gelée après calibration (β = 10, γ = 30). Le planificateur de Sofiane y est évalué sans
modification de son code, avec cette même configuration.

## Mettre à jour les données de l'annexe v2

    uv run python scripts/export_site_data.py

## Voir le site en local

    python -m http.server

depuis ce dossier, puis ouvrir http://localhost:8000 (ouvrir `index.html` directement ne marche
pas : le navigateur bloque le chargement des fichiers JSON).
