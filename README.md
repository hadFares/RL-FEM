# Site du projet

Page unique publiée sur GitHub Pages par `.github/workflows/pages.yml`.

- `index.html` : la page (HTML, CSS et JS dans un seul fichier, sans dépendance).
- `data/` : résultats réels du solveur, produits par `scripts/export_site_data.py` (~30 s).

## Mettre à jour les données

    uv run python scripts/export_site_data.py

## Ajouter la politique apprise

Dans `scripts/export_site_data.py`, ajouter une entrée dans `POLICIES` dont le nom
commence par « RL » (ex. `"RL (PPO)": lambda a, rng: policy.act(a)`). Elle apparaît
en orange dans les deux figures. Remplacer ensuite le cadre en pointillés de la
section « La politique apprise » par la figure du résultat RL.

## Voir le site en local

    cd site && python -m http.server

puis ouvrir http://localhost:8000 (ouvrir `index.html` directement ne marche pas :
le navigateur bloque le chargement des fichiers JSON).
