# Sport : analyse de profil et agent coach

Ce dépôt contient l'historique d'activités (fichiers FIT/GPX exportés de Strava/Garmin), un calcul de profil sportif et un agent coach basé sur Claude.

## Organisation

```
activities/            fichiers bruts (.fit.gz, .gpx)
agent/
  fit_reader.py        lecteur FIT/GPX sans dépendance externe
  build_dataset.py     activities/ -> data/activites.csv et data/puissance.csv
  evaluate_profile.py  data/ -> profil/profil_sportif.json et .md
  coach.py             agent Claude + outils (get_profile, recent_activities, weekly_load)
  prompts/system.md    consignes et garde-fous du coach
data/                  tableaux générés (sans coordonnées GPS)
profil/                profil généré
tests/                 tests de bon fonctionnement
```

## Utilisation

```bash
pip install -r requirements.txt
python agent/build_dataset.py         # relire les fichiers bruts
python agent/evaluate_profile.py      # recalculer le profil
python agent/coach.py --test-tools    # vérifier les outils sans appeler l'API
export ANTHROPIC_API_KEY=...          # clé API Anthropic
python agent/coach.py                 # discuter avec le coach
python -m unittest discover -s tests -v
```

Pour mettre à jour l'historique : ajoute les nouveaux fichiers dans `activities/`, puis relance les deux premières commandes.

## Limites connues

- Aucune fréquence cardiaque dans les fichiers actuels : pas de zones ni de charge cardiaque.
- Poids inconnu : pas de W/kg. Le seuil de puissance est une estimation, pas un test.
- Certaines sorties de course sont probablement saisies à la main (pas de GPS, distance ronde) : elles sont exclues des calculs d'allure.
- `coach.py` n'a pas encore été testé avec un vrai appel à l'API (seuls les outils l'ont été).

## Confidentialité

Les fichiers de `activities/` contiennent des traces GPS qui révèlent les lieux de départ et d'arrivée, donc très probablement le domicile. Garde ce dépôt **privé**. Les fichiers de `data/` et `profil/` ne contiennent aucune coordonnée.
