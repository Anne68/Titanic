# Titanic MLOps Project (C20/C21 Ready)

Un projet **complet** (FastAPI + entraînement + monitoring + logs + tests) sur les données *Titanic* (dataset synthétique compatible).  
Pensé pour **C20** (surveiller/journaliser, feedback loop, détection automatique d'incidents) et **C21** (résoudre incidents, correction + documentation).

## Démarrage rapide

```bash
# 1) Créer un venv et installer
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2) Entraîner le modèle
python src/train.py

# 3) Lancer l'API
uvicorn api.main:app --reload

# 4) Ouvrir la doc
# http://127.0.0.1:8000/docs
```

## Endpoints principaux

- `GET /health` : statut de l'API
- `POST /predict` : prédiction sur un passager
- `POST /batch_predict` : prédiction sur un fichier CSV
- `GET /metrics` : métriques Prometheus (pour C20)
- `GET /version` : version modèle/API
- **Simulation d'incident (C20/C21)** : `POST /predict?simulate_error=true` provoque une erreur volontaire (NameError) et la **journalise**.

## Structure

```
titanic_mlops_project/
├─ api/
│  ├─ main.py
├─ src/
│  ├─ logger.py
│  ├─ preprocessing.py
│  ├─ train.py
│  ├─ schemas.py
│  ├─ monitoring.py
├─ tests/
│  ├─ test_api.py
│  ├─ test_preprocessing.py
├─ models/ (créé après l'entraînement)
├─ logs/ (généré au runtime)
├─ data/
│  ├─ titanic_train.csv
├─ requirements.txt
├─ README.md
├─ Makefile
├─ docker-compose.yml
├─ Dockerfile
```

## Scénario C20/C21

1. **C20 – Monitoring/Logging & Détection d’incident**
   - Appel `POST /predict?simulate_error=true` → renvoie 500 volontairement et **log** l’exception.
   - `GET /metrics` expose `http_requests_total` et `http_request_duration_seconds`.
   - Les logs (fichier `logs/app.log`) permettent l'analyse post-incident.

2. **C21 – Résolution et Documentation**
   - Retirer `simulate_error=true` → retour au fonctionnement normal.
   - Les tests `pytest` passent de rouge à vert après correction.
   - Documenter la RCA (root cause analysis) dans le README ou un ticket.

## Exemples d'entrées /predict

```json
{
  "Pclass": 3,
  "Sex": "male",
  "Age": 22.0,
  "SibSp": 1,
  "Parch": 0,
  "Fare": 7.25,
  "Embarked": "S"
}
```

## Notes RGPD
- Aucune donnée personnelle réelle. Dataset synthétique local.
- Logs sans PII. Les corps de requêtes ne sont pas loggés en clair par défaut.

Bon courage ✨
