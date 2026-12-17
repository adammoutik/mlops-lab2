# MLOps Lab — Churn Prediction Pipeline

Minimal MLOps pipeline for customer churn prediction with a local model registry, validation gate, FastAPI inference service, data drift monitoring, GitFlow workflow, and DVC pipeline tracking.

## Project Structure

```text
mlops-lab-01/
├── data/               # Raw, processed, and split datasets (DVC-tracked)
├── logs/               # Prediction request logs (predictions.log)
├── models/             # Versioned joblib models and active alias (DVC-tracked)
├── registry/           # Model metadata, active model pointer, and train stats
├── reports/            # Evaluation metrics (metrics.json)
├── src/                # Pipeline scripts and FastAPI app
│   ├── generate_data.py
│   ├── prepare_data.py
│   ├── pipeline_utils.py
│   ├── train.py
│   ├── evaluate.py
│   ├── register.py
│   ├── api.py
│   ├── monitor_drift.py
│   └── rollback.py
├── dvc.yaml            # Reproducible DVC pipeline definition
├── dvc.lock            # Locked MD5 hashes for pipeline stages
└── training_gate.txt   # F1 validation gate configuration
```

## Setup

Create and activate the Python virtual environment, then install dependencies (`pandas`, `scikit-learn`, `joblib`, `fastapi`, `uvicorn`, `pydantic`, `dvc`):

```powershell
.\venv_mlops\Scripts\Activate.ps1
```

## DVC Pipeline

Run the reproducible pipeline (`generate` -> `prepare` -> `train` -> `evaluate`):

```powershell
dvc dag
dvc repro
dvc status
```

## Manual Pipeline & Registry

```powershell
python src/generate_data.py
python src/prepare_data.py
python src/train.py
python src/evaluate.py
python src/register.py --gate-f1 0.70
```

## Serving, Monitoring, and Rollback

Start the FastAPI service:

```powershell
uvicorn src.api:app --reload
```

Endpoints:
- `GET /health` — returns service status and active model filename
- `POST /predict` — returns churn prediction, probability, and latency while logging requests to `logs/predictions.log`

Check for feature drift on recent prediction logs:

```powershell
python src/monitor_drift.py
```

Rollback to the previous accepted model version:

```powershell
python src/rollback.py
```
