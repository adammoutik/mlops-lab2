from __future__ import annotations

"""
API FastAPI de prédiction de churn pour le lab MLOps.

Ce service :
- charge dynamiquement le modèle courant indiqué dans `registry/current_model.txt` ;
- expose un endpoint `/health` pour vérifier l'état de l'API et du modèle ;
- expose un endpoint `/predict` pour faire une prédiction de churn à partir
  de features simples (tenure, plaintes, durée de session, type d’abonnement,
  région) ;
- assure une traçabilité complète via `request_id` (body, header `X-Request-ID`
  ou UUID4 auto-généré) ;
- journalise chaque requête de prédiction dans `logs/predictions.log` au
  format JSON (une ligne par prédiction).
"""

import json
import time
import uuid
from pathlib import Path
from typing import Any, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, Header, HTTPException, Response
from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Constantes de chemin
# ---------------------------------------------------------------------------

ROOT: Path = Path(__file__).resolve().parents[1]
MODELS_DIR: Path = ROOT / "models"
REGISTRY_DIR: Path = ROOT / "registry"
CURRENT_MODEL_PATH: Path = REGISTRY_DIR / "current_model.txt"
LOG_PATH: Path = ROOT / "logs" / "predictions.log"


# ---------------------------------------------------------------------------
# Application FastAPI
# ---------------------------------------------------------------------------

app = FastAPI(title="MLOps Lab 01 - Churn API")


# ---------------------------------------------------------------------------
# Schéma d'entrée (Pydantic)
# ---------------------------------------------------------------------------
class PredictRequest(BaseModel):
    """
    Modèle de requête pour l'endpoint /predict.

    Champs
    ------
    tenure_months : int
        Ancienneté du client en mois (>= 0).
    num_complaints : int
        Nombre de plaintes enregistrées (>= 0).
    avg_session_minutes : float
        Durée moyenne de session en minutes (>= 0).
    plan_type : str
        Type d’abonnement ("basic", "premium", etc.). Normalisé en minuscules.
    region : str
        Région ("NA", "EU", "AF", "AS", ...). Normalisée en majuscules.
    request_id : Optional[str]
        Identifiant de corrélation optionnel fourni par le client.
    """

    tenure_months: int = Field(..., ge=0, le=200)
    num_complaints: int = Field(..., ge=0, le=50)
    avg_session_minutes: float = Field(..., ge=0.0, le=500.0)
    plan_type: str
    region: str
    request_id: Optional[str] = Field(default=None, max_length=128)

    @field_validator("plan_type", "region")
    @classmethod
    def reject_blank_categories(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be empty or whitespace")
        return value


# ---------------------------------------------------------------------------
# Cache de modèle en mémoire
# ---------------------------------------------------------------------------

_model_cache: dict[str, Any] = {"name": None, "model": None}


# ---------------------------------------------------------------------------
# Fonctions utilitaires (request_id, chargement modèle, logging)
# ---------------------------------------------------------------------------


def resolve_request_id(
    body_request_id: Optional[str],
    header_request_id: Optional[str],
) -> tuple[str, str]:
    """
    Résout l'identifiant de requête selon l'ordre de priorité :
    1. `request_id` dans le body JSON (si non vide après trim)
    2. header HTTP `X-Request-ID` (si non vide après trim)
    3. UUID4 généré automatiquement

    Retour
    ------
    (str, str)
        Tuple (request_id, source) où source vaut "body", "header" ou "generated".
    """
    if body_request_id and body_request_id.strip():
        return body_request_id.strip(), "body"
    if header_request_id and header_request_id.strip():
        return header_request_id.strip(), "header"
    return str(uuid.uuid4()), "generated"


def get_current_model_name() -> str:
    """Lit le nom du modèle courant dans le fichier de registry."""
    if not CURRENT_MODEL_PATH.exists():
        raise FileNotFoundError(
            "Aucun modèle courant. Lancer train.py (avec gate) d'abord."
        )

    name = CURRENT_MODEL_PATH.read_text(encoding="utf-8").strip()
    if not name:
        raise FileNotFoundError(
            "Fichier current_model.txt vide. Aucun modèle activé."
        )

    return name


def load_model_if_needed() -> tuple[str, Any]:
    """Charge le modèle courant en mémoire si nécessaire."""
    name = get_current_model_name()

    if _model_cache["name"] == name and _model_cache["model"] is not None:
        return name, _model_cache["model"]

    path = MODELS_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Modèle introuvable sur disque : {path}")

    model = joblib.load(path)
    _model_cache["name"] = name
    _model_cache["model"] = model

    return name, model


def log_prediction(payload: dict[str, Any]) -> None:
    """Ajoute une ligne de log JSON dans le fichier de prédictions."""
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    with LOG_PATH.open("a", encoding="utf-8") as log_file:
        log_file.write(json.dumps(payload, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Endpoints FastAPI
# ---------------------------------------------------------------------------


@app.get("/health")
def health() -> dict[str, Any]:
    """Endpoint de santé de l'API."""
    try:
        model_name = get_current_model_name()
        return {"status": "ok", "current_model": model_name}
    except Exception as exc:  # pragma: no cover - simple endpoint de debug
        return {"status": "error", "detail": str(exc)}


@app.post("/predict")
def predict(
    req: PredictRequest,
    response: Response,
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-ID"),
) -> dict[str, Any]:
    """
    Endpoint de prédiction de churn.

    Résout ou génère un `request_id` unique, le renvoie dans le header
    `X-Request-ID` et le journalise avec la prédiction.
    """
    request_id, request_id_source = resolve_request_id(
        req.request_id, x_request_id
    )
    response.headers["X-Request-ID"] = request_id

    try:
        model_name, model = load_model_if_needed()
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"[{request_id}] {exc}",
        ) from exc

    # Normalisation minimale côté API (cohérente avec le prétraitement)
    features = {
        "tenure_months": req.tenure_months,
        "num_complaints": req.num_complaints,
        "avg_session_minutes": req.avg_session_minutes,
        "plan_type": req.plan_type.strip().lower(),
        "region": req.region.strip().upper(),
    }

    X_df = pd.DataFrame([features])

    start = time.perf_counter()
    try:
        proba = float(model.predict_proba(X_df)[0][1])
        pred = int(proba >= 0.5)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"[{request_id}] Erreur de prédiction : {exc}",
        ) from exc
    latency_ms = (time.perf_counter() - start) * 1000.0

    out: dict[str, Any] = {
        "request_id": request_id,
        "request_id_source": request_id_source,
        "model_version": model_name,
        "prediction": pred,
        "probability": round(proba, 6),
        "latency_ms": round(latency_ms, 3),
        "features": features,
        "ts": int(time.time()),
    }

    log_prediction(out)
    return out
