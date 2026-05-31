from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException

from ..logging_setup import get_logger
from ..predict import ConversionModel
from ..schema import (
    BatchPredictionResponse,
    HealthResponse,
    PredictionResponse,
    VisitFeatures,
)

log = get_logger(__name__)

_state: dict[str, Any] = {"model": None}


def _load_model() -> ConversionModel | None:
    try:
        return ConversionModel.load(os.environ.get("MODEL_PATH"))
    except FileNotFoundError as exc:
        log.warning("%s - API стартует без модели, /predict вернёт 503", exc)
        return None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    _state["model"] = _load_model()
    yield
    _state["model"] = None


app = FastAPI(
    title="СберАвтоподписка - предсказание конверсии",
    description="Принимает данные визита (utm/geo/device) и возвращает 0/1 - будет ли цель.",
    version="0.1.0",
    lifespan=lifespan,
)


def _get_model() -> ConversionModel:
    model = _state.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="Модель не загружена. Обучите её (sber-train).")
    return model


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    model = _state.get("model")
    if model is None:
        return HealthResponse(status="degraded", model_loaded=False)
    return HealthResponse(
        status="ok",
        model_loaded=True,
        model_kind=model.model_kind,
        roc_auc=model.roc_auc,
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(visit: VisitFeatures) -> PredictionResponse:
    model = _get_model()
    pred = model.predict_frame(visit.to_frame())[0]
    return PredictionResponse(
        converted=pred.converted,
        probability=pred.probability,
        threshold=pred.threshold,
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(visits: list[VisitFeatures]) -> BatchPredictionResponse:
    if not visits:
        raise HTTPException(status_code=400, detail="Пустой список визитов.")
    model = _get_model()
    import pandas as pd

    frame = pd.concat([v.to_frame() for v in visits], ignore_index=True)
    preds = model.predict_frame(frame)
    return BatchPredictionResponse(
        predictions=[
            PredictionResponse(
                converted=p.converted, probability=p.probability, threshold=p.threshold
            )
            for p in preds
        ]
    )


def main() -> None:
    import uvicorn

    uvicorn.run(
        "sber_autopodpiska_conversion.api.app:app",
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8000")),
        reload=bool(os.environ.get("RELOAD")),
    )


if __name__ == "__main__":
    main()
