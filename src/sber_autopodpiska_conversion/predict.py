from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from . import config
from .evaluate import predict_proba_positive
from .logging_setup import get_logger

log = get_logger(__name__)


@dataclass
class Prediction:
    converted: int
    probability: float
    threshold: float


class ConversionModel:
    def __init__(self, pipeline: Any, artifact: dict[str, Any]) -> None:
        self._pipeline = pipeline
        self._artifact = artifact
        self.threshold: float = float(artifact.get("threshold", config.DEFAULT_THRESHOLD))
        self.model_kind: str = str(artifact.get("model_kind", "unknown"))

    @classmethod
    def load(cls, path: Path | str | None = None) -> ConversionModel:
        p = Path(path) if path is not None else config.MODEL_PATH
        if not p.exists():
            raise FileNotFoundError(f"Модель не найдена: {p}. Сначала обучите её (sber-train).")
        bundle = joblib.load(p)
        log.info("Модель загружена: %s (kind=%s)", p, bundle["artifact"].get("model_kind"))
        return cls(bundle["pipeline"], bundle["artifact"])

    @property
    def roc_auc(self) -> float | None:
        metrics = self._artifact.get("metrics_test") or {}
        return metrics.get("roc_auc")

    def predict_frame(self, X: pd.DataFrame, threshold: float | None = None) -> list[Prediction]:
        thr = self.threshold if threshold is None else float(threshold)
        proba = predict_proba_positive(self._pipeline, X)
        labels = (proba >= thr).astype(int)
        return [
            Prediction(converted=int(lbl), probability=float(p), threshold=thr)
            for lbl, p in zip(labels, np.asarray(proba), strict=True)
        ]
