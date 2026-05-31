from __future__ import annotations

import pandas as pd
from pydantic import BaseModel, Field

"""
Схемы API. Поля как в ga_sessions, почти все опциональны - utm/geo часто пустые.
"""


class VisitFeatures(BaseModel):
    visit_date: str | None = Field(default=None, examples=["2021-12-23"])
    visit_time: str | None = Field(default=None, examples=["14:36:32"])
    visit_number: int | None = Field(default=1, ge=1, examples=[1])

    utm_source: str | None = None
    utm_medium: str | None = None
    utm_campaign: str | None = None
    utm_adcontent: str | None = None
    utm_keyword: str | None = None

    device_category: str | None = Field(default=None, examples=["mobile"])
    device_os: str | None = Field(default=None, examples=["Android"])
    device_brand: str | None = Field(default=None, examples=["Huawei"])
    device_model: str | None = None
    device_screen_resolution: str | None = Field(default=None, examples=["360x720"])
    device_browser: str | None = Field(default=None, examples=["Chrome"])

    geo_country: str | None = Field(default=None, examples=["Russia"])
    geo_city: str | None = Field(default=None, examples=["Moscow"])

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([self.model_dump()])


class PredictionResponse(BaseModel):
    converted: int = Field(description="1 - целевое действие ожидается, иначе 0")
    probability: float = Field(description="Вероятность целевого действия")
    threshold: float


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_kind: str | None = None
    roc_auc: float | None = None
