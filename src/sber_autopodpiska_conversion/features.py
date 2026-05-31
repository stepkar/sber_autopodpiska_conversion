from __future__ import annotations

import pandas as pd
from sklearn.preprocessing import FunctionTransformer

from . import config

"""
FE из ga_sessions. Живёт внутри sklearn-pipeline - один код в train и в API.
"""

RAW_FEATURE_COLS: list[str] = [
    "visit_date",
    "visit_time",
    "visit_number",
    *config.FEATURES.utm_cols,
    *config.FEATURES.device_cols,
    *config.FEATURES.geo_cols,
]

CATEGORICAL_FEATURES: list[str] = [
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_adcontent",
    "utm_keyword",
    "device_category",
    "device_os",
    "device_brand",
    "device_browser",
    "geo_country",
    "geo_city",
    "traffic_kind",
    "is_mobile",
    "is_russia",
]

NUMERIC_FEATURES: list[str] = [
    "visit_number",
    "visit_hour",
    "visit_dayofweek",
    "is_weekend",
    "visit_month",
    "screen_width",
    "screen_height",
    "screen_area",
]

MODEL_FEATURES: list[str] = CATEGORICAL_FEATURES + NUMERIC_FEATURES

_NA_TOKEN = "(unknown)"


def _parse_screen(resolution: pd.Series) -> pd.DataFrame:
    parts = resolution.astype(str).str.lower().str.split("x", n=1, expand=True)
    width = pd.to_numeric(parts[0], errors="coerce")
    height = pd.to_numeric(parts[1], errors="coerce") if parts.shape[1] > 1 else pd.Series(0.0)
    width = width.fillna(0.0)
    height = height.fillna(0.0)
    return pd.DataFrame(
        {
            "screen_width": width,
            "screen_height": height,
            "screen_area": width * height,
        },
        index=resolution.index,
    )


def add_engineered(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    # если колонки нет - не падаем (API может прислать неполный визит)
    for col in RAW_FEATURE_COLS:
        if col not in out.columns:
            out[col] = pd.NA

    dt = pd.to_datetime(out["visit_date"], errors="coerce")
    time = pd.to_datetime(out["visit_time"], format="%H:%M:%S", errors="coerce")
    out["visit_hour"] = time.dt.hour.fillna(-1).astype("int16")
    out["visit_dayofweek"] = dt.dt.dayofweek.fillna(-1).astype("int16")
    out["is_weekend"] = (dt.dt.dayofweek >= 5).fillna(False).astype("int8")
    out["visit_month"] = dt.dt.month.fillna(-1).astype("int16")

    out["visit_number"] = pd.to_numeric(out["visit_number"], errors="coerce").fillna(1)

    out[["screen_width", "screen_height", "screen_area"]] = _parse_screen(
        out["device_screen_resolution"]
    )

    medium = out["utm_medium"].astype(str)
    out["traffic_kind"] = medium.isin(config.ORGANIC_MEDIUMS).map({True: "organic", False: "paid"})

    out["is_mobile"] = (
        out["device_category"]
        .astype(str)
        .str.lower()
        .eq("mobile")
        .map({True: "mobile", False: "non_mobile"})
    )
    out["is_russia"] = (
        out["geo_country"].astype(str).eq("Russia").map({True: "ru", False: "non_ru"})
    )

    for col in CATEGORICAL_FEATURES:
        out[col] = out[col].astype("string").fillna(_NA_TOKEN).replace("", _NA_TOKEN)

    return out


def select_model_features(df: pd.DataFrame) -> pd.DataFrame:
    enriched = add_engineered(df)
    return enriched[MODEL_FEATURES].copy()


def make_feature_transformer() -> FunctionTransformer:
    return FunctionTransformer(select_model_features, validate=False, feature_names_out=None)
