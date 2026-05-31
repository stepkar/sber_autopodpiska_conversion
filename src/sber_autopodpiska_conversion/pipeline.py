from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
    TargetEncoder,
)

from . import config
from .features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, make_feature_transformer

"""
Сборка sklearn-pipeline: FE -> препроцесс -> модель.

encoder: ordinal (HGB), target, ohe (logreg), native (LightGBM).
kind: hgb, lgbm, logreg.
"""

ModelKind = Literal["hgb", "lgbm", "logreg"]
EncoderKind = Literal["ordinal", "target", "ohe", "native"]


def _ordinal_preprocessor(min_frequency: float | int, max_categories: int) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=np.nan,
                    encoded_missing_value=np.nan,
                    min_frequency=min_frequency,
                    max_categories=max_categories,
                ),
                CATEGORICAL_FEATURES,
            ),
            ("num", "passthrough", NUMERIC_FEATURES),
        ],
        remainder="drop",
    )


def _target_preprocessor(cv: int, random_state: int) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                TargetEncoder(
                    target_type="binary",
                    smooth="auto",
                    cv=cv,
                    random_state=random_state,
                ),
                CATEGORICAL_FEATURES,
            ),
            ("num", "passthrough", NUMERIC_FEATURES),
        ],
        remainder="drop",
    )


def _ohe_preprocessor(min_frequency: float | int, max_categories: int) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=min_frequency,
                    max_categories=max_categories,
                    sparse_output=True,
                ),
                CATEGORICAL_FEATURES,
            ),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ],
        remainder="drop",
    )


def _to_category(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in CATEGORICAL_FEATURES:
        out[col] = out[col].astype("category")
    return out[CATEGORICAL_FEATURES + NUMERIC_FEATURES]


def _native_feature_names(_transformer: object, _input_features: object) -> list[str]:
    return CATEGORICAL_FEATURES + NUMERIC_FEATURES


def _native_preprocessor() -> FunctionTransformer:
    # иначе LightGBM теряет имена колонок
    return FunctionTransformer(
        _to_category, validate=False, feature_names_out=_native_feature_names
    )


def _make_model(kind: ModelKind, cfg: config.TrainConfig, n_cat: int) -> object:
    if kind == "logreg":
        return LogisticRegression(
            solver="saga",
            C=1.0,
            max_iter=2000,
            class_weight="balanced",
            random_state=cfg.random_state,
        )
    if kind == "hgb":
        return HistGradientBoostingClassifier(
            learning_rate=0.1,
            max_iter=400,
            max_leaf_nodes=63,
            l2_regularization=1.0,
            categorical_features=list(range(n_cat)),
            max_bins=255,
            class_weight="balanced",
            early_stopping=True,
            validation_fraction=0.1,
            random_state=cfg.random_state,
        )
    if kind == "lgbm":
        return LGBMClassifier(
            n_estimators=600,
            learning_rate=0.05,
            num_leaves=63,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            class_weight="balanced",
            n_jobs=config.N_JOBS,
            random_state=cfg.random_state,
            verbose=-1,
        )
    raise ValueError(f"неизвестный kind: {kind!r}")  # pragma: no cover


_DEFAULT_ENCODER: dict[ModelKind, EncoderKind] = {
    "hgb": "ordinal",
    "lgbm": "native",
    "logreg": "ohe",
}


def build_pipeline(
    kind: ModelKind = "hgb",
    *,
    encoder: EncoderKind | None = None,
    cfg: config.TrainConfig | None = None,
    model_params: dict | None = None,
) -> Pipeline:
    cfg = cfg or config.TrainConfig()
    encoder = encoder or _DEFAULT_ENCODER[kind]
    fe = make_feature_transformer()
    n_cat = len(CATEGORICAL_FEATURES)

    if encoder == "ordinal":
        preprocessor: object = _ordinal_preprocessor(cfg.ohe_min_frequency, cfg.max_categories)
    elif encoder == "target":
        preprocessor = _target_preprocessor(cfg.cv_splits, cfg.random_state)
    elif encoder == "ohe":
        preprocessor = _ohe_preprocessor(cfg.ohe_min_frequency, cfg.max_categories)
    elif encoder == "native":
        preprocessor = _native_preprocessor().set_output(transform="pandas")
    else:  # pragma: no cover
        raise ValueError(f"неизвестный encoder: {encoder!r}")

    model = _make_model(kind, cfg, n_cat)
    if model_params:
        model.set_params(**model_params)  # type: ignore[attr-defined]

    # HGB с target/ohe не понимает categorical_features по позиции
    if kind == "hgb" and encoder != "ordinal":
        model.set_params(categorical_features=None)  # type: ignore[attr-defined]

    return Pipeline(
        steps=[
            ("features", fe),
            ("preprocess", preprocessor),
            ("model", model),
        ]
    )
