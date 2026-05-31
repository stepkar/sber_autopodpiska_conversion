from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score

from . import config
from .logging_setup import get_logger
from .pipeline import EncoderKind, ModelKind, build_pipeline

log = get_logger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)


@dataclass
class TuningResult:
    kind: str
    encoder: str
    best_params: dict[str, Any]
    best_roc_auc: float
    n_trials: int


def _suggest_hgb(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "max_iter": trial.suggest_int("max_iter", 200, 800, step=100),
        "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 15, 255, log=True),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 20, 400, log=True),
        "l2_regularization": trial.suggest_float("l2_regularization", 1e-3, 10.0, log=True),
        "max_features": trial.suggest_float("max_features", 0.5, 1.0),
    }


def _suggest_lgbm(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 300, 1200, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 400, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
    }


_SUGGEST = {"hgb": _suggest_hgb, "lgbm": _suggest_lgbm}


def tune(
    X: pd.DataFrame,
    y: pd.Series,
    kind: ModelKind,
    *,
    encoder: EncoderKind | None = None,
    n_trials: int | None = None,
    cfg: config.TrainConfig | None = None,
    sample_size: int | None = None,
) -> TuningResult:
    cfg = cfg or config.TrainConfig()
    n_trials = n_trials or cfg.n_optuna_trials
    if kind not in _SUGGEST:
        raise ValueError(f"тюнинг не поддержан для kind={kind!r}")

    if sample_size is not None and sample_size < len(X):
        Xs = X.sample(sample_size, random_state=cfg.random_state)
        ys = y.loc[Xs.index]
    else:
        Xs, ys = X, y

    cv = StratifiedKFold(n_splits=cfg.optuna_cv_splits, shuffle=True, random_state=cfg.random_state)
    suggest = _SUGGEST[kind]

    def objective(trial: optuna.Trial) -> float:
        params = suggest(trial)
        pipe = build_pipeline(kind, encoder=encoder, cfg=cfg, model_params=params)
        scores = cross_val_score(pipe, Xs, ys, scoring="roc_auc", cv=cv, n_jobs=1)
        return float(np.mean(scores))

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=cfg.random_state),
    )
    log.info("Optuna: kind=%s, trials=%d, выборка=%d", kind, n_trials, len(Xs))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    used_encoder = encoder or ("native" if kind == "lgbm" else "ordinal")
    log.info("Лучший ROC-AUC=%.4f, params=%s", study.best_value, study.best_params)
    return TuningResult(
        kind=kind,
        encoder=used_encoder,
        best_params=study.best_params,
        best_roc_auc=float(study.best_value),
        n_trials=n_trials,
    )
