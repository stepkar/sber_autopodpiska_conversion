from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config
from .data_io import load_dataset, load_sample
from .evaluate import best_threshold_youden, evaluate_classifier, predict_proba_positive
from .features import MODEL_FEATURES
from .logging_setup import get_logger
from .pipeline import EncoderKind, ModelKind, build_pipeline

log = get_logger(__name__)

TARGET_COL = "converted"


@dataclass
class TrainArtifact:
    model_kind: str
    encoder: str
    threshold: float
    features: list[str]
    metrics_test: dict[str, float]
    n_train: int
    n_test: int
    model_params: dict | None = None


def _split(
    df: pd.DataFrame, cfg: config.TrainConfig
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=cfg.test_size,
        random_state=cfg.random_state,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test


def train(
    df: pd.DataFrame,
    kind: ModelKind = "hgb",
    cfg: config.TrainConfig | None = None,
    *,
    encoder: EncoderKind | None = None,
    model_params: dict | None = None,
    do_tune: bool = False,
    tune_sample_size: int | None = None,
) -> tuple[object, TrainArtifact]:
    cfg = cfg or config.TrainConfig()
    X_train, X_test, y_train, y_test = _split(df, cfg)
    log.info("Train %d / Test %d, конверсия train=%.4f", len(X_train), len(X_test), y_train.mean())

    if do_tune and model_params is None:
        from .tuning import tune

        result = tune(
            X_train, y_train, kind, encoder=encoder, cfg=cfg, sample_size=tune_sample_size
        )
        model_params = result.best_params
        encoder = encoder or result.encoder  # type: ignore[assignment]

    pipeline = build_pipeline(kind, encoder=encoder, cfg=cfg, model_params=model_params)
    pipeline.fit(X_train, y_train)

    y_score = predict_proba_positive(pipeline, X_test)
    threshold = best_threshold_youden(y_test.to_numpy(), y_score)
    metrics = evaluate_classifier(pipeline, X_test, y_test, threshold=threshold)
    log.info(
        "ROC-AUC=%.4f (цель %.2f), F1=%.4f",
        metrics["roc_auc"],
        cfg.target_roc_auc,
        metrics["f1"],
    )
    if metrics["roc_auc"] < cfg.target_roc_auc:
        log.warning("ROC-AUC ниже целевого ориентира %.2f", cfg.target_roc_auc)

    used_encoder = pipeline.named_steps["preprocess"].__class__.__name__
    artifact = TrainArtifact(
        model_kind=kind,
        encoder=encoder or used_encoder,
        threshold=threshold,
        features=MODEL_FEATURES,
        metrics_test=metrics,
        n_train=len(X_train),
        n_test=len(X_test),
        model_params=model_params,
    )
    return pipeline, artifact


def save_model(pipeline: object, artifact: TrainArtifact, path: Path | str | None = None) -> Path:
    config.ensure_dirs()
    out = Path(path) if path is not None else config.MODEL_PATH
    joblib.dump({"pipeline": pipeline, "artifact": asdict(artifact)}, out)
    config.METRICS_PATH.write_text(
        json.dumps(asdict(artifact), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log.info("Модель сохранена: %s", out)
    log.info("Метрики сохранены: %s", config.METRICS_PATH)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучить модель конверсии")
    parser.add_argument("--kind", choices=["hgb", "lgbm", "logreg"], default="hgb")
    parser.add_argument(
        "--encoder", choices=["ordinal", "target", "ohe", "native"], default=None
    )
    parser.add_argument("--tune", action="store_true", help="подобрать гиперпараметры (Optuna)")
    parser.add_argument("--tune-sample", type=int, default=None, help="размер выборки для тюнинга")
    parser.add_argument("--dataset", default=None, help="путь к датасету (parquet/pkl)")
    parser.add_argument("--sample", action="store_true", help="учиться на small_piece_*")
    parser.add_argument("--out", default=None, help="куда сохранить модель")
    args = parser.parse_args()

    df = load_sample() if args.sample else load_dataset(args.dataset)
    pipeline, artifact = train(
        df,
        kind=args.kind,
        encoder=args.encoder,
        do_tune=args.tune,
        tune_sample_size=args.tune_sample,
    )
    save_model(pipeline, artifact, args.out)


if __name__ == "__main__":
    main()
