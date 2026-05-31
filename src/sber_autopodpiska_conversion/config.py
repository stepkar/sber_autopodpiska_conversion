from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
FIGURES_DIR = ARTIFACTS_DIR / "figures"

SESSIONS_PKL = DATA_DIR / "ga_sessions.pkl"
SESSIONS_CSV = DATA_DIR / "ga_sessions.csv"
HITS_PKL = DATA_DIR / "ga_hits.pkl"
HITS_CSV = DATA_DIR / "ga_hits.csv"

SAMPLE_SESSIONS_CSV = DATA_DIR / "small_piece_of_ga_sessions.csv"
SAMPLE_HITS_CSV = DATA_DIR / "small_piece_of_ga_hits.csv"

DATASET_PARQUET = DATA_DIR / "sessions_with_target.parquet"

MODEL_PATH = MODELS_DIR / "conversion_pipeline.pkl"
METRICS_PATH = METRICS_DIR / "train_metrics.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_SPLITS = 5
N_JOBS = -1

DEFAULT_THRESHOLD = 0.5

# ga_hits.csv ~4 ГБ - читаем чанками
HITS_CSV_CHUNKSIZE = 1_000_000

TARGET_ACTIONS: tuple[str, ...] = (
    "sub_car_claim_click",
    "sub_car_claim_submit_click",
    "sub_open_dialog_click",
    "sub_custom_question_submit_click",
    "sub_call_number_click",
    "sub_callback_submit_click",
    "sub_submit_success",
    "sub_car_request_submit_click",
)

ORGANIC_MEDIUMS: frozenset[str] = frozenset({"organic", "referral", "(none)"})


@dataclass(frozen=True)
class FeatureConfig:
    id_cols: tuple[str, ...] = ("session_id", "client_id")
    datetime_cols: tuple[str, ...] = ("visit_date", "visit_time")
    numeric_cols: tuple[str, ...] = ("visit_number",)
    utm_cols: tuple[str, ...] = (
        "utm_source",
        "utm_medium",
        "utm_campaign",
        "utm_adcontent",
        "utm_keyword",
    )
    device_cols: tuple[str, ...] = (
        "device_category",
        "device_os",
        "device_brand",
        "device_model",
        "device_screen_resolution",
        "device_browser",
    )
    geo_cols: tuple[str, ...] = ("geo_country", "geo_city")


@dataclass
class TrainConfig:
    test_size: float = TEST_SIZE
    cv_splits: int = CV_SPLITS
    random_state: int = RANDOM_STATE
    ohe_min_frequency: float | int = 10
    # HGB требует cardinality <= 255 бинов, 254 - с запасом под NaN
    max_categories: int = 254
    target_roc_auc: float = 0.65
    n_optuna_trials: int = 80
    optuna_cv_splits: int = 3
    extra_categories: tuple[str, ...] = field(default_factory=tuple)


FEATURES = FeatureConfig()


def ensure_dirs() -> None:
    for d in (DATA_DIR, ARTIFACTS_DIR, MODELS_DIR, METRICS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)
