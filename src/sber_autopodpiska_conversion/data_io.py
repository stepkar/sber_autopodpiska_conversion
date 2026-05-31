from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import config
from .logging_setup import get_logger
from .targets import is_target_action

log = get_logger(__name__)

"""
ga_hits.csv ~4 ГБ - таргет считаем потоково чанками.
ga_sessions читаем целиком.
"""

_HITS_TARGET_USECOLS = ["session_id", "event_action"]


def load_sessions(path: Path | str | None = None) -> pd.DataFrame:
    if path is not None:
        return _read_any(Path(path))
    if config.SESSIONS_PKL.exists():
        log.info("Читаю сессии из pkl: %s", config.SESSIONS_PKL)
        return pd.read_pickle(config.SESSIONS_PKL)
    log.info("Читаю сессии из csv: %s", config.SESSIONS_CSV)
    return pd.read_csv(config.SESSIONS_CSV, low_memory=False)


def _read_any(path: Path) -> pd.DataFrame:
    if path.suffix == ".pkl":
        return pd.read_pickle(path)
    return pd.read_csv(path, low_memory=False)


def build_target_index(hits_path: Path | str | None = None) -> set[str]:
    if hits_path is not None:
        path = Path(hits_path)
    elif config.HITS_CSV.exists():
        path = config.HITS_CSV
    else:
        path = config.HITS_PKL

    if path.suffix == ".pkl":
        log.info("Читаю hits из pkl целиком: %s", path)
        hits = pd.read_pickle(path)
        mask = is_target_action(hits["event_action"])
        return set(hits.loc[mask, "session_id"].astype(str).unique())

    log.info("Потоково читаю hits из csv чанками по %d строк: %s", config.HITS_CSV_CHUNKSIZE, path)
    targets: set[str] = set()
    total_rows = 0
    reader = pd.read_csv(
        path,
        usecols=_HITS_TARGET_USECOLS,
        chunksize=config.HITS_CSV_CHUNKSIZE,
        low_memory=False,
    )
    for i, chunk in enumerate(reader, start=1):
        total_rows += len(chunk)
        mask = is_target_action(chunk["event_action"])
        targets.update(chunk.loc[mask, "session_id"].astype(str).unique())
        log.info("чанк %d: всего строк %d, целевых сессий %d", i, total_rows, len(targets))
    return targets


def build_dataset(
    sessions_path: Path | str | None = None,
    hits_path: Path | str | None = None,
) -> pd.DataFrame:
    sessions = load_sessions(sessions_path)
    sessions["session_id"] = sessions["session_id"].astype(str)
    targets = build_target_index(hits_path)
    sessions["converted"] = sessions["session_id"].isin(targets).astype("int8")
    rate = float(sessions["converted"].mean())
    log.info("Датасет готов: %d визитов, конверсия %.4f", len(sessions), rate)
    return sessions


def save_dataset(df: pd.DataFrame, path: Path | str | None = None) -> Path:
    out = Path(path) if path is not None else config.DATASET_PARQUET
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(out, index=False)
    except (ImportError, ValueError):
        out = out.with_suffix(".pkl")
        df.to_pickle(out)
        log.warning("parquet недоступен (нет pyarrow) - сохранил в pkl: %s", out)
    else:
        log.info("Сохранил датасет: %s", out)
    return out


def load_dataset(path: Path | str | None = None) -> pd.DataFrame:
    p = Path(path) if path is not None else config.DATASET_PARQUET
    if not p.exists() and p.suffix == ".parquet":
        p = p.with_suffix(".pkl")
    if p.suffix == ".pkl":
        return pd.read_pickle(p)
    return pd.read_parquet(p)


def load_sample() -> pd.DataFrame:
    sessions = pd.read_csv(config.SAMPLE_SESSIONS_CSV, low_memory=False)
    sessions["session_id"] = sessions["session_id"].astype(str)
    hits = pd.read_csv(config.SAMPLE_HITS_CSV, low_memory=False)
    mask = is_target_action(hits["event_action"])
    targets = set(hits.loc[mask, "session_id"].astype(str).unique())
    sessions["converted"] = sessions["session_id"].isin(targets).astype("int8")
    return sessions


def main() -> None:
    parser = argparse.ArgumentParser(description="Собрать датасет сессии+таргет")
    parser.add_argument("--sessions", default=None, help="путь к ga_sessions (csv/pkl)")
    parser.add_argument("--hits", default=None, help="путь к ga_hits (csv/pkl)")
    parser.add_argument("--out", default=None, help="куда сохранить датасет")
    args = parser.parse_args()
    config.ensure_dirs()
    df = build_dataset(args.sessions, args.hits)
    save_dataset(df, args.out)


if __name__ == "__main__":
    main()
