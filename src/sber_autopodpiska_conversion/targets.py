from __future__ import annotations

import pandas as pd

from . import config

"""
Конверсия = в сессии было >= 1 события из TARGET_ACTIONS.
"""


def is_target_action(event_action: pd.Series) -> pd.Series:
    return event_action.isin(config.TARGET_ACTIONS)


def target_session_ids(hits: pd.DataFrame) -> set[str]:
    mask = is_target_action(hits["event_action"])
    return set(hits.loc[mask, "session_id"].astype(str).unique())
