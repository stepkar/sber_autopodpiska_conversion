from __future__ import annotations

import logging
import os
import sys
import time

_CONFIGURED = False
_ROOT_NAME = "sber"


class _DurationFilter(logging.Filter):

    def __init__(self) -> None:
        super().__init__()
        self._t0 = time.time()

    def filter(self, record: logging.LogRecord) -> bool:
        record.elapsed = time.time() - self._t0
        return True


def setup_logging(level: str | int | None = None) -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    level = level or os.environ.get("LOG_LEVEL", "INFO")
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter(
            fmt="[%(asctime)s] [+%(elapsed)6.1fs] %(levelname)-5s %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
    )
    handler.addFilter(_DurationFilter())
    root = logging.getLogger(_ROOT_NAME)
    root.setLevel(level)
    root.handlers.clear()
    root.addHandler(handler)
    root.propagate = False
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    setup_logging()
    if not name.startswith(_ROOT_NAME):
        name = f"{_ROOT_NAME}.{name}"
    return logging.getLogger(name)
