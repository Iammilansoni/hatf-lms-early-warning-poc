"""Project-wide logging setup.

All modules log through :func:`get_logger`; ``print`` is reserved for the small
number of CLI scripts whose *output itself* is the product (e.g. a summary table).
"""

from __future__ import annotations

import logging
import sys

_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)-28s | %(message)s"
_DATE_FORMAT = "%H:%M:%S"
_CONFIGURED = False


def setup_logging(level: int | str = logging.INFO) -> None:
    """Configure the root logger once, writing to stdout."""
    global _CONFIGURED
    if _CONFIGURED:
        return

    handler = logging.StreamHandler(stream=sys.stdout)
    handler.setFormatter(logging.Formatter(fmt=_LOG_FORMAT, datefmt=_DATE_FORMAT))

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)

    # Third-party libraries are noisy at INFO; keep the demo output readable.
    for noisy in ("matplotlib", "urllib3", "asyncio", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a module-scoped logger, configuring logging on first use."""
    setup_logging()
    return logging.getLogger(name)
