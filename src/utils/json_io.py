"""JSON writing that produces *valid* JSON.

Python's ``json`` module emits bare ``NaN`` and ``Infinity`` tokens by default.
That is not valid JSON: `RFC 8259` has no such literals, so every strict parser
rejects the file — JavaScript's ``JSON.parse``, ``jq``, Go, Rust, and anything
else that reads these artifacts.

It matters here because non-finite values are *legitimate* in this project. An
undefined rate is genuinely undefined: a demographic group with no negative
cases has no false-positive rate, and a confidence bucket with no predictions in
it has no observed accuracy. Reporting those as ``0.0`` would be a lie (see
``group_confusion`` in ``src/models/fairness.py``), so they stay non-finite right
up until they are written — and then become ``null``, which is what JSON has for
"no value".
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def sanitise(value: Any) -> Any:
    """Recursively replace non-finite floats with ``None``.

    Args:
        value: Any JSON-serialisable structure.

    Returns:
        The same structure with ``NaN`` / ``inf`` / ``-inf`` replaced by ``None``.
    """
    if isinstance(value, dict):
        return {k: sanitise(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitise(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def dumps(payload: Any, indent: int = 2) -> str:
    """Serialise to strictly valid JSON.

    ``allow_nan=False`` is belt and braces: :func:`sanitise` has already removed
    every non-finite value, so this raises only if a new code path introduces one
    — which is exactly when we want to hear about it.
    """
    return json.dumps(sanitise(payload), indent=indent, allow_nan=False)


def write_json(path: str | Path, payload: Any, indent: int = 2) -> Path:
    """Write ``payload`` to ``path`` as valid JSON. Returns the path written."""
    destination = Path(path)
    destination.write_text(dumps(payload, indent=indent), encoding="utf-8")
    return destination
