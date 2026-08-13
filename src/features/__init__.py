"""Temporal feature engineering: raw weekly logs -> leakage-free model sequences.

Import from the concrete modules (``src.features.build_features``,
``src.features.sequence_utils``). This package deliberately re-exports nothing:
``build_features`` is also a ``python -m`` entry point, and eagerly importing it
here would load it twice.
"""
