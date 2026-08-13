"""Sequence truncation, padding/masking and the PyTorch dataset.

The single most important function here is :func:`truncate_sequences`. Early
prediction is the point of the system, so a prediction "at week ``t``" must see
weeks ``1..t`` and nothing else. Truncation zeroes every later week and marks it
invalid in the mask; the model's causal convolutions and its attention mask then
guarantee those positions cannot influence the output.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def truncate_sequences(
    x: np.ndarray, weeks: np.ndarray | int, max_weeks: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Keep weeks ``1..t`` of each sequence and mask the rest.

    Args:
        x: ``(B, T, F)`` (or ``(T, F)`` for a single student) feature array.
        weeks: Prediction week ``t`` per row, 1-indexed. A scalar is broadcast.
        max_weeks: Optional override of ``T``.

    Returns:
        ``(x_truncated, mask)`` where ``mask`` is ``(B, T)`` boolean with ``True``
        marking weeks the model is allowed to see. Padded positions in
        ``x_truncated`` are exactly zero.
    """
    single = x.ndim == 2
    if single:
        x = x[None, ...]

    batch, total_weeks, _ = x.shape
    total_weeks = max_weeks or total_weeks

    if np.ndim(weeks) == 0:
        week_array = np.full(batch, int(weeks), dtype=np.int64)
    else:
        week_array = np.asarray(weeks, dtype=np.int64)
    if week_array.shape[0] != batch:
        raise ValueError(f"weeks has length {week_array.shape[0]} but batch is {batch}")
    if (week_array < 1).any() or (week_array > total_weeks).any():
        raise ValueError(f"weeks must lie in [1, {total_weeks}], got {week_array.min()}..{week_array.max()}")

    positions = np.arange(total_weeks)[None, :]
    mask = positions < week_array[:, None]
    x_truncated = (x * mask[:, :, None]).astype(np.float32)

    if single:
        return x_truncated[0], mask[0]
    return x_truncated, mask


def expand_student_weeks(
    student_indices: np.ndarray, min_week: int, max_week: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build every ``(student, prediction week)`` training example.

    One model serves every week: instead of training a separate classifier per
    week, each student contributes one example per week from ``min_week`` to
    ``max_week``. That is what lets a single checkpoint answer "what is the risk
    at week 2?" and "what is the risk at week 9?" consistently.

    Returns:
        ``(row_indices, weeks)`` - flat, aligned arrays.
    """
    if max_week < min_week:
        raise ValueError(f"max_week ({max_week}) must be >= min_week ({min_week})")
    weeks = np.arange(min_week, max_week + 1, dtype=np.int64)
    rows = np.repeat(np.asarray(student_indices, dtype=np.int64), len(weeks))
    tiled = np.tile(weeks, len(student_indices))
    return rows, tiled


class SequenceDataset(Dataset):
    """Yields truncated sequences for ``(student, week)`` pairs."""

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        static: np.ndarray,
        student_indices: np.ndarray,
        min_week: int,
        max_week: int,
        sensitive: np.ndarray | None = None,
    ) -> None:
        """
        Args:
            x: ``(N, T, F)`` scaled features for the *whole* dataset.
            y: ``(N,)`` labels.
            static: ``(N, S)`` static category codes.
            student_indices: Rows belonging to this split.
            min_week: First week a prediction may be made for.
            max_week: Last week (usually ``T``).
            sensitive: Optional ``(N, K)`` codes used by the fairness regulariser.
        """
        self.x = x
        self.y = y.astype(np.float32)
        self.static = static
        self.sensitive = sensitive
        self.rows, self.weeks = expand_student_weeks(student_indices, min_week, max_week)
        self.total_weeks = int(x.shape[1])

    def __len__(self) -> int:
        return int(len(self.rows))

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = int(self.rows[index])
        week = int(self.weeks[index])

        sequence = self.x[row]
        mask = np.arange(self.total_weeks) < week
        truncated = sequence * mask[:, None]

        item = {
            "x": torch.from_numpy(np.ascontiguousarray(truncated, dtype=np.float32)),
            "mask": torch.from_numpy(mask),
            "static": torch.from_numpy(np.ascontiguousarray(self.static[row])),
            "y": torch.tensor(self.y[row], dtype=torch.float32),
            "week": torch.tensor(week, dtype=torch.long),
            "row": torch.tensor(row, dtype=torch.long),
        }
        if self.sensitive is not None:
            item["sensitive"] = torch.from_numpy(np.ascontiguousarray(self.sensitive[row]))
        return item


def make_dataloader(
    dataset: SequenceDataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
    generator: torch.Generator | None = None,
) -> DataLoader:
    """Standard DataLoader wrapper (``num_workers=0`` keeps the demo portable)."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=False,
        generator=generator,
    )


def to_model_inputs(
    x: np.ndarray, weeks: np.ndarray | int, static: np.ndarray
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convenience helper: truncate a NumPy batch and hand back model-ready tensors."""
    x_truncated, mask = truncate_sequences(x, weeks)
    return (
        torch.from_numpy(np.ascontiguousarray(x_truncated, dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(mask)),
        torch.from_numpy(np.ascontiguousarray(np.atleast_2d(static))),
    )
