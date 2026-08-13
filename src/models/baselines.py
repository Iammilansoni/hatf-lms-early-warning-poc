"""Baseline models for the comparison in the paper's Table 2.

A model is only as good as what it is measured against. The paper compares HATF
with classical machine learning, plain deep sequence models and attention-based
architectures; this module implements the same ladder so the claim can be
checked on this POC's data rather than taken on trust.

Every baseline is held to **identical conditions**: same splits, same seed, same
truncated sequences, same class weighting, same early-stopping rule, same
validation-fitted calibration and threshold. Any difference in the results table
is therefore attributable to the architecture and nothing else.

The deep baselines are deliberately ablations of HATF rather than reimplementations
from their source papers - each one removes a specific component, so the table
reads as "what does this piece actually buy?":

    CNN             convolutions only, no recurrence, no attention
    LSTM            recurrence only, no multi-scale convolution
    CNN-LSTM        both, but no attention          (HATF minus attention)
    Attention-CNN   convolution + attention, no recurrence
    Transformer     self-attention over weeks instead of recurrence
    HATF            all of it, plus adaptive windows

Because they are ablations, this table cannot support a claim that HATF beats the
*published* CNN, LSTM or Transformer dropout models - only that, holding
everything else fixed, adding or removing these components does or does not help
on this data. On this synthetic cohort the answer is that it does not; see
``docs/LIMITATIONS.md``.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.models.hatf import HATFOutput, MultiScaleCausalConv
from src.utils.config import ModelConfig


def _last_valid(hidden: Tensor, mask: Tensor) -> Tensor:
    """Hidden state at the last observed week of each sequence."""
    index = (mask.sum(dim=1) - 1).clamp(min=0)
    return hidden[torch.arange(hidden.size(0), device=hidden.device), index]


def _masked_mean(hidden: Tensor, mask: Tensor) -> Tensor:
    """Mean over observed weeks only."""
    weights = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1e-8)


def _uniform_attention(mask: Tensor) -> Tensor:
    """Placeholder attention for models that have none, so the output type matches."""
    weights = mask.to(torch.float32)
    return weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)


class _BaselineBase(nn.Module):
    """Shared plumbing: week/course embeddings and the prediction head.

    Every baseline gets the same static context and the same head as HATF, so the
    comparison isolates the *temporal encoder* rather than rewarding HATF for
    incidental extras.
    """

    def __init__(self, config: ModelConfig, num_weeks: int, encoder_dim: int) -> None:
        super().__init__()
        self.config = config
        self.num_weeks = num_weeks
        self.week_embedding = nn.Embedding(num_weeks, config.static_embed_dim)
        self.head = nn.Sequential(
            nn.Linear(encoder_dim + config.static_embed_dim, config.hidden_size),
            nn.GELU(),
            nn.Dropout(config.dropout_rate),
            nn.Linear(config.hidden_size, 1),
        )

    def _finish(self, pooled: Tensor, mask: Tensor) -> Tensor:
        week_index = (mask.sum(dim=1) - 1).clamp(min=0, max=self.num_weeks - 1)
        return self.head(torch.cat([pooled, self.week_embedding(week_index)], dim=1)).squeeze(-1)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class CNNBaseline(_BaselineBase):
    """Multi-scale causal convolutions, mean-pooled. No recurrence, no attention."""

    def __init__(self, num_features: int, config: ModelConfig, num_weeks: int, **_: object) -> None:
        conv = MultiScaleCausalConv(
            num_features, config.conv_channels_per_scale, config.kernel_sizes, adaptive=False
        )
        super().__init__(config, num_weeks, conv.out_channels)
        self.conv = conv
        self.dropout = nn.Dropout(config.dropout_rate)

    def forward(self, x: Tensor, mask: Tensor, static: Tensor | None = None) -> HATFOutput:
        mask = mask.bool()
        encoded, _ = self.conv(x, mask)
        pooled = _masked_mean(self.dropout(encoded), mask)
        return HATFOutput(self._finish(pooled, mask), _uniform_attention(mask), pooled)


class LSTMBaseline(_BaselineBase):
    """A plain unidirectional LSTM over the raw weekly features."""

    def __init__(self, num_features: int, config: ModelConfig, num_weeks: int, **_: object) -> None:
        super().__init__(config, num_weeks, config.hidden_size)
        self.lstm = nn.LSTM(num_features, config.hidden_size, batch_first=True)
        self.dropout = nn.Dropout(config.dropout_rate)

    def forward(self, x: Tensor, mask: Tensor, static: Tensor | None = None) -> HATFOutput:
        mask = mask.bool()
        hidden, _ = self.lstm(x * mask.unsqueeze(-1).to(x.dtype))
        pooled = self.dropout(_last_valid(hidden, mask))
        return HATFOutput(self._finish(pooled, mask), _uniform_attention(mask), pooled)


class CNNLSTMBaseline(_BaselineBase):
    """Convolutions then an LSTM - HATF with the attention layer removed."""

    def __init__(self, num_features: int, config: ModelConfig, num_weeks: int, **_: object) -> None:
        conv = MultiScaleCausalConv(
            num_features, config.conv_channels_per_scale, config.kernel_sizes, adaptive=False
        )
        super().__init__(config, num_weeks, config.hidden_size)
        self.conv = conv
        self.lstm = nn.LSTM(conv.out_channels, config.hidden_size, batch_first=True)
        self.dropout = nn.Dropout(config.dropout_rate)

    def forward(self, x: Tensor, mask: Tensor, static: Tensor | None = None) -> HATFOutput:
        mask = mask.bool()
        encoded, _ = self.conv(x, mask)
        hidden, _ = self.lstm(encoded)
        pooled = self.dropout(_last_valid(hidden, mask))
        return HATFOutput(self._finish(pooled, mask), _uniform_attention(mask), pooled)


class AttentionCNNBaseline(_BaselineBase):
    """Convolutions plus attention pooling - HATF with the LSTM removed."""

    def __init__(self, num_features: int, config: ModelConfig, num_weeks: int, **_: object) -> None:
        conv = MultiScaleCausalConv(
            num_features, config.conv_channels_per_scale, config.kernel_sizes, adaptive=False
        )
        super().__init__(config, num_weeks, conv.out_channels)
        self.conv = conv
        self.attention = nn.MultiheadAttention(
            conv.out_channels, num_heads=config.num_heads, dropout=config.dropout_rate,
            batch_first=True,
        )
        self.query = nn.Linear(conv.out_channels, conv.out_channels)
        self.dropout = nn.Dropout(config.dropout_rate)

    def forward(self, x: Tensor, mask: Tensor, static: Tensor | None = None) -> HATFOutput:
        mask = mask.bool()
        encoded, _ = self.conv(x, mask)
        encoded = self.dropout(encoded)
        query = self.query(_last_valid(encoded, mask)).unsqueeze(1)
        context, weights = self.attention(
            query, encoded, encoded, key_padding_mask=~mask, need_weights=True,
            average_attn_weights=True,
        )
        attention = weights.squeeze(1) * mask.to(weights.dtype)
        attention = attention / attention.sum(dim=1, keepdim=True).clamp_min(1e-8)
        pooled = context.squeeze(1)
        return HATFOutput(self._finish(pooled, mask), attention, pooled)


class TransformerBaseline(_BaselineBase):
    """A causal Transformer encoder over the weeks, in place of recurrence."""

    def __init__(self, num_features: int, config: ModelConfig, num_weeks: int, **_: object) -> None:
        super().__init__(config, num_weeks, config.hidden_size)
        self.project = nn.Linear(num_features, config.hidden_size)
        self.positions = nn.Embedding(num_weeks, config.hidden_size)
        layer = nn.TransformerEncoderLayer(
            d_model=config.hidden_size,
            nhead=config.num_heads,
            dim_feedforward=config.hidden_size * 2,
            dropout=config.dropout_rate,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=1)
        self.dropout = nn.Dropout(config.dropout_rate)

    def forward(self, x: Tensor, mask: Tensor, static: Tensor | None = None) -> HATFOutput:
        mask = mask.bool()
        weeks = torch.arange(x.shape[1], device=x.device)
        hidden = self.project(x * mask.unsqueeze(-1).to(x.dtype)) + self.positions(weeks)[None]

        # Causal self-attention: week t may not attend to week t+1. Without this a
        # Transformer baseline would leak the future and post an unbeatable score.
        causal = torch.triu(torch.ones(x.shape[1], x.shape[1], dtype=torch.bool, device=x.device), 1)
        hidden = self.encoder(hidden, mask=causal, src_key_padding_mask=~mask)
        pooled = self.dropout(_last_valid(hidden, mask))
        return HATFOutput(self._finish(pooled, mask), _uniform_attention(mask), pooled)


#: Deep baselines, in the order the results table should read.
DEEP_BASELINES: dict[str, type[_BaselineBase]] = {
    "CNN": CNNBaseline,
    "LSTM": LSTMBaseline,
    "CNN-LSTM": CNNLSTMBaseline,
    "Attention-CNN": AttentionCNNBaseline,
    "Transformer": TransformerBaseline,
}


# ---------------------------------------------------------------------------
# Classical machine learning
# ---------------------------------------------------------------------------


def flatten_window(x: np.ndarray, weeks: np.ndarray) -> np.ndarray:
    """Collapse each truncated sequence into a fixed-length feature vector.

    Classical models cannot consume a variable-length sequence, so they get the
    aggregates a competent analyst would hand-build: the mean over observed
    weeks, the most recent week, and the change between the first and second half
    of what has been seen. Only weeks ``<= t`` are touched, so the comparison
    inherits the same leakage guarantee as everything else.

    Args:
        x: ``(M, T, F)`` sequences.
        weeks: ``(M,)`` prediction week per row.

    Returns:
        ``(M, 3F)`` feature matrix.
    """
    rows = []
    for sequence, week in zip(x, weeks):
        observed = sequence[: int(week)]
        half = max(int(week) // 2, 1)
        rows.append(
            np.concatenate(
                [
                    observed.mean(axis=0),
                    observed[-1],
                    observed[half:].mean(axis=0) - observed[:half].mean(axis=0),
                ]
            )
        )
    return np.asarray(rows, dtype=np.float64)


def build_classical_models(seed: int, class_weight: str | None = "balanced") -> dict[str, object]:
    """The classical ladder from the paper: logistic regression, random forest, SVM."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC

    return {
        "Logistic Regression": LogisticRegression(
            max_iter=3000, C=0.3, class_weight=class_weight, random_state=seed
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=5,
            class_weight=class_weight,
            random_state=seed,
            n_jobs=-1,
        ),
        "SVM": SVC(
            C=1.0, kernel="rbf", probability=True, class_weight=class_weight, random_state=seed
        ),
    }
