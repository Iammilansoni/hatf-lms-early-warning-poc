"""Hybrid Attention Temporal Framework (HATF) - PyTorch implementation.

Architecture, mapped one-to-one onto the paper's components::

    x  (B, T, F)
     |
     |  multi-scale CAUSAL 1-D convolutions, kernel sizes {1, 3, 7}
     |  -> "very short", "short" and "medium" term behavioural change
     v
    (B, T, 3*C)
     |
     |  unidirectional LSTM  -> longer-range sequential dependency
     v
    H  (B, T, hidden)
     |
     |  multi-head attention, query = last valid hidden state,
     |  keys/values = every observed week, padding masked out
     v
    context (B, hidden)  +  residual last state  [+ static course embedding]
     |
     |  MLP head with dropout kept active at inference (MC dropout)
     v
    logit -> risk probability, with attention weights returned for explanation

Two design decisions are worth calling out because they are load-bearing:

**Causal convolutions.** Each convolution left-pads by ``k - 1`` so position
``t`` only ever convolves weeks ``<= t``. A same-padded convolution would let
week ``t + 1`` bleed into week ``t``, which would quietly break early prediction
the moment a sequence is truncated. This is the model-side half of the leakage
guarantee; the data-side half lives in ``src/features``.

**Sensitive attributes are excluded from the input by default.** The architecture
supports static embeddings for ``gender`` / ``age_group`` / ``academic_background``
(``model.include_sensitive_in_model``), but the shipped configuration feeds only
``course_id``. Fairness is then measured - and optionally regularised - rather
than assumed away. See ``docs/ETHICS.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.utils.config import ModelConfig


@dataclass
class HATFOutput:
    """Model output bundle.

    Attributes:
        logit: ``(B,)`` pre-sigmoid dropout-risk score.
        attention: ``(B, T)`` per-week attention weights, head-averaged and
            renormalised over observed weeks (sums to 1 across valid weeks).
        context: ``(B, hidden)`` attention context vector, exposed for analysis.
    """

    logit: Tensor
    attention: Tensor
    context: Tensor
    window_gates: Tensor | None = None

    @property
    def probability(self) -> Tensor:
        """Sigmoid of the logit."""
        return torch.sigmoid(self.logit)

    def mean_window_usage(self, mask: Tensor) -> Tensor:
        """``(B, K)`` average temporal-scale usage over the observed weeks."""
        if self.window_gates is None:
            raise ValueError("this model did not produce window gates")
        weights = mask.unsqueeze(-1).to(self.window_gates.dtype)
        return (self.window_gates * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1e-8)


class MultiScaleCausalConv(nn.Module):
    """Parallel causal 1-D convolutions at several temporal scales.

    With ``adaptive=True`` this implements the paper's **adaptive time windows**.
    Rather than fixing how much history each position looks at, a small gate
    predicts, *per student and per week*, how much weight to give each temporal
    scale:

        gate_t = softmax(W . x_t)                     over the kernel sizes
        out_t  = concat_k [ gate_{t,k} * conv_k(x)_t ]

    So a student whose behaviour swings week to week can have the model lean on
    the 1-week kernel, while a slow drifter is read through the 7-week kernel -
    "information-driven time windows aligned with the pace of the course and
    student", learned rather than configured.

    The gates are returned, not just used: they are the most legible
    interpretability signal this model produces on synthetic data (see
    ``docs/LIMITATIONS.md`` on why attention is not).
    """

    def __init__(
        self,
        in_features: int,
        channels_per_scale: int,
        kernel_sizes: list[int],
        adaptive: bool = True,
    ) -> None:
        super().__init__()
        self.kernel_sizes = list(kernel_sizes)
        self.adaptive = adaptive
        self.branches = nn.ModuleList(
            [nn.Conv1d(in_features, channels_per_scale, kernel_size=k) for k in self.kernel_sizes]
        )
        self.out_channels = channels_per_scale * len(self.kernel_sizes)
        self.norm = nn.LayerNorm(self.out_channels)
        # Gate reads the raw weekly features, so the chosen window depends on
        # what the student did, not on what the convolutions happened to encode.
        self.window_gate = nn.Linear(in_features, len(self.kernel_sizes)) if adaptive else None

    def forward(self, x: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        """
        Args:
            x: ``(B, T, F)`` features, already zeroed beyond the prediction week.
            mask: ``(B, T)`` boolean, ``True`` for observed weeks.

        Returns:
            ``(features (B, T, out_channels), window_gates (B, T, K))``. When the
            module is not adaptive the gates are uniform.
        """
        # Belt and braces: never let a padded week contribute, even if a caller
        # hands us a sequence that was not pre-zeroed.
        x = x * mask.unsqueeze(-1).to(x.dtype)
        signal = x.transpose(1, 2)  # (B, F, T)

        outputs = []
        for conv, kernel in zip(self.branches, self.kernel_sizes):
            # Left-pad only -> output position t depends on inputs <= t.
            padded = F.pad(signal, (kernel - 1, 0))
            outputs.append(conv(padded).transpose(1, 2))  # (B, T, C)

        if self.window_gate is not None:
            gates = torch.softmax(self.window_gate(x), dim=-1)  # (B, T, K)
            scaled = [
                branch * gates[:, :, i : i + 1] for i, branch in enumerate(outputs)
            ]
        else:
            gates = x.new_full(
                (x.shape[0], x.shape[1], len(self.kernel_sizes)), 1.0 / len(self.kernel_sizes)
            )
            scaled = outputs

        combined = torch.cat(scaled, dim=-1)  # (B, T, out_channels)
        return self.norm(F.gelu(combined)), gates


class TemporalAttentionPooling(nn.Module):
    """Multi-head attention that pools a week sequence into one context vector.

    The query is derived from the student's *current* state (the last observed
    week), so the returned weights read naturally as "which earlier weeks does
    this week's assessment of the student rest on".
    """

    def __init__(self, hidden_size: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.query_proj = nn.Linear(hidden_size, hidden_size)
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_size, num_heads=num_heads, dropout=dropout, batch_first=True
        )

    def forward(self, hidden: Tensor, last_state: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        """
        Args:
            hidden: ``(B, T, H)`` LSTM outputs.
            last_state: ``(B, H)`` hidden state at the last observed week.
            mask: ``(B, T)`` boolean, ``True`` for observed weeks.

        Returns:
            ``(context (B, H), attention (B, T))``.
        """
        query = self.query_proj(last_state).unsqueeze(1)  # (B, 1, H)
        context, weights = self.attention(
            query,
            hidden,
            hidden,
            key_padding_mask=~mask,
            need_weights=True,
            average_attn_weights=True,
        )
        attention = weights.squeeze(1)  # (B, T)

        # Padded weeks are already ~0 from the key mask; re-zero and renormalise so
        # the weights presented to educators are a clean distribution over the
        # weeks that actually exist.
        attention = attention * mask.to(attention.dtype)
        attention = attention / attention.sum(dim=1, keepdim=True).clamp_min(1e-8)
        return context.squeeze(1), attention


class HATFModel(nn.Module):
    """The full HATF network."""

    def __init__(
        self,
        num_features: int,
        config: ModelConfig,
        num_weeks: int,
        static_cardinalities: list[int] | None = None,
        static_columns: list[str] | None = None,
        sensitive_columns: list[str] | None = None,
    ) -> None:
        """
        Args:
            num_features: ``F``, the per-week feature count.
            config: Architecture hyper-parameters.
            num_weeks: ``T``, the maximum course length. Used to size the
                prediction-week embedding.
            static_cardinalities: Vocabulary size of each static column.
            static_columns: Names of the static columns, aligned with the above.
            sensitive_columns: Static columns considered sensitive. Unless
                ``config.include_sensitive_in_model`` is set they are dropped
                from the model input.
        """
        super().__init__()
        self.config = config
        self.num_features = num_features
        self.num_weeks = num_weeks
        self.static_columns = list(static_columns or [])
        self.static_cardinalities = list(static_cardinalities or [])
        sensitive = set(sensitive_columns or [])

        # Which static columns actually reach the network.
        self.used_static_indices: list[int] = []
        if config.use_static_features:
            for idx, name in enumerate(self.static_columns):
                if name in sensitive and not config.include_sensitive_in_model:
                    continue
                self.used_static_indices.append(idx)

        self.static_embeddings = nn.ModuleList(
            [
                nn.Embedding(self.static_cardinalities[idx], config.static_embed_dim)
                for idx in self.used_static_indices
            ]
        )
        static_dim = config.static_embed_dim * len(self.used_static_indices)

        # A prediction made at week 2 rests on two weeks of history; one made at
        # week 10 rests on ten. Telling the model which of those situations it is
        # in lets a single checkpoint calibrate itself per horizon instead of
        # averaging over all of them.
        self.week_embedding = nn.Embedding(num_weeks, config.static_embed_dim)
        static_dim += config.static_embed_dim

        self.conv = MultiScaleCausalConv(
            in_features=num_features,
            channels_per_scale=config.conv_channels_per_scale,
            kernel_sizes=config.kernel_sizes,
            adaptive=config.adaptive_windows,
        )
        self.conv_dropout = nn.Dropout(config.dropout_rate)

        self.lstm = nn.LSTM(
            input_size=self.conv.out_channels,
            hidden_size=config.hidden_size,
            num_layers=config.lstm_layers,
            batch_first=True,
            dropout=config.dropout_rate if config.lstm_layers > 1 else 0.0,
        )
        self.lstm_dropout = nn.Dropout(config.dropout_rate)

        self.pooling = TemporalAttentionPooling(
            hidden_size=config.hidden_size,
            num_heads=config.num_heads,
            dropout=config.dropout_rate,
        )

        # "BayesianDense" head: an ordinary MLP whose dropout stays switched on at
        # inference time, giving the Monte Carlo Dropout posterior approximation.
        self.head = nn.Sequential(
            nn.Linear(config.hidden_size + static_dim, config.hidden_size),
            nn.GELU(),
            nn.Dropout(config.dropout_rate),
            nn.Linear(config.hidden_size, 1),
        )

    def forward(self, x: Tensor, mask: Tensor, static: Tensor | None = None) -> HATFOutput:
        """
        Args:
            x: ``(B, T, F)`` scaled weekly features, zero beyond the prediction week.
            mask: ``(B, T)`` boolean, ``True`` for weeks the model may use.
            static: ``(B, S)`` integer category codes, or ``None``.

        Returns:
            A :class:`HATFOutput`.
        """
        if mask.dtype != torch.bool:
            mask = mask.bool()
        if not mask.any(dim=1).all():
            raise ValueError("every sequence must have at least one observed week")

        encoded, window_gates = self.conv(x, mask)
        encoded = self.conv_dropout(encoded)

        # A unidirectional LSTM over a right-padded sequence is safe: state at
        # week t never depends on later positions, and we read the state at the
        # last *observed* week rather than the last padded one.
        hidden, _ = self.lstm(encoded)
        hidden = self.lstm_dropout(hidden)

        lengths = mask.sum(dim=1)
        last_index = (lengths - 1).clamp(min=0)
        last_state = hidden[torch.arange(hidden.size(0), device=hidden.device), last_index]

        context, attention = self.pooling(hidden, last_state, mask)

        # No residual around the attention block, deliberately.
        #
        # An earlier version used `context + last_state`. Because the LSTM's final
        # hidden state already summarises the whole history, the model could route
        # everything through that path and ignore attention entirely.
        #
        # Two reasons for dropping it, in order of importance. First, the paper
        # applies the prediction head to the context vector directly
        # ("Dropout_Probability = BayesianDense(Context_Vector)"), so this is the
        # more faithful reading. Second, forcing the prediction through the
        # attention context gives the attention weights something to be
        # responsible for - though it did not, in the event, make them any less
        # uniform (see docs/LIMITATIONS.md).
        #
        # It costs a little accuracy: `make baselines` shows the CNN-LSTM baseline,
        # which pools the last hidden state instead, scoring marginally higher.
        # The difference is well inside the noise band at this sample size, and
        # chasing it would mean abandoning the paper's formulation for a rounding
        # error.
        pooled = context

        context_parts = [pooled, self.week_embedding(last_index.clamp(max=self.num_weeks - 1))]
        if self.static_embeddings:
            if static is None:
                raise ValueError("model was configured with static features but none were provided")
            context_parts.extend(
                embedding(static[:, column_idx])
                for embedding, column_idx in zip(self.static_embeddings, self.used_static_indices)
            )
        pooled = torch.cat(context_parts, dim=1)

        logit = self.head(pooled).squeeze(-1)
        return HATFOutput(
            logit=logit, attention=attention, context=context, window_gates=window_gates
        )

    @property
    def num_parameters(self) -> int:
        """Total trainable parameter count (small by design - this runs on CPU)."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def architecture_summary(self) -> dict[str, object]:
        """Human-readable description used by the ``/model-card`` endpoint."""
        return {
            "name": "HATF (Hybrid Attention Temporal Framework)",
            "num_parameters": self.num_parameters,
            "num_features": self.num_features,
            "conv_kernel_sizes": self.config.kernel_sizes,
            "conv_channels_per_scale": self.config.conv_channels_per_scale,
            "conv_padding": "causal (left-only)",
            "adaptive_time_windows": self.config.adaptive_windows,
            "window_scale_labels": [f"{k}-week" for k in self.config.kernel_sizes],
            "hidden_size": self.config.hidden_size,
            "lstm_layers": self.config.lstm_layers,
            "lstm_direction": "unidirectional",
            "attention_heads": self.config.num_heads,
            "dropout_rate": self.config.dropout_rate,
            "prediction_week_embedding": True,
            "static_features_used": [self.static_columns[i] for i in self.used_static_indices],
            "sensitive_attributes_in_model": self.config.include_sensitive_in_model,
        }


def build_model(
    num_features: int,
    config: ModelConfig,
    num_weeks: int,
    static_cardinalities: list[int],
    static_columns: list[str],
    sensitive_columns: list[str],
) -> HATFModel:
    """Construct a :class:`HATFModel` from configuration and dataset metadata."""
    return HATFModel(
        num_features=num_features,
        config=config,
        num_weeks=num_weeks,
        static_cardinalities=static_cardinalities,
        static_columns=static_columns,
        sensitive_columns=sensitive_columns,
    )


def enable_mc_dropout(model: nn.Module) -> None:
    """Put the model in eval mode but keep every ``nn.Dropout`` layer stochastic.

    This is the switch that turns a deterministic forward pass into one draw from
    the Monte Carlo Dropout approximate posterior. Everything else (LSTM, norms)
    stays deterministic, so the variation we measure comes only from the dropout
    masks in the temporal encoder and the prediction head.
    """
    model.eval()
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.train()
