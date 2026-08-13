# Architecture

How the system fits together, and why each piece is shaped the way it is.

---

## 1. System overview

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                          OFFLINE  (make pipeline)                            │
│                                                                              │
│  generate_synthetic.py ──▶ data/raw/*.csv                                    │
│         │                    students.csv · weekly_engagement.csv            │
│         │                    generation_metadata.json (audit trail)          │
│         ▼                                                                    │
│  build_features.py ──────▶ data/processed/                                   │
│         │                    sequences.npz  (N, T, F) scaled + raw           │
│         │                    metadata.json  (features, scaler, splits)       │
│         │                    features.parquet (tidy, for inspection)         │
│         ▼                                                                    │
│  train.py ───────────────▶ artifacts/                                        │
│         │                    model/model.pt · model/model_card.json          │
│         │                    metrics/{overall,weekwise,uncertainty,training} │
│         │                    fairness/fairness_report.json                   │
│         ▼                                                                    │
│  predict.py ─────────────▶ artifacts/predictions/cohort_predictions.parquet  │
│  generate_sample_outputs ─▶ artifacts/explanations/ · artifacts/plots/       │
└──────────────────────────────────────────────────────────────────────────────┘
                                       │
┌──────────────────────────────────────┼───────────────────────────────────────┐
│                          ONLINE      ▼                                       │
│                                                                              │
│   HATFRepository  (loads model + data + artifacts once, at startup)          │
│         │                                                                    │
│         ├── HATFPredictor ──▶ live MC-dropout inference                      │
│         ├── explain_student ─▶ attention + occlusion + narrative             │
│         └── cached cohort ──▶ instant dashboard loads                        │
│         │                                                                    │
│         ▼                                                                    │
│   FastAPI (:8000)  ◀── HTTP ──  Next.js dashboard (:3000)                    │
│         │                       Streamlit dashboard (:8501, optional)        │
│         └── /docs  OpenAPI                                                   │
└──────────────────────────────────────────────────────────────────────────────┘
```

**Why the split.** The offline stage is deterministic and slow-ish; the online stage must answer in
under a second. Precomputing the cohort table at build time means the dashboard's first paint is a
parquet read, while `/predict` still runs the real model so the demo shows genuine live inference.

---

## 2. The HATF model

```
x  (B, T, F)   truncated at the prediction week, padded weeks exactly zero
│
├─ MultiScaleCausalConv                                    ← paper: multi-scale temporal modelling
│    Conv1d(F → 16, k=1)  left-pad 0    very short term        + adaptive time windows
│    Conv1d(F → 16, k=3)  left-pad 2    short term
│    Conv1d(F → 16, k=7)  left-pad 6    medium term
│    gate_t = softmax(W · x_t)          per student, per week
│    concat[gate_k · conv_k] → LayerNorm → GELU → (B, T, 48)
│
├─ LSTM(48 → 64), unidirectional, 1 layer                  ← paper: sequential dependency
│    → H (B, T, 64)
│
├─ TemporalAttentionPooling                                ← paper: attention over time periods
│    query   = Linear(h_last)          the student's current state
│    key/val = H                       every observed week
│    nn.MultiheadAttention(64, heads=8, key_padding_mask=~mask)
│    → context (B, 64), attention (B, T) renormalised over observed weeks
│
├─ pooled = context + h_last           residual: whole history + most recent state
│    ⧺ week_embedding(prediction_week)
│    ⧺ course_embedding(course_id)
│
└─ MLP head: Linear(80 → 64) → GELU → Dropout → Linear(64 → 1)
     dropout stays ACTIVE at inference                     ← paper: Bayesian-style uncertainty
     → logit → sigmoid → Platt calibration → risk probability
```

59,521 parameters. Trains in ~14 seconds on a laptop CPU.

### Adaptive time windows

The paper's headline contribution is that HATF does **not** impose a fixed window size:
it "trains adaptable, information-driven time windows that are more aligned with the pace
of the course and student".

The implementation is a gate over the temporal scales, computed from the raw weekly features
and applied per student and per week:

```
gate_t = softmax(W · x_t)                    over the kernel sizes {1, 3, 7}
out_t  = concat_k [ gate_{t,k} · conv_k(x)_t ]
```

So a student whose behaviour swings week to week can be read through the 1-week kernel while
a slow drifter is read through the 7-week one — and the choice is learned from behaviour rather
than configured. The gate sees the raw features, not the convolution outputs, so the chosen
window depends on what the student *did*.

The gates are returned rather than merely used. `GET /students/{id}/explanation` exposes them as
`temporal_window_usage`, and both dashboards show which scale dominated for that student. On this
synthetic cohort they vary considerably more than the attention weights do, which makes them the
more useful of the two interpretability signals here.

`model.adaptive_windows: false` falls back to an equal-weight combination; `make baselines`
measures the difference directly — and, honestly, does not find one worth having on this synthetic
cohort. See [LIMITATIONS.md](LIMITATIONS.md#hatf-does-not-beat-simpler-models-on-the-demo-cohort).
The mechanism is implemented and interpretable; whether it earns its parameters is a separate
question, and the answer here is measured rather than asserted.

### Why the attention query is the last hidden state

A learned constant query would produce the same "which weeks matter" pattern for every student. Using
the final observed hidden state makes the query *content-dependent*, so the weights read naturally as
"which earlier weeks does this week's assessment of **this** student rest on" — which is the sentence
an advisor actually needs.

### Why a prediction-week embedding

A prediction at week 2 rests on two weeks of history; one at week 8 rests on eight. Without telling
the model which situation it is in, a single checkpoint averages over all horizons. Adding the
embedding lifted week-2 ROC-AUC from 0.744 to 0.884 — the single largest improvement in the project.

---

## 3. Leakage control

Four independent mechanisms, because one is not enough and this is the failure mode that would
invalidate every number in the repository.

| # | Control | Where | Verified by |
|---|---|---|---|
| 1 | **Split by student, never by week** | `build_features.split_students` | `test_splits_are_disjoint_and_stratified` |
| 2 | **Derived features use weeks ≤ t only** | `build_features.build_causal_frame` | `test_truncating_the_input_does_not_change_past_features` |
| 3 | **Causal convolutions (left padding)** | `hatf.MultiScaleCausalConv` | `test_causal_convolution_never_looks_forward` |
| 4 | **Scaler and fill constants fitted on training students only** | `build_features.build_features` | `test_scaler_statistics_come_from_training_students_only` |

Plus: `final_dropout` is never a feature (`test_label_is_never_a_feature`), the adaptive window gate
is checked separately (`test_window_gates_stay_causal`, since it reads the raw features and would be
an easy place to leak), and the whole model is checked end-to-end by overwriting every masked week
with noise ×50 and requiring bit-identical output.

### The truncation-invariance test

This is the one worth understanding. `build_causal_frame` is a **pure function** of the rows it is
handed. So the test can compute features from a student's full 8-week history, compute them again
from a copy truncated at week `t`, and assert the overlapping rows are identical — for every `t`.

A rolling mean that peeks forward, a `bfill` instead of an `ffill`, a global normalisation over the
whole course: all of them break this test immediately. It proves the property rather than asserting
that the code looks right.

---

## 4. Training protocol

**One model, every week.** Each student contributes one example per prediction week from
`min_prediction_week` to `T`, truncated to what was knowable then. 319 training students × 7 weeks =
2,233 examples.

The catch: those 7 examples share a label and overlap heavily, so the **effective sample size is
closer to 319 than 2,233**. Capacity and regularisation are set for the smaller number:

| Mechanism | Setting | Reason |
|---|---|---|
| Narrow convolutions | 16 channels per scale | Capacity matched to effective sample size |
| Adaptive window gate | learned, per student per week | The paper's flexible time windows |
| Dropout | 0.35 | Also does double duty as the MC-dropout posterior |
| Weight decay | 1e-3 | |
| Input jitter | σ = 0.10 on observed weeks | Makes memorising individual trajectories much harder |
| Early stopping | validation ROC-AUC, patience 12 | Threshold-free, stable under class imbalance |
| LR schedule | halve on plateau | |
| Class weighting | `pos_weight` = neg/pos ≈ 2.3 | Dropout is the minority class |
| Fairness penalty | λ = 0.15 in-batch demographic parity | See `docs/ETHICS.md` — measured, and it did not help |

Validation is 20% rather than the usual 15%: both early stopping *and* the operating threshold are
chosen on it, and on a few hundred students a 15% split is too noisy for either.

---

## 5. From logit to a number a human reads

```
logit ──sigmoid──▶ raw score ──Platt──▶ calibrated probability ──bands──▶ low / medium / high
                       │                        │                            │
              ranking is correct        0.30 means ~30%         medium = "would be flagged"
              but scale is inflated     (ECE 0.047 → 0.036)     high   = flagged with margin
              by class weighting
```

**Calibration.** Class weighting is necessary and it inflates the probability scale. Platt scaling
(two parameters, fitted on validation) restores it. Being monotonic, ROC-AUC is untouched.

**Bands derive from the threshold**, not from hard-coded 0.35/0.60 constants:

```
low     : p <  threshold                                   (not flagged)
medium  : threshold ≤ p < threshold + (1−threshold)·0.45    (flagged)
high    : p ≥ threshold + (1−threshold)·0.45                (flagged with a wide margin)
```

Hard-coded bands drift out of step with the point at which the system would actually act. This was a
real bug during development: bands sat at 0.35/0.60 while the threshold was 0.22, so "low risk"
students were being shown as medium.

**Uncertainty.** 30 stochastic forward passes with dropout active. The mean is the reported risk; the
standard deviation drives `confidence_score = 1 − std/0.5` and the review flag. A prediction is
escalated when the passes disagree (`std > 0.08`) **or** the mean sits within ±0.10 of the threshold —
both mean the same thing to an advisor: the model should not be the deciding voice here.

---

## 6. Explanation pipeline

```
prediction ─┬─▶ attention weights ──────▶ top-k weeks              "when"
            │
            ├─▶ occlusion importance ───▶ top-k behavioural        "what"
            │     replace each feature      indicators, ranked
            │     with the cohort average
            │     and re-run the model
            │     (1 batched pass, 23 variants)
            │
            ├─▶ raw values vs cohort ────▶ "2.1 vs 6.4 logins/week"  "how much"
            │
            ├─▶ uncertainty ────────────▶ confidence + review flag  "how sure"
            │
            └─▶ templates ──────────────▶ narrative + advisor actions
```

Occlusion is used rather than attention-weighted feature deviation because it **asks the model**
rather than describing the data. It is a sensitivity measure, not a causal attribution, and the API
returns that caveat in the payload rather than leaving it to the reader.

### Two safeguards that stop the explanation lying

Both were added after the explanation produced statements that were technically derived from the
model and nonetheless wrong.

**1 · Indicators must agree with themselves.** Occlusion says the model is *sensitive* to a feature,
not that the student's value on it is bad. Ranking on occlusion alone produced lines like
*"late submissions is below the cohort average, and this contributes to risk"* — incoherent to an
educator and fatal to their trust in everything else on the page. A signal is now presented as
raising risk only when the model's sensitivity **and** the student's actual deviation from the cohort
point the same way. `test_indicators_never_contradict_themselves` enforces it across students and weeks.

**2 · Attention claims must match the distribution.** On this synthetic cohort attention is
effectively uniform (mean spread 0.017 against a uniform weight of 0.125). Reporting "the model
weighs weeks 2, 4 and 5 most heavily" when the weights are 0.201/0.200/0.199 is reading noise as
insight. `attention_is_concentrated()` compares the spread against the uniform weight; when it is
flat, the narrative says the model draws on the history evenly, the chart highlights nothing, and the
API returns `attention_is_concentrated: false`. See `docs/LIMITATIONS.md` for why it is flat.

---

## 7. Serving

`HATFRepository` loads the processed dataset, the checkpoint and the JSON artifacts exactly once at
FastAPI startup and holds them on `app.state`. Route handlers stay thin: validate, delegate, shape.

The cohort table is read from the parquet cache when present and computed live otherwise — the API is
never dead in the water, just slower. Startup failures (no model yet) leave the service up so
`/health` can explain what is missing instead of the process dying with a stack trace.

The **Next.js dashboard** is a pure API client. Pages are React Server Components that fetch on the
server, so the browser receives rendered HTML with no loading spinners; interactive state (selected
week, filters) lives in the URL, which makes every view shareable and makes back/forward work.

The **Streamlit dashboard** is kept as a zero-Node fallback. It talks to the API when reachable and
falls back to loading the model in-process otherwise, displaying which mode it is in.
