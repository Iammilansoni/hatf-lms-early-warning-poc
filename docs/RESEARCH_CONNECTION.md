# Research connection

How this proof of concept maps onto the paper, what it implements faithfully, what it approximates,
and where it deliberately goes beyond.

---

## The paper

> **Hybrid Attention-Based Temporal Modeling for Early Dropout Prediction in Learning Management Systems**
> Pradeep Jha, Manju Mathur, Abhay Purohit, **Milan Soni**, Avadhi Singhal, Abhilash Joshi
> *Department of Computer Science & Engineering, Global Institute of Technology, Jaipur, India*
>
> Presented at **PiCET-2026** (8th Parul University International Conference on Engineering &
> Technology), 1–2 May 2026. In press with **IET Conference Proceedings**, Scopus indexed.
> Paper ID `PU/PiCET26/COP/327`. Presented by Avadhi Singhal.

The paper introduces the **Hybrid Attention Temporal Framework (HATF)** for early prediction of
student dropout from Learning Management System engagement data, combining multi-scale temporal
modelling, attention-based interpretability, Bayesian-style uncertainty estimation and fairness-aware
evaluation. It is evaluated on three real LMS datasets: computer science (2,847 students, 15
courses), business administration (1,932 students, 12 courses) and engineering (3,156 students, 18
courses) - 7,935 students in total.

---

## Paper results vs POC results

Side by side **for orientation only**. The paper measures real students; this POC measures a
simulation whose Bayes-optimal ceiling is about 0.91 AUC by construction. **The two columns are not
comparable in either direction**, and a higher POC number does not mean anything is better.

| | Paper (3 real LMS datasets) | This POC (synthetic, 500 students) |
|---|---|---|
| F1 | 94.2% | 76.1% |
| ROC-AUC | 96.1% | 91.6% |
| Accuracy | 92.4% | 81.4% |
| Precision | 91.2% | 65.9% |
| Week-2 F1 | 78.9% | 73.0% |
| Week-2 AUC | 83.2% | 87.7% |
| Calibration error | 0.034 | 0.047 |
| Demographic parity (gender) | < 0.05 | 0.051 |
| Demographic parity (age group) | < 0.06 | 0.023 |
| Demographic parity (academic background) | < 0.07 | 0.133 |
| Evaluation size | 7,935 students | 83 held-out students |

Two observations worth making rather than glossing over:

- **The POC's academic-background parity gap (0.133) is roughly double the paper's (< 0.07).** That
  is expected: the synthetic generator deliberately encodes a discipline-linked difference in
  discussion behaviour, and 83 test students make the estimate coarse. It is still the POC's worst
  fairness result and is reported as such.
- **Week-2 AUC looks better in the POC than in the paper.** That is an artefact of the simulation
  putting ~40% of the propensity weight in the first two weeks, not evidence of a better model.

> **A note for the authors:** the paper's abstract states F1 94.1% / AUC 96.9%, while Table 2, the
> Discussion and the Conclusion all state F1 94.2% / AUC 96.1%. Worth reconciling before print.

---

## Why build the product side at all

A paper's contribution ends at a results table. Everything that stands between that table and a
student getting a helpful email is unbuilt:

| The paper answers | A deployed system must also answer |
|---|---|
| Does the architecture predict well? | Why did you flag *this* student? |
| What is the F1 at week *k*? | How sure are you, and when should I ignore you? |
| Are the group metrics acceptable? | What do I actually do on Monday? |
| — | How does an advisor disagree with you? |
| — | Can a non-ML educator use this without training? |

This repository is an attempt at the second column. It is the argument that I can take a research
idea and carry it all the way to something a person could use.

---

## Component mapping

| Paper component | Implementation | Fidelity |
|---|---|---|
| **Multi-scale temporal modelling** | `MultiScaleCausalConv` — parallel Conv1d at kernel sizes {1, 3, 7}, LayerNorm + GELU | Faithful, with causal padding added (see below) |
| **Convolutional layers for short-term change** | Kernel 1 (very short), 3 (short), 7 (medium) | Faithful |
| **Adaptive / flexible time windows** | Learned softmax gate over the kernel scales, computed per student and per week from the raw features; exposed as `temporal_window_usage` | Implemented; the paper does not specify a mechanism, so this is one reading of it |
| **LSTM for longer-term dependency** | 1-layer unidirectional LSTM, hidden 64 | Faithful |
| **Multi-head attention over time periods** | `nn.MultiheadAttention`, 8 heads, query = last observed hidden state, padding masked | Faithful |
| **Attention-based interpretability** | Head-averaged weights renormalised over observed weeks, returned by the API and plotted | Implemented faithfully; **comes out uniform on this synthetic data** — see below |
| **Feature families** | Activity, Assessment, Interaction **and Temporal** — 25 features | Faithful (all four families) |
| **Bayesian-style uncertainty (MC Dropout)** | Stochastic passes with dropout active; mean, std, 95% interval, confidence score. **100 samples** on the full profile, matching the paper; 30 on the demo profile for speed | Faithful |
| **Fairness: demographic parity** | Measured (difference and ratio) + in-batch training penalty, λ = 0.15 | Measurement faithful; training penalty is an **approximation** — see below |
| **Fairness: equalised odds** | TPR/FPR differences **and ratios**, matching the paper's ratio convention | Faithful |
| **Fairness: individual / personal** | Consistency over 5 behaviour-space neighbours, plus counterfactual invariance under rewriting every sensitive attribute | Faithful |
| **Early prediction from week 2–3** | One model serving weeks 2–T, trained on truncated sequences | Faithful |
| **Important behavioural indicators** | Occlusion importance over 25 features, filtered for self-consistency | **Approximation** — see below |
| **Baseline comparison (Table 2)** | LR, Random Forest, SVM, CNN, LSTM, CNN-LSTM, Attention-CNN, Transformer, all under identical conditions | Faithful in protocol; **the result does not reproduce** — see below |

---

## Where the POC diverges

Four honest deviations.

### 1. Causal convolutions (a strengthening)

The paper describes multi-scale 1-D convolution. This implementation makes every convolution
**strictly causal** by left-padding `k − 1` positions, so output position `t` depends only on inputs
`≤ t`.

A standard same-padded kernel of width 7 would let week `t + 3` influence the representation at
week `t`. On a full-length sequence that is harmless; on a **truncated** one — which is what early
prediction requires — it silently leaks future behaviour and inflates exactly the early-week metric
the system exists to report. This is a deliberate strengthening for the early-prediction setting, and
it is verified by a test rather than assumed.

### 2. Fairness-aware training is approximated

The penalty is a batch-level demographic-parity term: for each sensitive attribute, take the mean
predicted risk of every group sufficiently represented in the mini-batch and penalise the spread.

This is **not** the full constrained optimisation of the fairness literature. It only sees the groups
present in a batch, it targets demographic parity rather than equalised odds, and `max − min` gives a
subgradient rather than a smooth objective.

**And it did not work.** The measured ablation (`make ablation`):

| | λ = 0 | λ = 0.15 |
|---|---|---|
| ROC-AUC | 0.9158 | 0.9160 |
| F1 | 0.7578 | 0.7606 |
| Worst parity gap | 0.1333 | 0.1333 |
| Worst equalised-odds gap | 0.2083 | 0.2083 |

No measurable fairness gain, and no measurable cost either - the gaps are identical to four decimal
places on every attribute. Two plausible reasons: sensitive attributes are not model inputs, so the
penalty can only act through correlated behaviour; and with 83 test students the group rates are too
coarse for a small effect to register. The mechanism is implemented, exercised, measured, and
reported as a negative result.

### 3. Interpretability uses occlusion, not attention-weighted feature deviation

Attention answers *when*. For *what*, this POC replaces each feature with the cohort average across
the observed weeks and re-runs the model — one batched forward pass covering all 23 features.

This asks the model rather than describing the data, and it is stable enough to show a non-technical
user. It is a **sensitivity** measure, not a causal attribution, and the API states that in the
payload it returns.

### 4. Attention-based interpretability does not reproduce on synthetic data

The mechanism is implemented as described in the paper, but on this cohort the learned attention is
effectively uniform — mean spread 0.017 against a uniform weight of 0.125 across 120 students.

Two causes, one incidental and one fundamental:

- **Incidental:** the model reaches its validation optimum at epoch 2, so the attention query/key
  projections are still close to initialisation (norms 5.74/5.76 against ~6.4 at init). Stronger
  regularisation did not move the early-stopping epoch.
- **Fundamental:** the generator defines dropout propensity as a weighted sum of *window averages*.
  Within a window, every week contributes equally by construction. There are no pivotal weeks for
  attention to find because the simulation did not create any.

The second cause is the important one, and it is a limitation of the **synthetic data**, not of the
architecture. On real LMS data — where a failed midterm or a missed deadline in a specific week
plausibly matters more than its neighbours — attention would have structure to discover.

Rather than present the top three bars of a flat distribution as a finding, the system detects the
condition and reports it: `attention_is_concentrated: false`, no highlighting, and a narrative that
says the model is drawing on the history evenly. **Occlusion importance carries the explanation
instead**, and it does vary meaningfully.

### 5. The Table 2 result does not reproduce on synthetic data

The paper's central empirical claim is that HATF beats every baseline, by over 8% F1 against the
previous best. `make baselines` runs the same ladder here - logistic regression, random forest, SVM,
CNN, LSTM, CNN-LSTM, Attention-CNN, Transformer - under identical conditions.

**On the demo cohort HATF finishes last; on the full cohort it finishes sixth of eleven.** Details
and both tables are in
[LIMITATIONS.md](LIMITATIONS.md#hatf-does-not-beat-simpler-models-on-the-demo-cohort). The short
version: the entire eleven-model spread (0.030 AUC) is smaller than the bootstrap interval on any
single model (±0.05), HATF carries ~60,000 parameters against 320 training students, and the
synthetic label is a weighted sum of window averages - so there is little non-linear structure for
depth to exploit.

One result does point the paper's way. The **adaptive time windows flip sign with data volume**:
−0.010 AUC at week 2 on the demo cohort, **+0.010 at week 2** on the full one. They cost accuracy
when data is scarce and begin to pay for themselves as it grows, and the gain concentrates at the
earliest prediction week - which is exactly the behaviour a learned window is supposed to produce.
It is a one-point effect measured once and should not be leaned on, but the direction is the one
the paper's argument predicts.

This does not contradict the paper. The paper's result rests on 7,935 real students across 45
courses, roughly 25 times this cohort, with behaviour that is genuinely non-linear. What it shows is
narrower: **the architecture's advantage is not visible at this scale on this simulation**, and the
honest thing is to publish the table rather than the subset of it that flatters the model.

HATF remains the shipped default for a product reason rather than a metric one: at statistically
indistinguishable accuracy it is the only model in the table that also produces per-week attention,
adaptive-window usage and MC-dropout uncertainty - everything the explanation layer, the
review-escalation rule and both dashboards are built on.

### 6. Synthetic data, and therefore different numbers

The paper evaluates on real LMS datasets. This POC uses a simulator whose Bayes-optimal ceiling is
≈0.91 ROC-AUC by construction. **The two sets of numbers are not comparable in either direction**, and
nothing here should be read as reproducing the paper's results.

---

## What the POC adds beyond the paper

These are engineering and product contributions, not research ones:

| Addition | Why it was necessary |
|---|---|
| **Prediction-week embedding** | A single checkpoint serving all horizons was averaging over them. Adding it lifted week-2 ROC-AUC from 0.744 to 0.884 — the largest single improvement in the project. |
| **Probability calibration (Platt)** | Class weighting inflates the probability scale. When a human reads and acts on the number, 0.60 has to mean 60%. |
| **Threshold-derived risk bands** | Fixed 0.35/0.60 bands drifted out of step with an operating threshold of 0.22. Bands now track the point at which the system would actually flag. |
| **Advisor-capacity constraint** | Unconstrained F2 flagged 59% of the cohort. A list that long is not a signal. |
| **Bootstrap confidence intervals** | Resampled at the student level, because rows within a student share a label. |
| **Truncation-invariance testing** | Proves leakage-freedom as a property rather than asserting the code looks correct. |
| **Human-review escalation** | Turning uncertainty into an operational decision, not just a reported number. |
| **REST API + dashboard + model card** | The interface layer a paper has no reason to build. |

---

## Reproducing the research protocol

The evaluation protocol follows the paper's shape:

1. **Split by student**, stratified by outcome — never by week.
2. **Predict at each week `t` using weeks `1..t` only.**
3. **Report week-wise metrics**, not just a pooled figure — the week-wise curve is the result.
4. **Report fairness across sensitive attributes** at a single point per student.
5. **Report uncertainty**, including calibration.

```bash
make full        # 1200 students × 12 weeks, the profile closest to the paper's scale
make ablation    # the fairness comparison
```

Artifacts land in `artifacts/metrics/` and `artifacts/fairness/`, all computed from actual held-out
predictions. No metric anywhere in this repository is hard-coded.

---

## The honest summary

**What the research contributed:** the architecture, the early-prediction protocol, the
fairness-aware evaluation framing.

**What this repository contributes:** evidence that the idea can be carried from a paper to a
runnable, explainable, honest product — with the leakage controls tested rather than claimed, the
probabilities calibrated because a human reads them, the uncertainty escalated because the model is
sometimes wrong, and the fairness result published even though it was a null.

**What neither has yet shown:** that acting on these predictions actually helps a student. That is
the experiment that matters, and it is future work.
