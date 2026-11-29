<div align="center">

# HATF LMS Early Warning POC

**Turning an accepted research paper into a working AI product that helps educators reach students before they disappear.**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Next.js](https://img.shields.io/badge/Next.js-15-000000?logo=nextdotjs&logoColor=white)](https://nextjs.org/)
[![CI](https://github.com/Iammilansoni/hatf-lms-early-warning-poc/actions/workflows/ci.yml/badge.svg)](https://github.com/Iammilansoni/hatf-lms-early-warning-poc/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/live_demo-vercel-000000?logo=vercel&logoColor=white)](https://hatf-lms-early-warning-poc.vercel.app/)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

</div>

---

> ### New to this project? Two places to start
>
> **[📖 docs/PLAIN_ENGLISH.md](docs/PLAIN_ENGLISH.md)** — the whole project explained with no
> jargon, including what every number means and ready-to-say answers to interview questions.
> 10 minutes, and you'll be able to explain this to someone else.
>
> **The `Start here` tab in the dashboard** — an 8-step walkthrough that teaches the concept using
> one real student, explaining each number where it appears.

---

## The 30-second version

Roughly one in three students who enrol in an online course never finish it. By the time an
institution notices, it is usually too late to help.

I co-authored a research paper on predicting that risk early, from the engagement data a Learning
Management System already collects. **This repository is the product I built from it** - a working
end-to-end system that an academic advisor could actually open on a Monday morning:

| |
|---|
| **Predicts dropout risk from week 2** of an 8-week course - ROC-AUC **0.789** at week 2, rising to **0.876** by week 8 |
| **Explains every score** - which behaviours moved the number, in real units next to the cohort average, with two safeguards that stop the explanation contradicting itself |
| **Says when it doesn't know** - Monte Carlo Dropout uncertainty escalates **28%** of predictions for human review instead of guessing |
| **Measures its own bias** - fairness across gender, age group and academic background, published including the parts that did not work |
| **Cannot cheat** - causal convolutions and a leakage-controlled feature pipeline make future weeks physically unreachable, proved by tests |
| **Checks its own homework** - eleven models trained under identical conditions, and the comparison published even though HATF does not come out on top |

> **Author:** Milan Soni &nbsp;&middot;&nbsp; **Data:** 100% synthetic &nbsp;&middot;&nbsp; **Status:** portfolio proof of concept, not production software

---

## Contents

- [Research connection](#research-connection)
- [The problem](#the-problem)
- [What this system does](#what-this-system-does)
- [Architecture](#architecture)
- [Quickstart](#quickstart)
- [Two-minute demo](#two-minute-demo)
- [Results](#results)
- [Engineering decisions worth arguing about](#engineering-decisions-worth-arguing-about)
- [API](#api)
- [Project layout](#project-layout)
- [Tech stack](#tech-stack)
- [Testing](#testing)
- [Docker](#docker)
- [Responsible AI](#responsible-ai)
- [Limitations](#limitations)
- [Future work](#future-work)
- [Documentation](#documentation)
- [Citation](#citation)

---

## Research connection

This POC is based on the accepted research paper:

> **Hybrid Attention-Based Temporal Modeling for Early Dropout Prediction in Learning Management Systems**
> Pradeep Jha, Manju Mathur, Abhay Purohit, **Milan Soni**, Avadhi Singhal, Abhilash Joshi
> *Department of Computer Science & Engineering, Global Institute of Technology, Jaipur, India*
>
> Presented at the **8th Parul University International Conference on Engineering & Technology
> (PiCET-2026)**, 1–2 May 2026 — *"Innovations in Computing: Smart, Sustainable and Emerging
> Technologies"*. In press with **IET Conference Proceedings** (Scopus indexed). Paper ID
> `PU/PiCET26/COP/327`.

The paper introduces the **Hybrid Attention Temporal Framework (HATF)**: multi-scale temporal
convolution for short-term behavioural change, recurrent modelling for longer-range dependency,
temporal attention for interpretability, Bayesian-style uncertainty, and fairness-aware evaluation.
It is evaluated on three real LMS datasets totalling 7,935 students across 45 courses, reporting
F1 94.2% and AUC 96.1%.

**This POC also delivers one of the paper's own stated future-work items** - *"implementation as an
actual LMS platform or dashboard, which provides educators with instant notifications to support
students on time."*

**What this repository adds is the other half of the job.** A paper ends at a results table. A
product has to answer "why did you flag *this* student?", "how sure are you?", "is this fair across
groups?" and "what should I actually do on Monday?" - and it has to answer them through an API and
an interface that a non-ML educator can use.

> **On results.** The paper reports strong results on **real LMS datasets**. This POC runs on
> **synthetic data** and reports **its own, independently measured** numbers. The two are not
> comparable, and nothing here should be read as reproducing the paper's results.

---

## The problem

An early-warning system for education has an awkward shape that most tutorials skip:

1. **The prediction has to be early to matter.** A model that is 95% accurate in the final week is
   useless - the student has already gone. So performance must be reported *per week*, not pooled.
2. **Time flows one way.** Predicting week 3 with data from week 7 produces beautiful metrics and a
   worthless system. Leakage here is silent and easy.
3. **The costs are asymmetric.** Missing a struggling student is a real harm. An unnecessary
   check-in costs an advisor five minutes. Optimising plain accuracy gets this exactly backwards.
4. **Advisor time is finite.** A model that flags 60% of a cohort has not produced a signal, it has
   produced a spreadsheet nobody opens.
5. **A number without a reason is unusable - and unaccountable.** "This student is 78% likely to drop
   out" is not something a human can act on, argue with, or overrule.

Every design decision in this repository traces back to one of those five.

---

## What this system does

```
synthetic LMS logs --> causal feature pipeline --> HATF model --> FastAPI --> Next.js dashboard
    (500 students)       (25 weekly features)     (60k params)   (9 routes)      (4 pages)
                                                        |
                                        explanations . uncertainty . fairness
```

**1 - Generates realistic synthetic data.** 500 students over 8 weeks across seven behavioural
archetypes (steady, gradually disengaging, suddenly disengaging, early-struggle-then-recovery,
low-but-stable, assessment-driven risk, interaction-driven risk). Behaviour is simulated first;
the dropout label is *then* sampled from a latent propensity computed from that behaviour plus
substantial noise - so the task is learnable but never separable. No real student data is used.

**2 - Engineers leakage-free temporal features.** 15 raw weekly signals plus 10 derived ones
(week-over-week deltas, cumulative burden, observation flags), across the paper's four families -
activity, assessment, interaction and **timing** - every one computed from weeks `<= t`.

**3 - Trains one HATF model that serves every week.** Each student contributes one training example
per prediction week, truncated to what was knowable at that point. A single 59k-parameter checkpoint
answers "risk at week 2?" and "risk at week 8?" consistently - and trains in **22 seconds on a CPU**.

**3b - Measures itself against the alternatives.** `make baselines` retrains logistic regression,
random forest, SVM, CNN, LSTM, CNN-LSTM, Attention-CNN and a Transformer under identical conditions,
plus two HATF ablations, and publishes the table whichever way it falls.

**4 - Serves it over a REST API.** Nine endpoints, OpenAPI docs, no authentication, no cloud.

**5 - Presents it to an educator.** A Next.js dashboard with cohort triage, per-student explanations,
a fairness report and a model card. (A lightweight Streamlit dashboard ships too, for a zero-Node demo.)

---

## Architecture

```
weekly engagement sequence   (batch, weeks, features)
      |
      |  multi-scale CAUSAL 1-D convolutions, kernels {1, 3, 7}
      |  -> very short / short / medium-term behavioural change
      v
      |  unidirectional LSTM
      |  -> longer-range sequential dependency
      v
      |  multi-head attention over weeks (padding masked)
      |  -> which weeks this assessment rests on
      v
  context vector  (+ prediction-week & course embeddings)
      |
      |  MLP head, dropout kept ACTIVE at inference
      |  -> Monte Carlo Dropout posterior over the risk score
      v
  calibrated risk probability + uncertainty + attention map
```

Full walkthrough, including how each block maps to the paper: **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**

---

## Quickstart

**Prerequisites:** [uv](https://docs.astral.sh/uv/getting-started/installation/) and Node 18+.
Everything runs locally on CPU. No API keys, no cloud account, no database, no login.

```bash
git clone <your-fork-url> hatf-lms-early-warning-poc
cd hatf-lms-early-warning-poc

make install     # uv sync - creates .venv and installs everything
make pipeline    # data -> features -> train -> predict -> artifacts   (~90 seconds)
make api         # http://localhost:8000/docs

# in a second terminal
make web         # http://localhost:3000
```

<details>
<summary><b>Windows (PowerShell) - <code>make</code> isn't installed by default</b></summary>

```powershell
.\make.ps1 install
.\make.ps1 pipeline
.\make.ps1 api        # then, in a second terminal:
.\make.ps1 web
```
</details>

<details>
<summary><b>Without <code>uv</code></b></summary>

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.data.generate_synthetic     --config demo.yaml
python -m src.features.build_features     --config demo.yaml
python -m src.models.train                --config demo.yaml
python -m src.models.predict              --config demo.yaml
python -m scripts.generate_sample_outputs --config demo.yaml
uvicorn src.api.main:app --port 8000
```
</details>

### All commands

| Command | What it does |
|---|---|
| `make install` | Create the venv and install dependencies |
| `make data` | Generate the synthetic LMS dataset |
| `make features` | Build leakage-free temporal features |
| `make train` | Train HATF, write metrics + fairness artifacts |
| `make predict` | Precompute cohort predictions (dashboard opens instantly) |
| `make artifacts` | Write the sample explanation and attention plot |
| `make pipeline` | All of the above, in order |
| `make api` | Start the REST API on `:8000` |
| `make web` | Start the Next.js dashboard on `:3000` |
| `make dashboard` | Start the Streamlit dashboard on `:8501` instead |
| `make demo` | Build everything, then start the API and dashboard |
| `make test` | Run the test suite |
| `make baselines` | Reproduce the paper's Table 2 comparison (trains 8 models) |
| `make ablation` | Measure the fairness regulariser's effect (trains twice) |
| `make full` | Run the full 1200-student / 12-week profile |
| `make clean` | Remove generated data |

---

## Two-minute demo

Full script with talking points: **[docs/DEMO.md](docs/DEMO.md)**

1. **Cohort overview** (`localhost:3000`) - 500 students, risk distribution, who to look at this week.
   Drag the week selector to watch the whole cohort re-score using only weeks `1..t`.
2. **`student_high_risk_003`** - risk **16% at week 2 to 80% at week 8**. The trajectory catches a
   sudden disengagement as it happens, and at week 5 the model is genuinely torn and says so.
3. **`student_medium_risk_001`** - sits around **51% to 54%** the whole way. Not everything is a
   crisis, and this student was in fact retained.
4. **`student_low_risk_002`** - **11% to 7%**, no concerns, no action recommended.
5. **Fairness & Uncertainty** - week-by-week performance, parity gaps per group next to the *actual*
   dropout rates, and a calibration chart showing whether confidence tracks accuracy.
6. **`localhost:8000/docs`** - the same data as a REST API. `POST /predict` on a student id.

Stable demo student ids: `student_high_risk_001..003`, `student_medium_risk_001..003`,
`student_low_risk_001..003`. All nine are **held-out test students** - the demo never shows the
model its own training data.

---

## Results

All numbers below are measured on **held-out test students** with the demo profile (500 students x
8 weeks, seed 42) and regenerated by `make pipeline`. Live copies: [`artifacts/metrics/`](artifacts/metrics/).

### Overall (pooled across prediction weeks 2-8)

| Metric | Value | 95% CI |
|---|---|---|
| ROC-AUC | **0.845** | 0.751 - 0.924 |
| F1 | **0.693** | 0.569 - 0.794 |
| Precision | 0.602 | - |
| Recall | **0.816** | - |
| Accuracy | 0.753 | - |
| Operating threshold | 0.26 | F2-optimal on validation, capped at 40% flag rate |

Confidence intervals come from a percentile bootstrap resampled **at the student level** - a student
contributes one row per week and those rows share a label, so resampling rows would report intervals
that are far too narrow. The intervals are wide because the test split is 83 students. That is a real
property of this POC, not something to round away.

### How early does it work?

This is the number that actually matters for an early-warning system.

| Prediction week | ROC-AUC | F1 | Precision | Recall |
|---|---|---|---|---|
| **Week 2** | **0.789** | 0.639 | 0.523 | 0.821 |
| Week 3 | 0.804 | 0.627 | 0.538 | 0.750 |
| Week 4 | 0.831 | 0.687 | 0.590 | 0.821 |
| Week 5 | 0.847 | 0.696 | 0.585 | 0.857 |
| Week 6 | 0.862 | 0.719 | 0.639 | 0.821 |
| Week 7 | 0.875 | 0.730 | 0.657 | 0.821 |
| Week 8 | 0.876 | 0.767 | 0.719 | 0.821 |

Each row uses **only weeks 1..t**. Performance rises with the course, which is what an honest
early-warning curve looks like: useful early, better later.

<sub>For context, the synthetic label is sampled from a noisy latent propensity whose Bayes-optimal
ceiling is about 0.91 ROC-AUC. The model is close to that ceiling - the remaining error is
irreducible by construction, not a modelling failure.</sub>

### Uncertainty

| | |
|---|---|
| Mean confidence | 90.3% |
| Mean uncertainty (MC-dropout std) | +/- 0.049 |
| Expected Calibration Error | **0.038** |
| Predictions escalated for human review | **28.4%** |

Raw sigmoid outputs from a class-weighted model are rankings, not probabilities. A Platt scaler
fitted on validation (slope 0.891, intercept -0.256) puts them back on a scale where 0.30 means
roughly a 30% chance - monotonic, so ROC-AUC is untouched.

### How does it compare? (the uncomfortable result)

`make baselines` trains eleven models under identical conditions - same splits, same seed, same
class weighting, same validation-fitted calibration and threshold - and ranks them. On the demo
cohort:

| Model | ROC-AUC | F1 | Parameters |
|---|---|---|---|
| Transformer | **0.875** | 0.736 | 40,449 |
| CNN | 0.870 | 0.724 | 8,321 |
| LSTM | 0.869 | **0.742** | 28,097 |
| Attention-CNN | 0.866 | 0.735 | 20,081 |
| CNN-LSTM | 0.863 | 0.739 | 38,529 |
| HATF (fixed windows) | 0.857 | 0.707 | 59,873 |
| Random Forest | 0.854 | 0.688 | - |
| Logistic Regression | 0.853 | 0.729 | - |
| SVM | 0.845 | 0.714 | - |
| **HATF (proposed)** | 0.845 | 0.693 | 59,951 |

**HATF finishes last on this cohort.** That is reported rather than buried, because a baseline table
you only publish when you win is not a baseline table.

Three things are true at once:

- **The whole table sits inside the noise.** Best-to-worst spread is 0.030 AUC; the 95% bootstrap
  interval on any *single* model here is about ±0.05. Eighty-two test students cannot rank eleven
  architectures, and reading the ordering as a result would be overclaiming in the other direction.
- **Capacity is mismatched to the data.** 59,951 parameters against 320 training students, while a
  CNN gets within 0.03 AUC on 8,321. Entirely expected.
- **The synthetic task is nearly linear.** Logistic regression reaches 0.853 against a Bayes ceiling
  of ~0.91. The generator builds its label from a weighted sum of window averages, so there is
  little non-linear temporal structure for a deep model to exploit. The paper's result rests on
  **7,935 real students** - 25x this cohort, with behaviour that is genuinely non-linear.

Running the same comparison on the **full profile** (1,200 students, 774 for training) moves HATF
from last place to **6th of 11** - consistent with the capacity explanation - but it still does not
lead; the Transformer wins at both scales. The most interesting number is that **adaptive time
windows flip sign with scale**: −0.010 AUC at week 2 on the demo cohort, **+0.010 at week 2** on the
full one. They cost accuracy when data is scarce and start paying for themselves as it grows,
exactly where a learned window is supposed to help. Full tables:
[docs/LIMITATIONS.md](docs/LIMITATIONS.md#does-more-data-fix-it-partly).

**HATF still ships as the default**, and the reason is a product one rather than a metric one: at
statistically indistinguishable accuracy it is the only model here that also produces per-week
attention, adaptive-window usage and MC-dropout uncertainty - the things the explanation layer, the
review-escalation rule and the dashboard are all built on. A CNN that scores 0.03 higher and
explains nothing would be the worse choice for this product.

### Fairness

Measured at the final course week so each student is counted once.

All three of the paper's criteria are measured, on both scales it uses (differences, where 0.0 is
perfect, and ratios, where 1.0 is perfect).

| Attribute | Parity difference | Equalised-odds difference | Equalised-odds ratio | Reliable groups |
|---|---|---|---|---|
| `academic_background` | 0.200 | 0.333 | 0.000 | 4 / 4 |
| `gender` | 0.042 | 0.135 | 0.403 | 2 / 4 |
| `age_group` | 0.112 | 0.024 | 0.857 | 2 / 4 |

**Individual fairness** — the paper's third criterion — is measured two ways:

- **Consistency 0.882.** Each student's score against their five nearest neighbours in *behaviour*
  space (demographics are deliberately excluded from the distance, so two students who behave alike
  but differ demographically are neighbours by construction).
- **Counterfactual invariance: exactly 0.000000.** Every sensitive attribute of every test student
  is rewritten to every possible value and the model re-run. The largest resulting change in any
  prediction is zero — which *verifies* that sensitive attributes are excluded from the inputs
  rather than trusting the config flag.

Groups below the minimum size are reported but flagged as statistically unreliable rather than
quietly trusted. Gaps are shown next to each group's **actual** dropout rate, because a flag-rate gap
that mirrors a real base-rate difference is a different situation from one that does not.

#### A negative result, reported as such

`make ablation` retrains with the fairness regulariser disabled and compares
([`artifacts/fairness/fairness_ablation.json`](artifacts/fairness/)):

| | lambda = 0 | lambda = 0.15 (shipped) |
|---|---|---|
| ROC-AUC | 0.9158 | 0.9160 |
| F1 | 0.7578 | 0.7606 |
| Worst parity gap | 0.1333 | **0.1333** |
| Worst equalised-odds gap | 0.2083 | **0.2083** |

**The in-batch demographic-parity penalty changed the held-out fairness gaps by exactly zero** - to
four decimal places, on every attribute. It cost nothing in accuracy either, which makes it a
free no-op rather than a trade-off. Two plausible reasons: sensitive attributes are not model
inputs, so the penalty can only act through correlated behaviour; and with 83 test students the
group rates are coarse enough that a small change cannot register.

The mechanism is implemented, exercised and measured - and it did not work at this scale. Publishing
that is the point.

---

## Engineering decisions worth arguing about

These are the choices a reviewer should push on. Each one is a trade-off, not a default.

<details open>
<summary><b>1 - Causal convolutions, not <code>padding="same"</code></b></summary>

Every convolution is left-padded by `k-1`, so position `t` convolves only weeks `<= t`. A same-padded
kernel of width 7 would let week `t+3` bleed into week `t` - which would silently inflate exactly the
early-week metric this system exists to report. `tests/test_model.py` overwrites every future week
with noise x50 and asserts the output is bit-identical.
</details>

<details>
<summary><b>2 - One model for every week, not one model per week</b></summary>

Each student contributes one training example per prediction week, truncated accordingly. A model
per week would fit each horizon slightly better but would mean 7 checkpoints, 7 thresholds and
7 calibrations to keep in sync - and inconsistent scores as a student crosses a week boundary. A
learned **prediction-week embedding** lets the single model calibrate per horizon; adding it lifted
week-2 ROC-AUC from 0.744 to 0.877.
</details>

<details>
<summary><b>3 - The threshold optimises F2, subject to an advisor-capacity cap</b></summary>

Missing a struggling student is a worse error than an unnecessary email, so F2 weights recall twice
as heavily as precision. But unconstrained F2 happily flagged **59%** of the cohort. The threshold is
therefore F2-optimal *subject to flagging at most 40%* - a product constraint, stated in the open
rather than buried in a footnote. The search is also smoothed across neighbouring thresholds, because
the raw argmax on a few hundred students latches onto one lucky grid point.
</details>

<details>
<summary><b>4 - Sensitive attributes are excluded from model inputs - and that is not enough</b></summary>

The architecture supports embedding gender, age group and academic background; the shipped config
feeds only `course_id`. But fairness-through-unawareness is not fairness: correlated behaviour still
carries the signal, which is why the gaps above are non-zero despite the model never seeing the
attributes. That is the argument for measuring and publishing rather than assuming. Flip
`model.include_sensitive_in_model` to test the alternative.
</details>

<details>
<summary><b>5 - Probabilities are calibrated, because a human reads them</b></summary>

Class weighting is necessary (dropout is the minority class) and it inflates the probability scale.
For a model whose output is shown to an educator and acted on, "0.60" has to mean 60%. Platt scaling
on validation fixes the scale without touching the ranking. It also makes the risk *bands* meaningful
- they are derived from the operating threshold rather than hard-coded at 0.35/0.60.
</details>

<details>
<summary><b>6 - Explanations use occlusion, and are stopped from contradicting themselves</b></summary>

Attention says *when*, not *what*. To get *what*, each feature is replaced with the cohort average
across the observed weeks and the model is re-run - one batched forward pass for all 23 features.
This asks the model rather than describing the data. It is a **sensitivity** measure, not a causal
attribution, and the API says so in the payload it returns.

Occlusion alone was not enough. It says the model is *sensitive* to a feature, not that the
student's value on it is bad, and ranking on it produced lines like *"late submissions is below the
cohort average, and this contributes to risk"*. A signal is now shown as raising risk only when the
model's sensitivity **and** the student's deviation from the cohort agree -
`test_indicators_never_contradict_themselves` enforces it.
</details>

<details>
<summary><b>7 - Attention came out flat, and the system says so instead of faking it</b></summary>

The headline interpretability claim was going to be "which weeks the model attended to". Measured
across 120 students, the mean attention spread is **0.017** against a uniform weight of 0.125 - it
is essentially flat. Diagnosis: the model reaches its validation optimum by epoch 2, leaving the
attention projections near their initialisation (query/key norms 5.74/5.76 against about 6.4 at
init), and more fundamentally the synthetic label is a weighted sum of *window averages*, so no week
is genuinely pivotal. Stronger regularisation did not move the early-stopping epoch or sharpen
attention.

Rather than highlight the top three bars of a flat distribution, the system detects the condition:
the narrative says the model draws on the history evenly, the chart highlights nothing, and the API
returns `attention_is_concentrated: false`. Occlusion importance carries the explanation instead.
This is written up in [docs/LIMITATIONS.md](docs/LIMITATIONS.md) - a claim that did not survive
contact with the measurement.
</details>

<details>
<summary><b>8 - The demo students are selected, not constructed</b></summary>

Hand-tuning a "high risk" student and hoping the model agrees does not work - I tried, and the bands
kept drifting. Instead the generator produces an ordinary cohort, then picks students whose simulated
risk lands cleanly in each band and renames them. They are forced into the **test split**, so every
number in the demo is genuine held-out model output.
</details>

---

## API

Interactive docs at **`http://localhost:8000/docs`**.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Service health, model availability, thresholds, bands |
| `GET` | `/model-card` | Architecture, intended use, limitations, fairness & uncertainty summary |
| `POST` | `/predict` | Risk for one student at one week |
| `POST` | `/batch_predict` | Risk for many students at one week |
| `GET` | `/students` | List available student ids |
| `GET` | `/students/{id}/risk` | Week-by-week risk trajectory |
| `GET` | `/students/{id}/explanation?week=` | Attention, behavioural indicators, actions |
| `GET` | `/cohort?week=` | Cohort risk table (dashboard support) |
| `GET` | `/metrics` | Overall, week-wise, uncertainty and training metrics |
| `GET` | `/fairness-report` | Fairness metrics across all sensitive attributes |

```bash
curl -s -X POST localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"student_id": "student_high_risk_003", "week": 5}'
```

Real response - this student is mid-transition at week 5, and the system says so rather than
committing to a number it cannot support:

```jsonc
{
  "student_id": "student_high_risk_003",
  "week": 5,
  "risk_probability": 0.4931,        // calibrated, averaged over 30 MC passes
  "risk_level": "medium",
  "confidence_score": 0.7576,
  "uncertainty_std": 0.1212,
  "uncertainty_level": "high",
  "prediction_interval_lower": 0.2782,
  "prediction_interval_upper": 0.7114,
  "requires_human_review": true,
  "review_reason": "high model uncertainty across stochastic passes",
  "responsible_ai_note": "This is a decision-support signal, not a judgement about the student. ..."
}
```

That is the system working as designed: this student's engagement collapses partway through, and at
week 5 the model is genuinely torn - a 28-71% interval. It escalates rather than guessing. By week 8
the same student sits at 80% with high confidence.

The explanation endpoint returns the same score with its reasoning - top attention weeks, behavioural
indicators in real units against the cohort average, a plain-English paragraph, and recommended
advisor actions. A full sample lives at
[`artifacts/explanations/sample_explanation.json`](artifacts/explanations/).

---

## Project layout

```
hatf-lms-early-warning-poc/
+- config/                    base.yaml (full) . demo.yaml (fast, extends base)
+- src/
|  +- data/                   synthetic generator + the domain schema in code
|  +- features/               causal feature pipeline . sequence truncation & masking
|  +- models/                 hatf.py . train.py . predict.py . uncertainty.py
|  |                          calibration.py . fairness.py . explain.py . metrics.py
|  +- api/                    FastAPI app . routes . pydantic schemas . repository
|  +- dashboard/              Streamlit dashboard (zero-Node fallback)
+- frontend/                  Next.js 15 dashboard - the primary interface
|  +- src/app/                cohort . students/[id] . fairness . research
+- scripts/                   demo.sh . sample outputs . fairness ablation
+- tests/                     110 tests across data, features, model, fairness, API
+- docs/                      architecture . data dictionary . demo . ethics . limitations
+- artifacts/                 measured metrics, fairness report, sample explanation, plot
```

Small artifacts (metrics, fairness report, sample explanation, attention plot, the 240 KB
checkpoint) are **committed on purpose**, so anyone browsing this repository on GitHub can read the
real numbers without running anything.

---

## Tech stack

| Layer | Choice | Why |
|---|---|---|
| Model | **PyTorch** (CPU) | 60k parameters, trains in 22 s - no GPU, no wait |
| Data | pandas . NumPy . scikit-learn . PyArrow | Standard, boring, correct |
| Config | **PyYAML + pydantic** | Typed config with an `extends` merge; profiles differ by data, never by code |
| API | **FastAPI + Uvicorn** | pydantic schemas generate the OpenAPI docs for free |
| Dashboard | **Next.js 15 . React 19 . TypeScript . Tailwind 4 . Recharts** | Server components fetch on the server; state lives in the URL so views are shareable |
| Fallback UI | **Streamlit** | A working demo with no Node toolchain at all |
| Tests | pytest . httpx | 110 tests against the real model, not mocks |
| Packaging | **uv** . Docker . Makefile . `make.ps1` | One command on macOS, Linux and Windows |

---

## Testing

```bash
make test        # or: uv run pytest -q
```

110 tests, all passing. The ones that matter:

| Test | What it proves |
|---|---|
| `test_truncating_the_input_does_not_change_past_features` | Features at week `t` are **bit-identical** whether computed from the full history or a copy truncated at `t`. Any non-causal transform anywhere in the pipeline breaks it. |
| `test_future_weeks_cannot_influence_an_earlier_prediction` | Overwrites every masked week with noise x50; the model output must not move. |
| `test_causal_convolution_never_looks_forward` | Perturbing week `t` leaves conv outputs at weeks `< t` untouched. |
| `test_indicators_never_contradict_themselves` | No signal is ever shown as raising risk while the student is on the *better* side of the cohort. |
| `test_attention_claims_match_the_actual_distribution` | The narrative never names a "most important week" when attention is flat. |
| `test_window_gates_adapt_to_the_input` | Adaptive time windows genuinely vary per student and per week, rather than collapsing to a fixed mix. |
| `test_window_gates_stay_causal` | The window gate cannot see future weeks either. |
| `test_shipped_model_is_counterfactually_invariant` | Rewriting any student's demographics changes their score by exactly zero. |
| `test_problem_is_not_trivially_separable` | The synthetic task has real signal *and* real overlap. |
| `test_demo_students_are_selected_into_their_bands` | The named demo students really sit where their names claim. |
| `test_explanation_language_stays_supportive` | Wording is a product requirement, so it has a test. |
| `test_threshold_tuning_respects_the_capacity_constraint` | The advisor-capacity cap actually binds. |

Several of these were written *because* something went wrong: the explanation was producing
"late submissions is below the cohort average, and this contributes to risk", and the attention
narrative was naming favourite weeks out of a flat distribution. Both are now impossible.

---

## Docker

```bash
docker compose up --build      # API :8000 . dashboard :3000
```

The API image runs the entire pipeline at build time, so the stack comes up with a trained model and
cached predictions already in place. Add `--profile streamlit` to bring up the Python dashboard on
`:8501` as well. The PyTorch CPU wheel is installed from the dedicated index, which keeps the image
roughly 2 GB smaller than the default CUDA build.

---

## Responsible AI

This is a **decision-support tool. It does not replace human judgement.** A risk flag indicates a
student who may benefit from timely support and should be reviewed by an educator or advisor.

That framing is enforced in the system, not just written in a policy document:

- **No automated action exists.** There is no endpoint that does anything to a student.
- **Uncertainty is surfaced, not hidden.** Over a quarter of predictions come back saying "a human should
  look at this" - with the reason.
- **Language is supportive by contract.** "May benefit from support", never "will fail". A test
  asserts the forbidden vocabulary never appears in generated explanations.
- **Every score is interrogable.** An advisor can see which behaviours produced it, in units they can
  independently check against the LMS.
- **Explanations cannot contradict themselves**, and the system refuses to name an important week
  when attention is flat.
- **Bias is measured and published**, including a fairness intervention that demonstrably did not work.
- **No real student data.** Everything is synthetic, and the generator contains no PII by construction.

Full treatment: **[docs/ETHICS.md](docs/ETHICS.md)**

---

## Limitations

Stated plainly, because a POC that oversells itself is worse than one that doesn't exist.

- **Synthetic data may not reflect real student behaviour.** The generator encodes my assumptions
  about what disengagement looks like; a real cohort will disagree in ways I cannot anticipate.
- **Not validated for production.** No external validation, no real-world deployment, no evidence
  that acting on these flags helps anyone.
- **Predictions are probabilistic**, never statements about a person.
- **The test split is 83 students.** Confidence intervals are wide and single-run point estimates
  move by several points between splits. Treat the intervals as the result, not the point estimate.
- **Attention is effectively uniform on this data** and is reported as such rather than dressed up.
- **Some development decisions were informed by inspecting test metrics** (the week-embedding change
  in particular). That is mild optimistic bias, and it is disclosed rather than papered over.
- **Fairness is measured, not solved.** Several groups are below the reliability threshold, and the
  fairness regulariser had no measurable effect.
- **Sparse engagement data reduces reliability** - short, self-paced or non-traditional courses will
  behave differently from the weekly rhythm assumed here.
- **Human judgement is required before any academic action.** Always.

Full list with reasoning: **[docs/LIMITATIONS.md](docs/LIMITATIONS.md)**

---

## Future work

Real LMS integration (Moodle / Canvas) under institutional governance . multimodal signals such as
forum text . federated learning so data never leaves campus . intervention tracking, to find out
whether the outreach actually helped . longitudinal evaluation across cohorts.

Longer term, the same temporal-risk framing could extend to other sequential human-behaviour domains
- employee attrition, healthcare adherence, customer churn. That is future research, deliberately
**not** built here: this POC stays in education, where the paper is.

---

## Documentation

| Document | Contents |
|---|---|
| **[docs/PLAIN_ENGLISH.md](docs/PLAIN_ENGLISH.md)** | **Start here.** The whole project with no jargon — what every number means, how it all connects, and interview answers |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | System and model architecture, data flow, leakage controls |
| [docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md) | Every column, every derived feature, how the simulation works |
| [docs/DEMO.md](docs/DEMO.md) | The two-minute walkthrough, with talking points |
| [docs/ETHICS.md](docs/ETHICS.md) | Responsible AI considerations and how they are enforced |
| [docs/LIMITATIONS.md](docs/LIMITATIONS.md) | Honest limitations, including methodological ones |
| [docs/RESEARCH_CONNECTION.md](docs/RESEARCH_CONNECTION.md) | How each part of the POC maps to the paper |

---

## Citation

```bibtex
@article{jha_hatf_lms,
  title       = {Hybrid Attention-Based Temporal Modeling for Early Dropout Prediction
                 in Learning Management Systems},
  author      = {Jha, Pradeep and Mathur, Manju and Purohit, Abhay and
                 Soni, Milan and Singhal, Avadhi and Joshi, Abhilash},
  institution = {Department of CSE, Global Institute of Technology, Jaipur, Rajasthan, India},
  note        = {Accepted; in press}
}
```

---

## License

[MIT](LICENSE) (c) 2026 Milan Soni

---

<div align="center">
<sub>

**This repository is a portfolio proof of concept.** It uses synthetic data and is not intended for
production deployment without further validation, institutional governance review, and evidence that
acting on its predictions actually helps students.

</sub>
</div>
