# Limitations

An honest account of what this system cannot do and where its numbers should not be trusted.
Written on the assumption that a reader who finds a limitation I did not disclose will — correctly —
discount everything else.

---

## 1. The data is synthetic

**This is the limitation everything else inherits.**

The generator encodes *my* assumptions about what disengagement looks like: that logins decline, that
missed assignments accumulate, that some students withdraw socially before they withdraw
academically. A real cohort will disagree in ways I cannot anticipate.

Concretely, this means:

- The reported metrics say the model can learn **this simulation**. They say nothing about real
  student behaviour.
- The behavioural archetypes are plausible, not empirical. Real disengagement is messier, more
  varied, and driven by causes no LMS records — illness, money, caring responsibilities, a bad week.
- The relationship between behaviour and outcome is one I constructed. If real LMS signals relate to
  dropout differently, this architecture may still be right while these numbers are meaningless.

The paper reports results on real LMS datasets. **This POC's numbers are not those numbers and are
not comparable to them.**

---

## 2. Statistical limitations

### The test split is 83 students

Every headline number rests on 83 held-out students. The bootstrap confidence intervals make this
visible rather than hiding it:

| Metric | Point | 95% CI |
|---|---|---|
| ROC-AUC | 0.921 | 0.866 – 0.966 |
| F1 | 0.752 | 0.641 – 0.842 |
| Precision | 0.646 | 0.504 – 0.774 |
| Recall | 0.899 | 0.811 – 0.971 |

**Read the intervals, not the point estimates.** During development, changing only the random split
moved test ROC-AUC between 0.84 and 0.92. That is sampling noise, not model improvement.

Run `make full` (1200 students × 12 weeks) for tighter intervals — but the underlying limitation
stands, and a real evaluation would need thousands of students across multiple cohorts.

### The fairness numbers are the noisiest thing here

Group-level rates on 83 students are computed from tens of students per group, and two of four groups
in both `gender` and `age_group` fall below the reliability threshold entirely. The reported gaps
moved substantially between development runs. Treat them as "the machinery works and here is what it
found once", not as a stable characterisation of the model's fairness.

### Metrics vary by prediction week

Pooled figures average over weeks 2–8. Since performance rises with the course, the pooled number
flatters early-week performance and understates late-week performance. The week-wise table is the one
to read.

---

## 3. Methodological limitations

### Some development decisions were informed by test metrics

This is the one most projects do not disclose.

The prediction-week embedding was added after observing that week-2 performance on the **test** split
was poor. Threshold strategy was revised after seeing test precision/recall. Both changes are
defensible on their own terms — the embedding is a sound architectural argument, and F2-with-a-capacity-cap
is a product decision, not a metric-chasing one — but the decision to make them was influenced by
seeing test numbers.

That is mild optimistic bias in the reported figures. A clean protocol would have used a third
holdout, or made these calls on validation alone. **The disclosure is the mitigation.** Hyperparameter
values themselves (learning rate, dropout, capacity) were set from validation performance.

### Threshold and calibration are fitted on validation, then frozen

Correct in principle, but validation is 98 students. Both the operating threshold and the Platt
parameters carry real variance. The threshold search is smoothed across neighbouring values to reduce
latching onto one lucky grid point, which helps but does not eliminate the problem.

### Only one seed

Every reported number comes from seed 42. There is no seed-variance study. Given the split-to-split
movement noted above, a multi-seed evaluation would materially change how confidently these results
should be read.

### HATF does not beat simpler models on the demo cohort

This is the most uncomfortable result in the repository, and the one most worth reading.

`make baselines` trains eleven models under identical conditions — same splits, same seed, same
class weighting, same validation-fitted calibration and threshold — and ranks them. On the demo
profile (500 students, 82 held out):

| Model | ROC-AUC | F1 | Parameters |
|---|---|---|---|
| Transformer | 0.875 | 0.736 | 40,449 |
| CNN | 0.870 | 0.724 | 8,321 |
| LSTM | 0.869 | 0.742 | 28,097 |
| Attention-CNN | 0.866 | 0.735 | 20,081 |
| CNN-LSTM | 0.863 | 0.739 | 38,529 |
| HATF (fixed windows) | 0.857 | 0.707 | 59,873 |
| Random Forest | 0.854 | 0.688 | — |
| Logistic Regression | 0.853 | 0.729 | — |
| SVM | 0.845 | 0.714 | — |
| **HATF (proposed)** | **0.845** | **0.693** | **59,951** |

**HATF finishes last, and adaptive time windows cost it 0.013 AUC.** Three things are true at once,
and all three matter:

1. **The whole table is inside the noise.** The spread from best to worst is 0.030 AUC. The 95%
   bootstrap interval on a *single* model at this sample size is roughly ±0.05. On 82 test students
   this table cannot reliably rank eleven architectures, and presenting the ordering as a finding
   would be overclaiming in the opposite direction.
2. **Capacity is mismatched to the data.** HATF carries 59,951 parameters against 320 training
   students; the CNN gets within 0.03 AUC using 8,321. That is the expected outcome, not a surprise.
3. **The synthetic task is close to linear.** Logistic regression on hand-built aggregates reaches
   0.853 against a Bayes ceiling of about 0.91. There is very little non-linear temporal structure
   for a deep model to find, because the generator did not put any there — the label is a weighted
   sum of window averages.

### Does more data fix it? Partly.

The obvious test of the capacity hypothesis is to run the same comparison on the full profile —
1,200 students over 12 weeks, 774 for training and 188 held out, roughly 2.4x the demo cohort:

| Model | ROC-AUC (full) | ROC-AUC (demo) | Rank (full) |
|---|---|---|---|
| Transformer | **0.8932** | 0.875 | 1 |
| LSTM | 0.8802 | 0.869 | 2 |
| Attention-CNN | 0.8798 | 0.866 | 3 |
| Logistic Regression | 0.8770 | 0.853 | 4 |
| CNN-LSTM | 0.8758 | 0.863 | 5 |
| **HATF (proposed)** | **0.8741** | 0.845 | **6** |
| HATF (no week embedding) | 0.8732 | 0.845 | 7 |
| HATF (fixed windows) | 0.8726 | 0.857 | 8 |
| CNN | 0.8655 | 0.870 | 9 |
| SVM | 0.8617 | 0.845 | 10 |
| Random Forest | 0.8612 | 0.854 | 11 |

HATF moves from **last place to sixth of eleven** with more data, which is consistent with the
capacity explanation. But it still does not lead, and the Transformer — a smaller model using
self-attention instead of recurrence — wins at both scales, by 0.019 AUC here.

**The adaptive windows flip sign with scale**, which is the most interesting number in the table:

| | demo (320 train) | full (774 train) |
|---|---|---|
| Adaptive vs fixed windows, overall AUC | −0.0127 | **+0.0015** |
| Adaptive vs fixed windows, week-2 AUC | −0.0099 | **+0.0103** |

They cost accuracy on the small cohort and buy a little back on the larger one — most of it at
week 2, which is precisely where a learned window is supposed to help. That is a one-percentage-point
effect measured once, not a result; but the direction is the one the paper's argument predicts, and
it points at data volume rather than at the mechanism being wrong.

Where do HATF's parameters go? Roughly 29k in the LSTM, 21k in the attention block, 4k in the
multi-scale convolutions. The attention block is the single largest addition over the CNN-LSTM
baseline, and on this data it buys **neither accuracy nor usable attention weights**. That is the
finding, and it is a finding about the simulation as much as about the architecture.

The paper's result stands on **7,935 real students across 45 courses** — roughly 6.6x even the full
profile here, with behaviour that is genuinely non-linear. Nothing measured here contradicts it.
What is demonstrated is narrower and worth stating plainly: **at these scales, on this simulation,
the extra machinery does not pay for itself.**

`artifacts/metrics/baseline_comparison.json` holds the demo-scale table and
`baseline_comparison_base.json` the full-profile one, both regenerable with `make baselines` and
`make baselines CONFIG=base.yaml`.

---

## 4. Model limitations

- **Predictions are probabilistic**, never statements about a person. A calibrated 70% means roughly
  seven in ten similar students; it says nothing definite about the individual in front of you.
- **The model early-stops around epoch 2.** The signal is largely linear and captured almost
  immediately, after which it memorises. Early stopping handles it, but it means the deep architecture
  is not being stretched by this data — on a richer, genuinely non-linear real dataset, the
  multi-scale/attention machinery would have more to contribute than it does here.
- **The deep architecture is not being stretched by this data.** `make baselines` shows a plain
  Transformer beating HATF at both cohort sizes, and logistic regression within 0.003 AUC of HATF on
  the full profile. The extra components are implemented and interpretable; on this simulation they
  do not earn their parameters.
- **Attention comes out effectively uniform on this data, and that is reported rather than hidden.**
  Across 120 students the mean max-minus-min attention spread is **0.017** against a uniform weight
  of 0.125 — the model draws on every observed week almost equally. Two things drive it: the model
  reaches its validation optimum by **epoch 2** (the query/key projections are still near their
  initialisation, norms 5.74/5.76 against ~6.4 at init), and, more fundamentally, the synthetic label
  is a weighted sum of *window averages*, so within a window every week genuinely does contribute
  equally. There are no pivotal weeks to find because the simulation did not put any there.
  Stronger regularisation (input noise up to 0.35, weight decay up to 5e-3, lower learning rates) did
  not change the early-stopping epoch and did not sharpen attention.
  **Consequence:** the system now detects this and refuses to name a "most important week" when the
  distribution is flat — the narrative says so, the chart highlights nothing, and
  `attention_is_concentrated: false` is returned by the API. The load-bearing explanation mechanism
  on this data is **occlusion importance**, which does vary meaningfully between students and
  features. On real LMS data, where a specific week's event plausibly matters more, attention would
  have something to find; here it honestly does not.
- **Monte Carlo Dropout is an approximation**, not a true Bayesian posterior. It captures model
  uncertainty from the dropout layers only, and it is sensitive to the dropout rate. It does not
  capture uncertainty from the data, the architecture choice, or distribution shift.
- **MC predictions carry sampling noise.** Repeated calls vary by roughly ±0.01 because dropout masks
  are drawn per batch. The reported uncertainty band covers this, but it means the same query can
  return slightly different numbers.
- **The model cannot see anything outside the LMS** — and most reasons a student leaves are outside
  the LMS.
- **Occlusion importance is a sensitivity measure, not causal attribution.** It says how much this
  model's output depends on a signal. It does not say the signal caused anything.

---

## 5. Fairness limitations

- **The regulariser did not work.** λ = 0.15 moved the parity gaps by exactly zero across two
  independent data regenerations, at a cost in F1 of roughly ±0.001 — a free no-op rather than a
  trade-off. See [`artifacts/fairness/fairness_ablation.json`](../artifacts/fairness/).
- **Measurement is not mitigation.** The system reports gaps; it does not close them.
- **Only three attributes, only group-level.** No intersectional analysis (e.g. age × background),
  which is where disparate impact often actually lives — the group sizes here make it impossible.
- **Demographic parity and equalised odds can conflict.** When base rates genuinely differ across
  groups, satisfying one violates the other. This system reports both and takes no position, which
  leaves the hard decision with the institution.
- **Bias can never be fully eliminated.** Measuring is necessary, not sufficient.

---

## 6. Scope limitations

- **Not validated for production.** No external validation, no deployment, no evidence that acting on
  these flags helps anyone.
- **Sparse engagement data reduces reliability.** Short courses, self-paced courses and
  non-traditional formats will behave differently from the weekly rhythm assumed throughout.
- **Fixed weekly granularity.** Real LMS data arrives continuously; aggregating to weeks discards
  within-week patterns that may matter.
- **No cold start.** The system requires at least two weeks of history and cannot say anything at
  enrolment.
- **Single institution, single course structure.** The simulation assumes one course shape (2
  assignments and 1 quiz per week). Generalisation across institutions is untested.
- **No intervention tracking.** The system predicts risk. It does not know whether outreach helps.
  Without that loop, an early-warning system is an untested hypothesis with a dashboard.

---

## 7. Engineering limitations

Deliberate scope choices for a POC, listed so they are not mistaken for oversights:

- No authentication, rate limiting, audit logging or multi-tenancy.
- Single-process, in-memory serving; no horizontal scaling, no model registry, no A/B infrastructure.
- No CI pipeline, no monitoring, no automated retraining.
- The cohort prediction cache is refreshed manually via `make predict`.
- Docker builds the pipeline into the image, so the container is a demo artifact rather than a
  deployable service.

---

## 8. What would change my mind about all of this

The honest test of this work is not whether the metrics are good. It is:

1. Does the architecture hold up on **real** LMS data, with the same leakage controls?
2. Does the week-2 signal survive contact with real students, or is it an artefact of how I built the
   simulation's early-window weighting?
3. Does acting on these flags **actually help students** — measured, not assumed?
4. Do the fairness gaps look the same on a real cohort, where base rates differ for reasons that are
   themselves the product of inequity?

Until those are answered, this is a well-engineered demonstration of an idea, and should be described
as exactly that.
