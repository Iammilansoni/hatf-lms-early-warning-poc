# Data dictionary

Every column in the synthetic dataset, what it means, and how the simulation produces it.

> **No real student data is used anywhere in this project.** The generator contains no personally
> identifiable information by construction: identifiers are synthetic tokens (`STU_00042`), and there
> are no name, email, address or date-of-birth fields to omit.

---

## 1. `data/raw/students.csv`

One row per student.

| Column | Type | Values | Notes |
|---|---|---|---|
| `student_id` | string | `STU_00001`… or `student_{band}_risk_{nnn}` | Synthetic token. The named ones are the demo students (§5). |
| `course_id` | string | `COURSE_01`…`COURSE_04` | The only static attribute fed to the model. |
| `gender` | category | `female`, `male`, `nonbinary`, `prefer_not_to_say` | Sensitive attribute. |
| `age_group` | category | `18_to_21`, `22_to_25`, `26_to_30`, `over_30` | Sensitive attribute. |
| `academic_background` | category | `stem`, `business`, `humanities`, `other` | Sensitive attribute. |
| `final_dropout` | int | `0` / `1` | **Target.** Never used as an input feature. |

Group sizes are deliberately uneven (`nonbinary` and `prefer_not_to_say` are ~3% each) so the fairness
report has to cope with small, statistically unreliable subgroups rather than an idealised balance.

---

## 2. `data/raw/weekly_engagement.csv`

One row per student per week. Columns are grouped exactly as in the paper's feature taxonomy.

### Activity

| Column | Type | Range | Meaning |
|---|---|---|---|
| `login_count` | int | 0+ | Distinct logins that week. `0` means total silence. |
| `session_minutes` | float | 0+ | Total time on the platform. Zero when there were no logins. |
| `content_views` | int | 0+ | Course-material page views. |

### Temporal

The paper's fourth feature family — *time-of-day activity, day-of-week patterns and
session regularity*. Kept separate from Activity on purpose: **how much** a student does and
**when** they do it are different signals, and a student whose weekday routine collapses into
weekend catch-up can look perfectly healthy on volume alone.

| Column | Type | Range | Meaning |
|---|---|---|---|
| `time_of_day_entropy` | float | 0–1 | Spread of activity across times of day. **Higher = more irregular.** |
| `day_regularity` | float | 0–1 | Consistency of study days. **Higher = more regular.** `0` on inactive weeks. |
| `weekend_activity_ratio` | float | 0–1 | Share of the week's study happening at weekends. **Higher = more concerning** (a weekday rhythm giving way to catch-up). `0` on inactive weeks. |

### Assessment

| Column | Type | Range | Meaning |
|---|---|---|---|
| `quiz_attempts` | int | 0–4 | Quizzes attempted. |
| `quiz_avg_score` | float | 0–100 or **empty** | Mean quiz score. **Empty when `quiz_attempts == 0`** — nothing was graded. |
| `assignment_submissions` | int | 0–2 | Assignments submitted (2 are set per week). |
| `assignment_avg_score` | float | 0–100 or **empty** | **Empty when `assignment_submissions == 0`.** |
| `late_submissions` | int | 0+ | Of those submitted, how many were late. |
| `missing_activities` | int | 0–3 | Graded activities expected but not completed. |

### Interaction

| Column | Type | Range | Meaning |
|---|---|---|---|
| `forum_posts` | int | 0+ | Discussion threads started. |
| `forum_replies` | int | 0+ | Replies to others. |
| `peer_help_requests` | int | 0+ | Explicit requests for help from peers. |

**On the empty score cells.** They are genuinely missing, not zero — a student who attempted nothing
did not score 0%, they have no score. Conflating the two would teach the model that non-participation
equals failure. The feature pipeline handles this explicitly (§3).

---

## 3. Engineered features

`build_causal_frame` produces **25 features per week**: the 15 raw signals above plus 10 derived ones.
Every derived feature is computed from weeks `≤ t`, which is what makes truncating a sequence at
week `t` a leakage-free operation.

| Feature | Group | Derivation | Direction |
|---|---|---|---|
| `login_count_delta` | activity | `login_count(t) − login_count(t−1)`, `0` at week 1 | ↓ = concern |
| `session_minutes_delta` | activity | same, on session minutes | ↓ = concern |
| `content_views_delta` | activity | same, on content views | ↓ = concern |
| `inactive_week` | activity | `1` when `login_count == 0` | ↑ = concern |
| `day_regularity_delta` | temporal | change in study-day consistency vs last week | ↓ = concern |
| `quiz_avg_score_delta` | assessment | change in (forward-filled) quiz score | ↓ = concern |
| `cum_missing_activities` | assessment | cumulative sum up to and including week `t` | ↑ = concern |
| `cum_late_submissions` | assessment | cumulative sum up to and including week `t` | ↑ = concern |
| `quiz_score_observed` | assessment | `1` if a quiz was actually graded this week | ↓ = concern |
| `assignment_score_observed` | assessment | `1` if an assignment was actually graded this week | ↓ = concern |

### Handling the missing scores

1. **Record the missingness first** — `quiz_score_observed` / `assignment_score_observed` are set
   before any filling, so the model can distinguish "scored 65%" from "nothing was graded".
2. **Forward-fill within the student** — the most recent known performance is the best available
   estimate, and looking backwards is causal.
3. **Backstop leading gaps with a training-set constant** — a student with no graded work yet gets
   the training cohort's mean observed score. It is a constant with respect to truncation, so the
   causality guarantee still holds.

### Absent weeks

If a student generates no LMS events at all in a week, they may be missing from the export entirely.
That silence is signal, so the pipeline reindexes onto a dense week grid and materialises the gap as
an explicit zero-activity week with `inactive_week = 1`, rather than letting the sequence quietly
shorten.

---

## 4. How the simulation works

The order matters. **Behaviour is generated first; the label is sampled from it afterwards.**

```
archetype + latent traits ──▶ weekly engagement curves ──▶ observable weekly signals
                                                                    │
                                          ┌─────────────────────────┘
                                          ▼
                          windowed behavioural summaries
                                          │
                          weighted sum (early / mid / full)
                                          │
                             + N(0, 0.45) irreducible noise
                                          │
                     intercept solved to hit the 28% target rate
                                          │
                              Bernoulli draw  ──▶ final_dropout
                                          │
                              + 2% random label flips
```

This ordering is what makes the label genuinely explainable by the observable signals — and,
critically, **not separable**: the noise term and the Bernoulli draw mean two students with identical
logs can end differently, exactly the ambiguity a real early-warning system faces.

### Behavioural archetypes

| Archetype | Share | Pattern |
|---|---|---|
| `consistently_engaged` | 34% | Stable activity throughout. |
| `gradual_disengagement` | 16% | Slow decline across the course. |
| `sudden_disengagement` | 10% | Normal, then a cliff at a random week. |
| `early_struggle_recovery` | 13% | Early dip, then recovery. |
| `low_activity_steady` | 12% | Sparse but stable — **not** automatically dropout. |
| `assessment_driven_risk` | 9% | Still logs in and browses, but stops completing graded work. |
| `interaction_driven_risk` | 6% | Withdraws socially first: stops posting and asking for help. |

Archetypes are **generator ground truth**, recorded in `data/raw/generation_metadata.json` for
auditing. They are never model inputs — that would be cheating.

### Why the propensity is split across three time windows

If dropout depended only on whole-course trends, a week-2 prediction would be pure guesswork and the
"early warning" premise would be fiction. The weights are therefore split so that roughly:

| Window | Weight mass | Visible from |
|---|---|---|
| **Early** (weeks 1–2) | ~3.4 | week 2 |
| **Mid** (first half) | ~1.7 | mid-course |
| **Full** (whole trajectory, trends) | ~2.9 | the end |

The windows overlap in signal but not completely — a `sudden_disengagement` student looks entirely
healthy in weeks 1–2 — so the model genuinely has more to work with as the course progresses. That
is what produces the rising week-wise metric curve rather than a flat one.

### Signal-to-noise

| Parameter | Value | Effect |
|---|---|---|
| `SIGNAL_SCALE` | 3.40 | Std the weighted behavioural signal is rescaled to |
| `propensity_noise` | 0.45 | Irreducible noise added before the Bernoulli draw |
| `label_noise_rate` | 0.02 | Labels flipped outright (students leave for reasons no LMS can see) |
| `dropout_target_rate` | 0.28 | Intercept is solved to hit this |

Together these put the **Bayes-optimal ceiling at ≈0.91 ROC-AUC**. The model reaches 0.921 pooled
and 0.956 at the final week, i.e. close to the ceiling — the remaining error is irreducible by
construction, not a modelling failure.

---

## 5. Deliberate demographic effects

Fairness tooling that only ever sees perfectly balanced data proves nothing. The simulation therefore
encodes two **mild** structural effects and deliberately leaves one attribute with **no effect at
all**, giving a near-parity control for comparison:

| Attribute | Encoded effect | Rationale in the simulation |
|---|---|---|
| `age_group` | Activity multiplier: `over_30` ×0.85, `26_to_30` ×0.93 | Older learners simulated with more competing commitments. |
| `academic_background` | Social multiplier: `humanities` ×1.25, `stem` ×0.85 | Discipline affects *discussion style*, not ability. |
| `gender` | **None** | Control group — any measured gap here is noise or model artefact. |

> These are artefacts of the simulation. **They are not claims about real people.** They exist so the
> fairness report has something real to measure, and so the difference between "a gap that mirrors a
> genuine base-rate difference" and "a gap the model invented" is visible.

Note that the discipline effect is deliberately framed around *behaviour* rather than *ability* —
encoding a synthetic "this group is less capable" association would be a poor choice even in a
simulation.

---

## 6. Demo students

The nine named students (`student_high_risk_001`…`student_low_risk_003`) are **not specially
constructed**. They are ordinary members of the generated cohort, selected afterwards because their
simulated risk falls inside a band, then renamed.

Selection filters on the latent propensity, the sampled outcome, and — for the high band —
above-median early-window signal, so a "high risk" student reads as high risk at the mid-course week
the demo opens on rather than only at the end. Archetype preferences make each band interesting to
look at; the process falls back to nearest-by-risk if a preferred archetype is unavailable.

All nine are forced into the **test split**, so every number shown during the demo is genuine
held-out model output.

---

## 7. Processed outputs

| File | Contents |
|---|---|
| `data/processed/sequences.npz` | `x_scaled`, `x_raw` `(N, T, F)`, `y`, `static`, `split`, cohort week means/stds |
| `data/processed/metadata.json` | Feature names and groups, scaler statistics, fill constants, static vocabularies, split counts, leakage controls |
| `data/processed/features.parquet` | Tidy long-format copy for inspection in pandas or a notebook |
| `data/raw/generation_metadata.json` | Generator ground truth: archetypes, latent propensities, demo selections |
