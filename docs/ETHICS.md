# Responsible AI considerations

Predicting that a student will drop out is not a neutral act. The prediction can change how a person
is treated, what opportunities they are offered, and how they see themselves. This document sets out
what could go wrong and what the system does about it.

---

## 1. The core commitment

> **This system is a decision-support tool. It does not replace human judgement. Risk flags indicate
> that a student may benefit from timely support and should be reviewed by an educator or advisor.**

That sentence is returned in **every single API response**. It is not a footer.

---

## 2. Where the harm would come from

| Risk | Why it matters | What this system does |
|---|---|---|
| **Self-fulfilling prophecy** | An educator told "this student will fail" may invest less in them, making the outcome more likely. | Language is supportive by contract and enforced by a test. No score is presented without its reasoning. |
| **Automated punishment** | A risk score could be used to deny support, resources or enrolment. | Explicitly out of scope in the model card. No endpoint takes any action on a student. |
| **Surveillance framing** | Engagement monitoring can feel punitive even when well intended. | Framed as outreach, never compliance. The dashboard header literally reads "student support, not surveillance". |
| **Group harm** | The system could flag one demographic group disproportionately. | Fairness measured across three attributes and published, including the failures. |
| **False confidence** | A precise-looking number invites more trust than it deserves. | Uncertainty is surfaced; 26% of predictions escalate to a human; probabilities are calibrated so 0.30 means ~30%. |
| **Opacity** | A score nobody can interrogate cannot be challenged or overruled. | Every score ships with attention weeks, behavioural indicators in real units, and a plain-English explanation. |

---

## 3. How the commitments are enforced

Stating a principle is easy. These are the mechanisms.

### Language

The explanation generator uses supportive vocabulary — *may benefit from support*, *potential risk*,
*advisor review recommended*, *early intervention opportunity*. `tests/test_model.py` asserts that
`doomed`, `lost cause`, `hopeless`, `failure`, `bad student` and `will fail` never appear in
generated text.

Risk bands carry supportive descriptions rather than bare labels:

| Band | Shown as |
|---|---|
| Low | "Engagement in line with the cohort" |
| Medium | "Some early signs — worth a check-in" |
| High | "May benefit from proactive outreach" |

### No automated action

There is no endpoint that does anything *to* a student. The API reads and explains; it never writes.
Every recommended action is addressed to a human ("Send a short, friendly check-in…"), and at least
one is always about understanding rather than intervening.

### Uncertainty as a first-class output

A prediction is escalated for human review when the stochastic passes disagree (`std > 0.08`) **or**
the score sits within ±0.10 of the decision threshold. In the shipped run that is **26.3%** of
predictions. The system's willingness to say "I don't know" is a feature, not a defect to be tuned
away.

### Interpretability

Occlusion importance measures what the model is sensitive to by asking the model. The payload states
in plain terms that this is a **sensitivity measure, not a causal attribution** — because an
explanation that implies causation would be worse than no explanation at all.

Indicators are reported in real units next to the cohort average, so an advisor can independently
verify the claim in the LMS rather than taking the model's word for it.

---

## 4. Fairness

### What is measured

Demographic parity difference **and ratio**, equalised-odds gaps **and ratios** (TPR and FPR), and
full per-group performance across **gender**, **age group** and **academic background** — computed at
the final course week so each student counts exactly once.

Both scales are reported because the paper states equalised odds as a *ratio* (1.0 is perfect) while
differences are more common elsewhere (0.0 is perfect). Publishing only one would make the numbers
hard to compare against the paper.

### What is done about it

Sensitive attributes are **excluded from model inputs** by default (the network sees only
`course_id`), and an in-batch demographic-parity penalty is applied during training with λ = 0.15.

**Neither of these is sufficient, and the repository says so.**

Fairness-through-unawareness does not work: correlated behaviour still carries the signal, which is
exactly why the measured gaps are non-zero despite the model never seeing the attributes. The
architecture supports including them (`model.include_sensitive_in_model`) precisely so the
alternative can be tested rather than assumed.

And the regulariser **did not work**. `make ablation` retrains with λ = 0 and compares:

| | λ = 0 | λ = 0.15 |
|---|---|---|
| ROC-AUC | 0.9158 | 0.9160 |
| F1 | 0.7578 | 0.7606 |
| Worst parity gap | 0.1333 | 0.1333 |
| Worst equalised-odds gap | 0.2083 | 0.2083 |

The gaps are identical to four decimal places on every attribute. The penalty is currently a free
no-op: it costs nothing and achieves nothing. That result is committed to the repository. A fairness
mechanism that is described but never measured is decoration.

### Individual fairness

The paper lists a third criterion alongside demographic parity and equalised odds: *"like students
are predicted in the same manner"*. It is measured two ways.

**Consistency** (Zemel et al., 2013). For each student, find their five nearest neighbours in
**behaviour space** — demographics are deliberately not part of the distance, so two students who
behave identically but differ demographically *are* neighbours — and measure how far the student's
prediction sits from the neighbours' average. Scores near 1.0 mean behaviourally similar students
are treated alike.

**Counterfactual invariance.** The strictest form: take the same student, rewrite one demographic
field, and re-predict. Because sensitive attributes are excluded from model inputs this *should* be
exactly zero — but "should be" is a claim, so the pipeline rewrites every sensitive attribute to
every possible value for every test student and measures the largest resulting change. It comes back
at **0.000000**, which verifies the exclusion end to end rather than trusting the config flag.

Both are written to `artifacts/fairness/fairness_report.json` under `individual_fairness`.

### Small groups

`nonbinary` and `prefer_not_to_say` are ~3% of the cohort each. Their group statistics are **reported
but flagged as statistically unreliable**, greyed out in the dashboard, and excluded from the headline
gap figures. Computing a confident-looking false-positive rate from four students would be worse than
saying nothing.

### Reading the gaps honestly

The dashboard shows flag rate by group directly beside the **actual** dropout rate by group. A
flag-rate gap that mirrors a genuine base-rate difference is a different situation from one the model
invented, and collapsing both into a single "bias score" would obscure the distinction that matters.

The synthetic data deliberately encodes a mild age-related activity effect and a discipline-related
discussion effect, while leaving gender with **no** encoded effect as a control. See
[DATA_DICTIONARY.md §5](DATA_DICTIONARY.md#5-deliberate-demographic-effects) — these are artefacts of
the simulation, not claims about real people.

---

## 5. Privacy

- **No real student data.** Everything is synthetic.
- **No PII by construction.** There are no name, email, address or date-of-birth fields to leak;
  identifiers are synthetic tokens. A test asserts the id format and the absence of those columns.
- **No external services.** No API keys, no cloud accounts, no telemetry. Everything runs locally.
- **Sensitive attributes are used for measurement, not prediction** — they reach the fairness report
  and the training regulariser, not the model's input layer.

For a real deployment, none of this would be sufficient on its own: it would need a data protection
impact assessment, a lawful basis for processing, student-facing transparency about what is collected
and why, and a route to contest a flag.

---

## 6. What a real deployment would still need

This POC deliberately does not solve these, and should not be presented as if it did.

1. **Institutional governance** — an ethics review, a named owner, and a documented escalation path.
2. **Student-facing transparency** — students should know engagement analytics exist, what they feed,
   and how to contest an outcome.
3. **Evidence that intervention helps.** The system predicts risk. It does not know whether acting on
   that prediction improves anything. Without intervention tracking, an early-warning system is an
   untested hypothesis wearing a dashboard.
4. **Monitoring for drift and disparate impact over time**, not a one-off fairness report.
5. **A human process, not just a human in the loop.** "An advisor reviews it" only means something if
   advisors have the time, training and authority to disagree with the model.
6. **An opt-out**, and clarity about what happens to students who take it.

---

## 7. Out of scope

From the model card, returned by `GET /model-card`:

- Automated academic penalties, deregistration or funding decisions
- Any decision made without a human reviewing the student's context
- Deployment on real student data without local validation and governance review
- Ranking or comparing individual educators or cohorts

---

## 8. A note on the framing

The easiest version of this project would have been a leaderboard-style model that maximises AUC.
The harder and more useful question is: *what would it take for a human being to responsibly act on
this output?*

That question is why the system calibrates its probabilities, why it refuses about a quarter of its
own predictions, why every score comes with its reasoning in units an advisor can check, why the
threshold is capped by advisor capacity rather than by an F-score, and why a fairness intervention
that failed is published rather than quietly removed.
