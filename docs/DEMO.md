# Two-minute demo

A walkthrough for someone who has never seen the project. Everything below is real model output on
held-out students.

---

## Setup (once, ~2 minutes)

```bash
make install     # uv sync
make pipeline    # data → features → train → predict → artifacts  (~90s)
```

Then, in two terminals:

```bash
make api         # http://localhost:8000/docs
make web         # http://localhost:3000
```

<details>
<summary>Windows PowerShell</summary>

```powershell
.\make.ps1 install
.\make.ps1 pipeline
.\make.ps1 api        # terminal 1
.\make.ps1 web        # terminal 2
```
</details>

Or one command: `make demo` (`.\make.ps1 demo`) builds everything and starts both.

---

## The script

### 0 · Frame it (10 seconds)

> "I co-authored a paper on predicting student dropout early from LMS engagement data. This is the
> product I built from it — what an academic advisor would actually open on a Monday morning.
> All the data is synthetic, and every number on screen is measured, not illustrative."

---

### 1 · Cohort overview — `localhost:3000` (25 seconds)

**Point at:** 500 students, the risk distribution, the counts along the top.

**Then drag the week selector from 8 down to 2.**

> "This is the whole point. At week 2 the system has seen two weeks of behaviour and nothing else —
> the entire cohort re-scores using only weeks 1 to t. There's no way for it to peek at what happens
> later; that's enforced in the model architecture, not just in the data pipeline."

**Point at "Flagged for human review":**

> "About a quarter of predictions come back saying a human should look at this one. The system
> declines to stand behind them on its own."

---

### 2 · A student the system catches — `student_high_risk_003` (35 seconds)

Click through from the demo shortcut, or search the id.

**The trajectory chart:**

> "Risk at week 2 is 16% — this student looked completely fine. By week 8 it's 85%. They disengaged
> suddenly partway through, and you can watch the model pick it up as it happens."

**Set the week selector to 5 — mid-transition:**

> "Right here it's at 49% with an uncertainty band from 28% to 71%, and it's flagged for review. The
> model is genuinely torn, and it says so rather than committing to a number it can't support. That's
> Monte Carlo Dropout — 30 stochastic passes, and when they disagree, you find out."

**The attention chart:**

> "These are the model's actual attention weights. And here's something I'd rather show you than hide:
> on this synthetic data they come out essentially flat — 0.017 spread against a uniform 0.125. The
> model reaches its optimum by epoch 2, and the simulated label is a weighted sum of window averages,
> so there genuinely aren't pivotal weeks to find. Rather than highlight the top three bars and call
> it insight, the system detects that and says so — the text tells you it's drawing on the history
> evenly, and the API returns `attention_is_concentrated: false`."

**The "how far back the model looked" panel:**

> "This is the paper's headline idea — HATF doesn't get told what time window to use, it learns one.
> These weights are per student and per week: a learner whose behaviour swings week to week gets read
> through the 1-week kernel, a slow drifter through the 7-week one. On this synthetic data it's the
> interpretability signal that actually varies, more so than the attention weights."

**The behavioural signals table:**

> "And this tells you *what*. Each row is measured by taking that one signal, replacing it with the
> cohort average, and re-running the model — so it's what the model is actually sensitive to, not a
> story told about the data afterwards. And it's in real units: this student's logins against the
> cohort's, so an advisor can go check it in the LMS themselves."

**Scroll to suggested next steps:**

> "Then it ends where it should — with something a human can do. Contact the student, check the
> assessment deadlines. Never 'this student will fail'."

---

### 3 · The other two cases (20 seconds)

| Student | Week 2 → Week 8 | What it shows |
|---|---|---|
| `student_medium_risk_001` | 42% → 35% | Sits in the middle the whole way. Not everything is a crisis. |
| `student_low_risk_002` | 12% → 10% | Healthy. The recommendation is explicitly *no action needed*. |

> "A system that flags everyone is useless. The threshold is capped so it can never flag more than
> 40% of a cohort — advisor time is finite, and a list of 300 names isn't a signal."

---

### 4 · Fairness & Uncertainty (30 seconds)

**The week-by-week chart:**

> "This is the honest version of 'how good is it'. ROC-AUC is 0.884 at week 2 and 0.956 by week 8.
> Reporting one pooled number would hide the thing that actually matters for an early-warning system."

**The confidence intervals:**

> "And these are bootstrap intervals resampled at the student level. The test split is 83 students,
> so they're wide. I'd rather show that than a point estimate that looks more certain than it is."

**Switch to the fairness section:**

> "Flag rate by group, next to the *actual* dropout rate by group — because a gap that mirrors a real
> base-rate difference is a different problem from one the model invented. Groups too small to be
> reliable are greyed out rather than quietly trusted."

**The individual-fairness panel:**

> "The paper lists three fairness criteria and this is the third one — similar students should be
> treated similarly. Consistency compares each student to their nearest neighbours in *behaviour*
> space, deliberately ignoring demographics in the distance. And the counterfactual number is exactly
> zero: I rewrite every student's demographics to every possible value, re-run the model, and nothing
> moves. That doesn't just claim sensitive attributes are excluded from the inputs — it proves it."

**If they ask about the fairness regulariser:**

> "There's an in-batch demographic-parity penalty in training. I ran the ablation — it cost about
> 0.9 F1 points and moved the fairness gaps by exactly zero. That's in the repo as a negative result.
> Sensitive attributes aren't model inputs, so the penalty can only act through correlated behaviour,
> and 83 test students is too coarse to show a small change."

---

### 5 · The API — `localhost:8000/docs` (20 seconds)

> "The dashboard is just a client. Everything it shows is a REST API with generated OpenAPI docs."

Expand `POST /predict`, **Try it out**, and paste:

```json
{ "student_id": "student_high_risk_003", "week": 5 }
```

> "Same numbers, same uncertainty, same responsible-AI note attached to every single response. And
> `GET /students/{id}/explanation` returns the whole reasoning payload as JSON — the dashboard isn't
> doing anything a downstream system couldn't do."

---

### 6 · Close (10 seconds)

> "So: a research paper became a working system with an API, a dashboard, an explanation for every
> score, calibrated probabilities, uncertainty that escalates to a human, measured fairness, and 95
> tests — two of which caught real bugs. It trains in 14 seconds on a CPU."

---

## Demo student reference

Real output from the shipped checkpoint (demo profile, seed 42). All nine are held-out test students.
The exact percentages move whenever the data or architecture changes, so read them from the artifact
rather than from here:

```bash
uv run python -c "import json;d=json.load(open('artifacts/explanations/demo_students.json'));[print(f\"{s['student_id']:<26}{s['risk_at_earliest_week']['risk_probability']:>7.1%} -> {s['risk_at_final_week']['risk_probability']:>7.1%}  ({s['actual_outcome']})\") for s in d['students']]"
```

| Student | Week 2 | Week 8 | Actual outcome |
|---|---|---|---|
Regenerate with `make artifacts`; the table is written to
`artifacts/explanations/demo_students.json`.

Regenerate this table any time with `make artifacts` — it is written to
`artifacts/explanations/demo_students.json`.

**Note the imperfect rows, and say so out loud.** `student_medium_risk_002` sits in the high band the
whole way despite its name — and did drop out, so the model was right and the label was optimistic.
`student_low_risk_003` starts at 48% before settling to 27%. Real early-warning systems produce
trajectories like these, and a demo that only shows clean cases is hiding something.

---

## If something goes wrong

| Symptom | Fix |
|---|---|
| Dashboard shows "The HATF API isn't running" | `make api` in another terminal |
| `No trained model at artifacts/model/model.pt` | `make pipeline` |
| `Processed data not found` | `make data && make features` |
| Port 3000 or 8000 already in use | `make web WEB_PORT=3001` / `make api API_PORT=8001` |
| No Node.js available | `make dashboard` — the Streamlit UI covers the same ground |

---

## Longer version

For a deeper session, run the full profile (1200 students × 12 weeks) instead:

```bash
make full        # ~4 minutes on a laptop CPU
```

Then `make ablation` to reproduce the fairness comparison, and `make test` to run the suite —
`test_truncating_the_input_does_not_change_past_features` and
`test_future_weeks_cannot_influence_an_earlier_prediction` are worth reading aloud.
