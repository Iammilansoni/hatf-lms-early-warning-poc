# The whole project in plain English

**Read this first.** No jargon, no maths. If you read only one file, read this one.
It takes about 10 minutes and it is written so you can explain the project to
someone else afterwards without memorising anything.

---

## 1. What is this project?

> **A system that spots students who are quietly falling behind in an online
> course, early enough that a teacher can still do something about it.**

That's it. That's the whole idea.

Every week it looks at how each student has been behaving, gives them a **risk
score**, explains **why** it gave that score, says **how sure it is**, and
suggests **what a teacher could do next**.

---

## 2. What problem does it solve?

Online courses lose a lot of students. Somewhere between a third and a half never
finish.

The frustrating part is that the warning signs are usually already in the system:
the student stopped logging in, stopped handing work in, went quiet in the
discussion forum. Nobody is watching those signals week by week, so the problem is
usually noticed at the exam — when it is far too late to help.

**So the problem is not "we don't have the data". It's "nobody is looking at it in
time."** This project does the looking.

---

## 3. How does it work? (five steps)

Think of it as a factory line. Something goes in one end, a useful answer comes
out the other.

```
   STEP 1              STEP 2            STEP 3           STEP 4          STEP 5
 Make the data  →  Prepare the data  →  Train model  →  Serve it  →  Show it to a teacher
   (fake                (weekly            (learn        (an API)      (the website)
   students)           summaries)         patterns)
```

### Step 1 — Make the data

We are not allowed to use real students, so the project **invents 500 fake
students** and simulates 8 weeks of their behaviour: how often they logged in, what
they submitted, what they scored, whether they posted in the forum.

Some are invented as steady students, some slowly drift away, some vanish suddenly,
some struggle early then recover.

Then — and this order matters — it decides who dropped out **based on how they
behaved**, plus a lot of randomness. The randomness is deliberate: it means two
students with identical behaviour can still end up differently, exactly like real
life. Without it, the problem would be too easy and the results would be a lie.

### Step 2 — Prepare the data

Raw logs are messy. This step turns them into a tidy table: **one row per student
per week, 25 columns** describing that week.

The columns come in four groups:

| Group | Means | Examples |
|---|---|---|
| **Activity** | How much they did | logins, minutes on site, pages viewed |
| **Assessment** | How their work is going | quiz scores, assignments handed in, late, missed |
| **Interaction** | Whether they're connected to others | forum posts, replies, asking peers for help |
| **Timing** | *When* they work, not how much | study times all over the place, weekend cramming |

The one rule that matters here: **when predicting week 5, the system may only use
weeks 1 to 5.** Never week 6. This sounds obvious, but it's the single easiest way
to accidentally cheat and get fake-good results, so there are tests that
specifically try to break it.

### Step 3 — Train the model

The model reads a student's weeks in order and learns which patterns come before
dropping out.

It has four parts, and each has one job:

| Part | Its job | In plain words |
|---|---|---|
| **Convolution layers** | Spot short bursts of change | "Something changed suddenly this week" |
| **LSTM** | Remember the longer story | "This has been sliding for a month" |
| **Attention** | Decide which weeks matter | "Weeks 3 and 4 are what worry me" |
| **Bayesian head** | Say how confident it is | "I'm not sure about this one" |

Together these are called **HATF** — the Hybrid Attention Temporal Framework. It's
the model from the research paper.

**Key trick:** one single model handles *every* week. Instead of a separate model
for "week 2 predictions" and another for "week 7 predictions", each student is
shown to the model many times — once cut off at week 2, once at week 3, and so on.
So it learns "given what I know so far, what do I think?"

### Step 4 — Serve it

The trained model sits behind a small web service (an **API**). Anything can ask it
questions over the internet: *"what's the risk for student X at week 5?"* and it
answers with a number plus an explanation.

### Step 5 — Show it

A website reads that API and shows it to a teacher: who to worry about, why, and
what to do.

---

## 4. What does every number mean?

This is the section to actually learn. **Every number in the project is in here.**

### The numbers about one student

| Number | What it means in plain words | How it's worked out | What's good |
|---|---|---|---|
| **Risk score** (e.g. 62%) | Out of 100 students who behaved like this one, about 62 didn't finish. | The model reads their weeks and outputs a number, which is then *calibrated* (see below) so it matches reality. | It's not good or bad — it's a description. High = worth a conversation. |
| **Risk band** (low / medium / high) | A traffic light, so a teacher doesn't have to read percentages. | "Medium" starts at the point where the system would flag someone. "High" is well past it. | — |
| **Confidence** (e.g. 90%) | How much the model agrees with *itself*. | The model is run 30 times with small random changes. If all 30 runs give a similar answer, confidence is high. If they disagree, it's low. | Higher is better, but low confidence isn't a failure — it's honesty. |
| **Uncertainty** (e.g. ±0.05) | The same idea as a plus-or-minus on a poll. | How spread out those 30 runs were. | Smaller = steadier. |
| **"Needs human review"** | The system is saying *"don't act on me alone for this one."* | Triggered when the 30 runs disagree too much, **or** when the score sits right on the borderline. | About 28% of predictions. That's intentional. |

### The numbers about *why*

| Number | What it means | How it's worked out |
|---|---|---|
| **Behavioural signals** (e.g. "Assignments submitted, −8%") | Which behaviours pushed this student's score up or down. | Take one signal, replace it with the cohort average, re-run the model, see how much the score moves. If removing it drops the risk a lot, it was important. |
| **Attention weights** | Which *weeks* the model leaned on. | Read directly out of the model's attention layer. |
| **Time window usage** (e.g. "1-week 38%, 7-week 28%") | Whether the model judged this student on recent swings or on a long slow trend. | The model learns to choose this per student. |

### The numbers about whether to trust the system at all

| Number | What it means in plain words | Good value |
|---|---|---|
| **ROC-AUC** (0.84) | *"If I show it one student who dropped out and one who didn't, how often does it correctly rank the dropout as riskier?"* 0.84 = 84% of the time. | 0.5 = coin flip. 1.0 = perfect. 0.8+ is genuinely useful. |
| **Precision** (0.60) | Of the students it flagged, how many really did drop out. 60%. | Higher is better, but see the trade-off below. |
| **Recall** (0.82) | Of the students who really dropped out, how many it managed to flag. 82%. | Higher is better. |
| **F1** (0.69) | One number balancing precision and recall, so you can compare models. | Higher is better. |
| **Calibration error** (0.04) | Whether "60%" actually means 60%. Small = the numbers can be trusted literally. | Below 0.05 is good. |
| **Confidence interval** (0.75–0.92) | The honest range. We tested on only 82 students, so the true value is somewhere in this range. | Narrower = more certain. Ours is wide, and we say so. |

> **The precision/recall trade-off in one line:** we deliberately chose to catch
> more struggling students (high recall) at the cost of some false alarms (lower
> precision) — because missing a student who needed help is worse than sending an
> unnecessary friendly email.

### The numbers about fairness

| Number | What it means | Good value |
|---|---|---|
| **Demographic parity difference** | Does the system flag one group far more often than another? Biggest gap between two groups. | Closer to 0 = more even. |
| **Equalised odds** | When it's *wrong*, is it wrong equally often for every group? | Difference near 0, ratio near 1. |
| **Consistency** (0.88) | Do two students who behaved almost identically get similar scores? | Closer to 1 = fairer. |
| **Counterfactual invariance** (0.000) | If we secretly changed a student's gender/age/subject and re-ran it, does the score change? **Ours: not at all.** | Exactly 0 is the goal, and we hit it. |

---

## 5. What happens from input to output?

Follow one click all the way through.

```
YOU: pick "student_high_risk_001" and "week 5" on the website
  │
  ▼
The website asks the API: "risk for this student at week 5?"
  │
  ▼
The API looks up that student's first 5 weeks   ← weeks 6, 7, 8 are hidden
  │
  ▼
Numbers are put on a common scale so no single one dominates
  │
  ▼
The model reads the 5 weeks:
     spots short changes  →  remembers the longer trend
       →  decides which weeks matter  →  produces a raw number
  │
  ▼
Run 30 times with tiny random changes    ← this is where confidence comes from
  │
  ▼
Average them  →  correct the scale so 60% really means 60%
  │
  ▼
Ask "why?": remove each behaviour one at a time and see what moves the score
  │
  ▼
Write it in English and pick suggested actions
  │
  ▼
YOU SEE: "62% risk. Medium. Confidence 90%. Mostly because assignments
          dropped and forum activity stopped after week 3. Suggested: send
          a check-in, review upcoming deadlines."
```

**The whole round trip takes well under a second.**

---

## 6. What technologies, and why?

| What | Used for | Why this one |
|---|---|---|
| **Python** | Everything on the data/model side | The entire machine-learning ecosystem lives here. |
| **PyTorch** | Building and training the model | Lets you write custom architectures readably. The model is deliberately tiny (60,000 numbers) so it trains in ~22 seconds on a normal laptop, with no graphics card. |
| **pandas / NumPy** | Shaping the data | Standard tools for tables and arrays. |
| **scikit-learn** | Scoring, and the simpler comparison models | Has every standard metric already implemented and correct — no point rewriting them. |
| **FastAPI** | The web service | It generates its own interactive documentation from the code, so the API explains itself. |
| **Next.js + React + TypeScript** | The website | Pages are built on the server, so they load fully-formed and fast. TypeScript catches mistakes before the page ever runs. |
| **Tailwind CSS** | Styling | Fast to build a consistent look without a pile of separate style files. |
| **Recharts** | The charts | Simple, works nicely with React. |
| **pytest** | The 110 tests | Standard for Python. |
| **Docker** | Packaging | So it runs the same on anyone's machine. |
| **uv** | Installing Python packages | Much faster than the traditional tools. |

**The one-line answer if asked "why these?":** Python and PyTorch because that's
where machine learning lives; FastAPI because it documents itself; Next.js because
the pages needed to load fast and be typed; and everything is small and local
because it has to run on a laptop with no cloud account and no GPU.

---

## 7. The honest bits (say these — they're a strength, not a weakness)

Three things about this project are unusual, and they're what make it credible:

**1. The data is fake, and that limits what it proves.**
It shows the system works end to end. It does not prove the model would work on
real students.

**2. We tested our model against 10 simpler ones — and ours didn't win.**
A plain Transformer scored better. Our model has 60,000 parameters and only 320
students to learn from, and the fake data is too simple to need something that
complicated. We published the table anyway. **A comparison you only publish when
you win isn't a comparison.**

We still ship our model, for a product reason: it's the only one that also
explains itself. A model that scores slightly higher and tells you nothing is
worse for this job.

**3. One fairness feature we built doesn't work.**
We added a mechanism during training meant to reduce bias between groups. We
measured it. It changed the bias by exactly zero. That's in the repo too.

---

## 8. Interview answers

Written the way you'd actually say them out loud.

### "What is your project?"

> "I'm a co-author on a research paper about predicting student dropout early from
> learning-platform data — it was presented at PiCET-2026 and is in press with IET
> Conference Proceedings, which is Scopus indexed. This is the working product I
> built from that paper: it watches how students engage with an online course week
> by week and flags the ones who might be quietly falling behind, early enough for
> a teacher to step in. It's got a trained model, a REST API and a dashboard."

### "What problem does it solve?"

> "Online courses lose a huge share of their students, and institutions usually
> find out at the exam, when it's too late. The warning signs are already sitting in
> the system — someone stops logging in, stops handing work in, goes quiet in the
> forum. Nobody's watching them week by week. This does."

### "How does it work?"

> "Five stages. It generates synthetic student data, turns it into weekly
> summaries, trains a deep learning model on those sequences, serves the model
> behind an API, and shows the results in a dashboard.
>
> The model itself has four parts: convolution layers to catch sudden changes, an
> LSTM to track the longer trend, an attention layer to work out which weeks
> matter, and a Bayesian-style output that reports how confident it is.
>
> The important design choice is that one single model handles every week. Each
> student is shown to it repeatedly — cut off at week 2, cut off at week 3, and so
> on — so it learns to answer 'given only what I know so far, what do I think?'"

### "What do the scores represent?"

> "The risk score is a probability — 62% means that out of a hundred students who
> behaved like this one, roughly 62 didn't finish. It's calibrated, so that number
> is meant literally.
>
> Confidence is separate. We run the model 30 times with small random changes
> switched on. If all 30 agree, confidence is high. If they disagree, the system
> flags it for a human instead of pretending to be sure — that's about 28% of
> predictions."

### "How is the result generated?"

> "You pick a student and a week. The API pulls only that student's weeks up to
> that point — later weeks are physically unreachable, which is enforced in the
> model architecture, not just the data pipeline. The model produces a raw score,
> we run it 30 times to get the uncertainty, calibrate it so the percentage is
> meaningful, then work out the explanation by removing one behaviour at a time and
> seeing how much the score moves. All under a second."

### "What technologies did you use and why?"

> "Python and PyTorch for the model, because that's where the ML ecosystem lives
> and PyTorch lets you write a custom architecture readably. FastAPI for the
> service, because it generates its own interactive docs from the type
> definitions. Next.js with TypeScript for the dashboard, so pages render on the
> server and type errors get caught at build time. pytest for the tests, Docker for
> packaging.
>
> The whole thing runs on a laptop CPU with no cloud account — the model is only
> about 60,000 parameters and trains in 22 seconds. That was deliberate: anyone
> should be able to clone it and have it running in two minutes."

### "What was the hardest part?"

> "Making sure it wasn't cheating. When you predict week 3, it's very easy to
> accidentally let information from week 7 leak in, and you get beautiful results
> that mean nothing. I ended up enforcing it in four places, including inside the
> model — the convolutions are causal, so future weeks are mathematically
> unreachable. There's a test that overwrites all future weeks with garbage and
> asserts the output doesn't move by a single bit."

### "What would you do differently / what are its limits?"

> "The data is synthetic, so it proves the system works but not that the model
> would work on real students. And when I benchmarked it against ten simpler
> models, mine didn't come top — a plain Transformer beat it. My model has 60,000
> parameters and only 320 students to learn from, and my simulated data is too
> simple to need that complexity. I published that table anyway, because a
> benchmark you only show when you win isn't a benchmark.
>
> Next step would be real data under proper governance, and tracking whether
> acting on the flags actually helps students — right now the system predicts risk,
> but nobody's measured whether the intervention works."

---

## 9. The 30-second version

If you have one shot:

> "Online courses lose a third of their students and nobody notices until it's too
> late. I'm a co-author on a Scopus-indexed paper about predicting that early from
> engagement data, and I built the product version of it: a model that scores each
> student every week, an API that serves it, and a dashboard that tells a teacher
> who to worry about and why. It runs on a laptop in 22 seconds, explains every
> score it gives, tells you when it isn't confident, and I benchmarked it honestly
> against ten simpler models — including publishing the fact that it doesn't beat
> all of them."

---

## 10. The paper, in one place

| | |
|---|---|
| **Title** | Hybrid Attention-Based Temporal Modeling for Early Dropout Prediction in Learning Management Systems |
| **Authors** | Pradeep Jha, Manju Mathur, Abhay Purohit, **Milan Soni** (4th), Avadhi Singhal, Abhilash Joshi |
| **Affiliation** | Dept. of Computer Science & Engineering, Global Institute of Technology, Jaipur, India |
| **Conference** | PiCET-2026 — 8th Parul University International Conference on Engineering & Technology, 1–2 May 2026 |
| **Proceedings** | IET Conference Proceedings — **Scopus indexed** |
| **Paper ID** | PU/PiCET26/COP/327 |
| **Presented by** | Avadhi Singhal |

**What the paper reported** (on 7,935 real students across 45 courses): F1 94.2%, AUC 96.1%,
usable from week 2 (F1 78.9%), calibration error 0.034, demographic parity gaps under 0.07.

**What this project reports** (on 500 invented students): F1 0.69, AUC 0.84. Lower, and it should
be — the data is simulated and 16× smaller. The project proves the *system* works end to end; it
does not verify the paper's findings.

> If asked "so did you reproduce the paper?" — say **no, and here's why that's the honest answer**:
> reproducing it needs the real LMS datasets, which aren't public. What I built is the deployable
> version of the architecture, with the evaluation protocol reproduced faithfully on data I could
> legally generate.
