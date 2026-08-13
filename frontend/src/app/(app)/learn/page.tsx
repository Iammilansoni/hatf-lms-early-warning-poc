import Link from "next/link";
import { ArrowRight, BookOpen } from "lucide-react";

import { ApiUnavailablePanel } from "@/components/api-error";
import { AttentionChart, IndicatorChart, TrajectoryChart } from "@/components/charts";
import {
  BehindTheScenes,
  ExplainedChart,
  ExplainedMetric,
  Step,
  WhatIsThis,
} from "@/components/explain";
import { Callout, Card, Chip, RiskBadge, SectionHeading } from "@/components/ui";
import { api, ApiUnavailableError } from "@/lib/api";
import { cn, num, pct } from "@/lib/utils";

export const dynamic = "force-dynamic";
export const metadata = { title: "Start here" };

const DEMO_WEEK = 5;

const STEPS = [
  { id: "problem", label: "The problem" },
  { id: "data", label: "What we know" },
  { id: "score", label: "The score" },
  { id: "why", label: "Why this student" },
  { id: "sure", label: "How sure" },
  { id: "fair", label: "Is it fair" },
  { id: "good", label: "Is it any good" },
  { id: "recap", label: "Recap" },
];

export default async function LearnPage() {
  try {
    const health = await api.health();
    const students = await api.students();
    const studentId =
      students.demo_student_ids.find((id) => id.includes("high")) ?? students.student_ids[0];

    const [timeline, trajectory, explanation, metrics, fairness] = await Promise.all([
      api.timeline(studentId),
      api.trajectory(studentId),
      api.explanation(studentId, DEMO_WEEK),
      api.metrics(),
      api.fairness(),
    ]);

    const overall = metrics.overall.pooled_all_weeks;
    const ci = metrics.overall.confidence_intervals_95;
    const uncertainty = metrics.uncertainty;
    const weeks = metrics.weekwise.weeks;
    const firstWeek = Math.min(...Object.values(weeks).map((w) => w.week ?? 99));
    const lastWeek = Math.max(...Object.values(weeks).map((w) => w.week ?? 0));

    // A few raw signals in real units, for "what the model actually sees".
    const shown = ["login_count", "assignment_submissions", "forum_posts", "quiz_avg_score"];
    const sample = shown
      .map((name) => timeline.features.find((f) => f.feature === name))
      .filter((f): f is NonNullable<typeof f> => Boolean(f));

    const topIndicator = explanation.top_behavioral_indicators[0];
    const dominantWindow = [...explanation.temporal_window_usage].sort(
      (a, b) => b.usage - a.usage,
    )[0];

    return (
      <div className="animate-rise">
        {/* ============================================================== */}
        <header className="mx-auto max-w-3xl text-center">
          <Chip tone="accent" className="mb-4">
            <BookOpen className="size-3" /> Start here
          </Chip>
          <h1 className="text-3xl font-semibold tracking-tight sm:text-4xl">
            How this works, one step at a time
          </h1>
          <p className="mx-auto mt-4 max-w-2xl text-base leading-relaxed text-muted-foreground">
            Eight short steps that walk through the whole system using one real student. Every
            number is explained where it appears — nothing here assumes you know what a model is.
          </p>
        </header>

        {/* Sticky step nav ------------------------------------------------ */}
        <nav className="sticky top-[73px] z-30 -mx-4 mt-10 border-y border-border bg-background/90 px-4 py-2 backdrop-blur sm:-mx-6 sm:px-6">
          <ol className="flex gap-1 overflow-x-auto text-xs">
            {STEPS.map((step, i) => (
              <li key={step.id}>
                <a
                  href={`#${step.id}`}
                  className="flex items-center gap-1.5 whitespace-nowrap rounded-lg px-2.5 py-1.5 font-medium text-muted-foreground transition hover:bg-surface-muted hover:text-foreground"
                >
                  <span className="text-[10px] opacity-60">{i + 1}</span>
                  {step.label}
                </a>
              </li>
            ))}
          </ol>
        </nav>

        <div className="mx-auto mt-12 max-w-4xl space-y-16">
          {/* ============================================================ 1 */}
          <Step
            id="problem"
            number={1}
            title="The problem we're solving"
            question="Why does this system need to exist at all?"
          >
            <Card>
              <p className="text-[15px] leading-relaxed">
                Online courses lose a lot of students — often a third or more never finish. The
                frustrating part is that the warning signs are usually{" "}
                <strong>already in the system</strong>: someone stopped logging in, stopped handing
                work in, went quiet in the discussion forum.
              </p>
              <p className="mt-3 text-[15px] leading-relaxed">
                Nobody is watching those signals week by week, so the problem gets noticed at the
                exam — far too late to help.
              </p>
              <p className="mt-3 text-[15px] leading-relaxed font-medium">
                So the problem isn&apos;t missing data. It&apos;s that nobody is looking at it in
                time. This system does the looking.
              </p>
            </Card>

            <Callout tone="note" title="What it is, in one sentence">
              Every week it scores each student, explains the score, says how confident it is, and
              suggests what a teacher could do next.
            </Callout>
          </Step>

          {/* ============================================================ 2 */}
          <Step
            id="data"
            number={2}
            title="What the system knows about a student"
            question="What goes in? Where does the information come from?"
          >
            <Card>
              <p className="text-[15px] leading-relaxed">
                Every week, for every student, the system records{" "}
                <strong>{timeline.features.length} numbers</strong> describing what they did. They
                fall into four groups:
              </p>

              <div className="mt-4 grid gap-3 sm:grid-cols-2">
                {[
                  ["Activity", "How much they did", "logins, minutes on the site, pages viewed"],
                  ["Assessment", "How their work is going", "quiz scores, work handed in, late, missed"],
                  ["Interaction", "Whether they're connected to others", "forum posts, replies, asking peers for help"],
                  ["Timing", "When they work, not how much", "study times all over the place, weekend cramming"],
                ].map(([name, what, examples]) => (
                  <div key={name} className="rounded-xl border border-border p-3.5">
                    <p className="text-sm font-semibold">{name}</p>
                    <p className="mt-0.5 text-xs font-medium text-muted-foreground">{what}</p>
                    <p className="mt-1.5 text-xs text-muted-foreground">e.g. {examples}</p>
                  </div>
                ))}
              </div>
            </Card>

            <Card>
              <SectionHeading
                title={`Here is a real student: ${studentId}`}
                description={`Four of their signals, week by week, in real units — this is exactly what the model is handed.`}
              />
              <div className="overflow-x-auto">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="border-b border-border text-left text-xs uppercase tracking-wide text-muted-foreground">
                      <th className="py-2 pr-4 font-medium">Signal</th>
                      {timeline.weeks.map((w) => (
                        <th key={w} className="px-2 py-2 text-center font-medium">
                          wk {w}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {sample.map((feature) => (
                      <tr key={feature.feature} className="border-b border-border/60 last:border-0">
                        <td className="py-2.5 pr-4 font-medium">{feature.label}</td>
                        {feature.weekly_values.map((value, i) => {
                          const cohort = feature.cohort_weekly_average[i];
                          const below = value < cohort * 0.6;
                          return (
                            <td
                              key={i}
                              className={cn(
                                "px-2 py-2.5 text-center tabular-nums",
                                i >= DEMO_WEEK && "opacity-30",
                                below && i < DEMO_WEEK && "font-semibold text-rose-600 dark:text-rose-400",
                              )}
                              title={`Cohort average this week: ${cohort}`}
                            >
                              {value}
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="mt-3 text-xs text-muted-foreground">
                Faded columns are weeks <strong>after</strong> the prediction point — the model is
                not allowed to see them. Red numbers are well below the cohort average for that
                week.
              </p>
              <WhatIsThis entry="noPeeking" label="Why are later weeks hidden?" />
            </Card>

            <BehindTheScenes title="Where does this data come from?">
              <p>
                It is <strong>entirely invented</strong>. 500 fake students are simulated over 8
                weeks — some steady, some drifting away slowly, some vanishing suddenly, some
                struggling early then recovering.
              </p>
              <p className="mt-2">
                Crucially, the simulation decides <em>who dropped out</em> based on how they
                behaved, plus a large amount of deliberate randomness. That randomness means two
                students with identical behaviour can still end differently — like real life.
                Without it the problem would be trivially easy and every result would be a lie.
              </p>
            </BehindTheScenes>
          </Step>

          {/* ============================================================ 3 */}
          <Step
            id="score"
            number={3}
            title="The score, and what it actually means"
            question="You pick a student and a week. What comes back, and how do you read it?"
          >
            <Card className="border-accent/25 bg-accent/[0.03]">
              <p className="text-xs font-semibold uppercase tracking-wide text-accent">
                Your input
              </p>
              <p className="mt-2 text-[15px]">
                Student <code className="rounded bg-surface-muted px-1.5 py-0.5 font-mono text-sm">{studentId}</code>{" "}
                &nbsp;·&nbsp; Week{" "}
                <code className="rounded bg-surface-muted px-1.5 py-0.5 font-mono text-sm">{DEMO_WEEK}</code>
              </p>
              <p className="mt-2 text-sm text-muted-foreground">
                Meaning: <em>&ldquo;It is currently week {DEMO_WEEK}. Based only on what has
                happened so far, how worried should I be about this student?&rdquo;</em>
              </p>
            </Card>

            <div className="grid gap-4 sm:grid-cols-2">
              <ExplainedMetric
                entry="riskScore"
                value={pct(explanation.risk_probability)}
                reading={`Out of 100 students who behaved like this one, about ${Math.round(
                  explanation.risk_probability * 100,
                )} did not finish the course.`}
              />
              <Card className="flex flex-col">
                <p className="text-xs font-medium uppercase tracking-wide text-muted-foreground">
                  Risk band
                </p>
                <div className="mt-2.5">
                  <RiskBadge level={explanation.risk_level} />
                </div>
                <p className="mt-3 text-sm leading-relaxed text-foreground/90">
                  {explanation.risk_level === "high"
                    ? "Above the flag line with a wide margin — this student would appear near the top of a teacher's list."
                    : explanation.risk_level === "medium"
                      ? "Above the flag line — this student would appear on a teacher's list."
                      : "Below the flag line — engagement looks like the rest of the cohort."}
                </p>
                <WhatIsThis entry="riskBand" label="How are the bands decided?" />
              </Card>
            </div>

            <Callout tone="warn" title="The most important thing on this page">
              A risk score describes <strong>a pattern of behaviour</strong>, not a person. It does
              not say this student <em>will</em> drop out. It says their engagement resembles
              students who did — which is a reason to have a conversation, nothing more.
            </Callout>

            <ExplainedChart
              title="The same student, scored every week"
              reading={`Each dot is a separate prediction made using only the weeks up to that point. The shaded band is how much the model wavers. The dashed line is the flag point at ${pct(health.decision_threshold)}.`}
              entry="decisionThreshold"
            >
              <TrajectoryChart
                weeks={trajectory.weeks}
                probabilities={trajectory.risk_probabilities}
                uncertainties={trajectory.uncertainty_stds}
                threshold={health.decision_threshold}
                highBand={health.high_band}
                selectedWeek={DEMO_WEEK}
              />
            </ExplainedChart>

            <BehindTheScenes title="How the number is produced">
              <ol className="ml-4 list-decimal space-y-1.5">
                <li>Pull this student&apos;s weeks 1–{DEMO_WEEK}. Later weeks are unreachable.</li>
                <li>Put every signal on a common scale, so no single big number dominates.</li>
                <li>
                  The model reads the weeks in order: convolutions catch sudden changes, an LSTM
                  tracks the longer trend, attention decides which weeks matter.
                </li>
                <li>It outputs a raw number.</li>
                <li>
                  That number is <strong>calibrated</strong> — corrected so that &ldquo;60%&rdquo;
                  really does correspond to 60 out of 100. Without this step the ranking is right
                  but the percentage is meaningless.
                </li>
              </ol>
            </BehindTheScenes>
          </Step>

          {/* ============================================================ 4 */}
          <Step
            id="why"
            number={4}
            title="Why this student got that score"
            question="A number alone is useless. What is the reasoning behind it?"
          >
            <Card>
              <p className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
                The system&apos;s own explanation
              </p>
              <p className="mt-2 border-l-2 border-accent/40 pl-4 text-[15px] leading-relaxed">
                {explanation.natural_language_explanation}
              </p>
            </Card>

            {topIndicator && (
              <ExplainedChart
                title="Which behaviours moved the score"
                reading={`Bars to the right pushed the risk up; bars to the left pulled it down. For example, "${topIndicator.label}" moved this student's risk by ${pct(Math.abs(topIndicator.impact_on_risk), 1)}.`}
                entry="behaviouralSignal"
                footnote="This is a sensitivity measure — how much the model's output depends on a signal. It is not a claim that the signal caused anything."
              >
                <IndicatorChart
                  indicators={[
                    ...explanation.top_behavioral_indicators,
                    ...explanation.protective_indicators,
                  ]}
                />
              </ExplainedChart>
            )}

            <div className="grid gap-4 lg:grid-cols-2">
              <ExplainedChart
                title="Which weeks the model leaned on"
                reading="Taller bars are weeks that mattered more to this particular judgement."
                entry="attention"
              >
                <AttentionChart
                  weights={explanation.attention_weights}
                  topWeeks={explanation.top_attention_weeks.map((w) => w.week)}
                />
              </ExplainedChart>

              <Card>
                <h3 className="text-base font-semibold tracking-tight">
                  How far back the model looked
                </h3>
                <p className="mt-1 text-sm leading-relaxed text-muted-foreground">
                  <span className="font-medium text-foreground">How to read this: </span>
                  the model decides for itself whether to judge a student on recent swings or a
                  long slow trend. For this student it leaned most on the{" "}
                  <strong>{dominantWindow?.label ?? "—"}</strong>.
                </p>
                <div className="mt-4 space-y-3">
                  {explanation.temporal_window_usage.map((scale) => (
                    <div key={scale.scale_weeks}>
                      <div className="flex items-baseline justify-between text-sm">
                        <span>{scale.label}</span>
                        <span className="font-semibold tabular-nums">{pct(scale.usage)}</span>
                      </div>
                      <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-surface-muted">
                        <div
                          className="h-full rounded-full bg-accent"
                          style={{ width: `${Math.max(2, scale.usage * 100)}%` }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
                <WhatIsThis entry="timeWindow" />
              </Card>
            </div>

            <Card>
              <SectionHeading
                title="What a teacher could actually do"
                description="The point of the whole system. A score with no suggested action is just anxiety."
              />
              <ul className="space-y-2">
                {explanation.recommended_actions.map((action) => (
                  <li key={action} className="flex gap-2.5 text-sm leading-relaxed">
                    <span className="mt-1.5 size-1.5 shrink-0 rounded-full bg-accent" />
                    {action}
                  </li>
                ))}
              </ul>
            </Card>

            <BehindTheScenes title="How “why” is worked out">
              <p>
                For each of the {timeline.features.length} signals: take that one signal, replace it
                with the cohort average, and run the model again. If the risk drops a lot, that
                signal was doing a lot of work.
              </p>
              <p className="mt-2">
                This <strong>asks the model</strong> rather than telling a story about the data —
                which is why it can be trusted as a description of the model&apos;s reasoning, even
                though it says nothing about cause and effect in the real world.
              </p>
            </BehindTheScenes>
          </Step>

          {/* ============================================================ 5 */}
          <Step
            id="sure"
            number={5}
            title="How sure is it?"
            question="Every model is sometimes wrong. Does this one admit it?"
          >
            <div className="grid gap-4 sm:grid-cols-2">
              <ExplainedMetric
                entry="confidence"
                value={pct(explanation.confidence_score)}
                reading={`The model was run 30 times with small random changes. ${
                  explanation.confidence_score > 0.85
                    ? "The runs mostly agreed, so this score is stable."
                    : "The runs disagreed noticeably, so treat this score with care."
                }`}
              />
              <ExplainedMetric
                entry="humanReview"
                value={explanation.requires_human_review ? "Recommended" : "Not flagged"}
                accent={
                  explanation.requires_human_review
                    ? "text-amber-600 dark:text-amber-400"
                    : "text-emerald-600 dark:text-emerald-400"
                }
                reading={
                  explanation.requires_human_review
                    ? `The system is asking a person to look, because ${explanation.review_reason}.`
                    : "The repeated runs agreed and the score isn't sitting on the borderline."
                }
              />
            </div>

            <Callout tone="info" title="Why a system that says “I don't know” is better">
              Across all held-out students, <strong>{pct(uncertainty.share_flagged_for_review, 0)}</strong>{" "}
              of predictions are handed to a human rather than acted on directly. That isn&apos;t a
              defect being tolerated — it&apos;s the safest behaviour available. A model that never
              expresses doubt gets trusted most in exactly the cases where it should be trusted
              least.
            </Callout>

            <ExplainedMetric
              entry="calibration"
              value={num(uncertainty.expected_calibration_error)}
              reading={`When the system says "60%", the real figure is off by about ${Math.round(
                uncertainty.expected_calibration_error * 100,
              )} percentage points on average. Small enough that the percentages can be read literally.`}
            />
          </Step>

          {/* ============================================================ 6 */}
          <Step
            id="fair"
            number={6}
            title="Is it fair?"
            question="Does it treat every group of students the same way?"
          >
            <Card>
              <p className="text-[15px] leading-relaxed">
                A system like this can quietly go wrong by flagging one group far more often than
                another. So fairness is <strong>measured and published</strong>, in three different
                ways, including where the answer is unflattering.
              </p>
            </Card>

            <div className="grid gap-4 sm:grid-cols-2">
              <ExplainedMetric
                entry="counterfactual"
                value={fairness.individual_fairness?.counterfactual.max_prediction_change === 0 ? "0.000" : num(fairness.individual_fairness?.counterfactual.max_prediction_change ?? NaN)}
                accent="text-emerald-600 dark:text-emerald-400"
                reading="We secretly rewrote every student's gender, age group and subject to every possible value and re-ran the model. Not a single score changed — those details never reach the model."
              />
              <ExplainedMetric
                entry="consistency"
                value={pct(fairness.individual_fairness?.consistency ?? NaN, 1)}
                reading="Students who behaved almost identically get almost the same score, even when their demographics differ."
              />
            </div>

            <ExplainedMetric
              entry="demographicParity"
              value={num(fairness.summary.worst_demographic_parity_difference)}
              reading={`The biggest gap between two groups in how often they get flagged is ${Math.round(
                fairness.summary.worst_demographic_parity_difference * 100,
              )} percentage points, in "${fairness.summary.attribute_with_largest_parity_gap?.replace(/_/g, " ")}". Whether that is unfair depends on whether the groups genuinely differ — which is why the real dropout rate is shown alongside it on the Fairness page.`}
            />

            <Callout tone="warn" title="Something we built that didn't work">
              We added a mechanism during training meant to shrink these gaps. We measured it. It
              changed them by <strong>exactly zero</strong>. That result is published in the
              repository rather than removed — a fairness feature nobody measures is decoration.
            </Callout>
          </Step>

          {/* ============================================================ 7 */}
          <Step
            id="good"
            number={7}
            title="Is it any good?"
            question="How well does it actually work, and compared to what?"
          >
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
              <ExplainedMetric
                entry="rocAuc"
                value={num(overall.auc_roc)}
                reading={`Given one student who dropped out and one who didn't, it correctly identifies the riskier of the two about ${Math.round(
                  overall.auc_roc * 100,
                )}% of the time.`}
              />
              <ExplainedMetric
                entry="recall"
                value={num(overall.recall)}
                reading={`Of the students who really did drop out, it caught about ${Math.round(
                  overall.recall * 100,
                )}% of them.`}
              />
              <ExplainedMetric
                entry="precision"
                value={num(overall.precision)}
                reading={`Of the students it flagged, about ${Math.round(
                  overall.precision * 100,
                )}% really did drop out. The rest got an unnecessary check-in.`}
              />
            </div>

            <Callout tone="note" title="Why precision is lower than recall — on purpose">
              We deliberately tuned the system to catch more struggling students, accepting more
              false alarms in exchange. Missing someone who needed help is a real harm; an
              unnecessary friendly email costs five minutes.
              <WhatIsThis entry="tradeOff" label="More on this trade-off" />
            </Callout>

            <ExplainedMetric
              entry="confidenceInterval"
              value={`${num(ci.auc_roc.lower, 2)} – ${num(ci.auc_roc.upper, 2)}`}
              label="The honest range"
              reading={`We only tested on ${fairness.n_evaluated} students, so the true score is somewhere in this range rather than exactly ${num(overall.auc_roc)}. The width of that range is part of the result.`}
            />

            <Card>
              <SectionHeading
                title="Does it get better the more it sees?"
                description="This is the whole point of an early-warning system, so it's worth checking."
              />
              <div className="flex flex-wrap items-center gap-6">
                <div>
                  <p className="text-xs uppercase tracking-wide text-muted-foreground">
                    At week {firstWeek}
                  </p>
                  <p className="mt-1 text-3xl font-semibold tabular-nums">
                    {num(weeks[`week_${firstWeek}`]?.auc_roc ?? NaN, 2)}
                  </p>
                  <p className="mt-1 text-xs text-muted-foreground">
                    Only {firstWeek} weeks of behaviour to go on
                  </p>
                </div>
                <ArrowRight className="size-5 text-muted-foreground" />
                <div>
                  <p className="text-xs uppercase tracking-wide text-muted-foreground">
                    By week {lastWeek}
                  </p>
                  <p className="mt-1 text-3xl font-semibold tabular-nums text-accent">
                    {num(weeks[`week_${lastWeek}`]?.auc_roc ?? NaN, 2)}
                  </p>
                  <p className="mt-1 text-xs text-muted-foreground">The full picture</p>
                </div>
              </div>
              <p className="mt-4 text-sm leading-relaxed text-muted-foreground">
                It is <strong>already useful at week {firstWeek}</strong> and improves as the course
                runs — which is exactly the shape you want. A system that only works at the end is
                useless, because the student has already gone.
              </p>
            </Card>

            {metrics.baselines && (
              <Callout tone="warn" title="We checked whether ours is actually the best. It isn't.">
                We trained {metrics.baselines.summary.ranking_by_auc.length} models the same way on
                the same students. The best was{" "}
                <strong>{metrics.baselines.summary.ranking_by_auc[0]}</strong>, not ours.
                <p className="mt-2">
                  We published the table anyway, because a comparison you only show when you win
                  isn&apos;t a comparison. Ours still ships — it&apos;s the only one that also
                  explains itself, and everything on step 4 depends on that.
                </p>
                <WhatIsThis entry="baselines" label="Why does ours not win?" />
              </Callout>
            )}
          </Step>

          {/* ============================================================ 8 */}
          <Step
            id="recap"
            number={8}
            title="The whole thing in one picture"
            question="How do the pieces connect?"
          >
            <Card padded={false}>
              <pre className="overflow-x-auto p-5 font-mono text-[11px] leading-relaxed text-muted-foreground sm:text-xs">
{`YOU pick a student and a week
  |
  v
The website asks the API for that student's risk
  |
  v
The API loads only weeks 1..t          <-- later weeks unreachable
  |
  v
Signals are put on a common scale
  |
  v
The model reads the weeks:
    catch sudden changes -> track the longer trend
      -> decide which weeks matter -> produce a raw number
  |
  v
Run it 30 times with small random changes    <-- confidence comes from here
  |
  v
Average them, then correct the scale so 60% really means 60%
  |
  v
Ask "why?": remove each signal in turn, see what moves
  |
  v
Write it in English, pick suggested actions
  |
  v
YOU SEE a score, a reason, a confidence level and a next step`}
              </pre>
            </Card>

            <div className="grid gap-4 sm:grid-cols-3">
              {[
                ["What it does", "Scores every student every week, and explains each score."],
                ["Why it exists", "The warning signs are already in the data; nobody is watching them in time."],
                ["Why it's useful", "It turns 500 students into a short, explained list a teacher can act on today."],
              ].map(([title, body]) => (
                <Card key={title}>
                  <p className="text-sm font-semibold">{title}</p>
                  <p className="mt-1.5 text-sm leading-relaxed text-muted-foreground">{body}</p>
                </Card>
              ))}
            </div>

            <Card className="border-accent/25 bg-accent/[0.04]">
              <p className="text-sm font-semibold">Now go and use it</p>
              <p className="mt-1.5 text-sm leading-relaxed text-muted-foreground">
                You know what every number means. The rest of the site is the same information, laid
                out for daily use rather than for learning.
              </p>
              <div className="mt-4 flex flex-wrap gap-2">
                {[
                  ["/", "Cohort overview"],
                  [`/students/${encodeURIComponent(studentId)}?week=${DEMO_WEEK}`, "This student in full"],
                  ["/fairness", "Fairness & accuracy"],
                  ["/research", "The research behind it"],
                ].map(([href, label]) => (
                  <Link
                    key={href}
                    href={href}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-accent px-3.5 py-2 text-sm font-medium text-white transition hover:opacity-90"
                  >
                    {label} <ArrowRight className="size-3.5" />
                  </Link>
                ))}
              </div>
            </Card>
          </Step>
        </div>
      </div>
    );
  } catch (error) {
    if (error instanceof ApiUnavailableError) return <ApiUnavailablePanel />;
    throw error;
  }
}
