import Link from "next/link";
import {
  ArrowLeft,
  BadgeCheck,
  Brain,
  ClipboardList,
  Eye,
  HandHeart,
  Info,
  ShieldQuestion,
  TrendingUp,
} from "lucide-react";

import { ApiUnavailablePanel } from "@/components/api-error";
import { AttentionChart, IndicatorChart, TrajectoryChart } from "@/components/charts";
import { WeekSlider } from "@/components/controls";
import {
  BehindTheScenes,
  ExplainedChart,
  ExplainedMetric,
  PlainSummary,
  WhatIsThis,
} from "@/components/explain";
import { Callout, Card, Chip, EmptyState, RiskBadge, SectionHeading } from "@/components/ui";
import { api, ApiRequestError, ApiUnavailableError, resolveWeek } from "@/lib/api";
import { cn, GROUP_META, humanise, pct, signedPct } from "@/lib/utils";

export const dynamic = "force-dynamic";

type Params = Promise<{ id: string }>;
type SearchParams = Promise<Record<string, string | string[] | undefined>>;

export async function generateMetadata({ params }: { params: Params }) {
  const { id } = await params;
  return { title: decodeURIComponent(id) };
}

export default async function StudentDetailPage({
  params,
  searchParams,
}: {
  params: Params;
  searchParams: SearchParams;
}) {
  const { id } = await params;
  const studentId = decodeURIComponent(id);
  const query = await searchParams;

  try {
    const health = await api.health();
    const week = resolveWeek(query.week, health);
    const [trajectory, explanation] = await Promise.all([
      api.trajectory(studentId),
      api.explanation(studentId, week),
    ]);

    const context = trajectory.student_context;
    const topWeeks = explanation.top_attention_weeks.map((w) => w.week);
    const allIndicators = [
      ...explanation.top_behavioral_indicators,
      ...explanation.protective_indicators,
    ];

    return (
      <div className="animate-rise space-y-8">
        {/* ---------------------------------------------------------------- */}
        <div>
          <Link
            href={`/cohort?week=${week}`}
            className="inline-flex items-center gap-1.5 text-sm text-muted-foreground transition hover:text-foreground"
          >
            <ArrowLeft className="size-3.5" /> Back to cohort
          </Link>
        </div>

        <section className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <h1 className="font-mono text-xl font-semibold tracking-tight sm:text-2xl">
              {studentId}
            </h1>
            <div className="mt-3 flex flex-wrap items-center gap-2">
              <RiskBadge level={explanation.risk_level} probability={explanation.risk_probability} />
              <Chip>{context.course_id}</Chip>
              <Chip>{humanise(context.gender)}</Chip>
              <Chip>{context.age_group.replace(/_/g, " ")}</Chip>
              <Chip>{humanise(context.academic_background)}</Chip>
              <Chip tone={context.split === "test" ? "accent" : "neutral"}>
                {context.split === "test" ? "held-out student" : `${context.split} split`}
              </Chip>
            </div>
          </div>
        </section>

        <Card className="bg-surface-muted/40">
          <WeekSlider week={week} minWeek={health.min_prediction_week} maxWeek={health.num_weeks} />
        </Card>

        {/* ---------------------------------------------------------------- */}
        <PlainSummary
          question={`“Should I reach out to this student, and what would I say?”`}
          answer={`Everything below is based only on weeks 1–${week}. Read it top to bottom: the score, then why the model gave it, then how sure it is, then what you could do.`}
        />

        <section className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <ExplainedMetric
            entry="riskScore"
            value={pct(explanation.risk_probability)}
            reading={`Out of 100 students who behaved like this one, about ${Math.round(
              explanation.risk_probability * 100,
            )} did not finish.`}
          />
          <ExplainedMetric
            entry="confidence"
            value={pct(explanation.confidence_score)}
            reading={
              explanation.confidence_score > 0.85
                ? `The model was run ${health.mc_samples} times and the answers mostly agreed, so this score is stable.`
                : `The model was run ${health.mc_samples} times and the answers scattered, so treat this score with care.`
            }
          />
          <ExplainedMetric
            entry="uncertainty"
            value={`±${explanation.uncertainty_std.toFixed(3)}`}
            reading={`Those repeated runs mostly landed within ${Math.round(
              explanation.uncertainty_std * 100,
            )} percentage points of each other — ${explanation.uncertainty_level} spread.`}
          />
          <ExplainedMetric
            entry="humanReview"
            value={explanation.requires_human_review ? "Recommended" : "Not flagged"}
            accent={cn(
              "text-2xl",
              explanation.requires_human_review
                ? "text-amber-600 dark:text-amber-400"
                : "text-emerald-600 dark:text-emerald-400",
            )}
            reading={
              explanation.review_reason
                ? `The system is asking a person to look, because ${explanation.review_reason}.`
                : "The repeated runs agreed, and the score isn't sitting on the borderline."
            }
          />
        </section>

        {explanation.requires_human_review && (
          <Callout
            tone="warn"
            icon={<ShieldQuestion className="size-4" />}
            title="Advisor review recommended"
          >
            {humanise(explanation.review_reason ?? "")}. Treat this as a prompt to look at the
            student&apos;s situation — not as a conclusion about them.
          </Callout>
        )}

        {/* ---------------------------------------------------------------- */}
        <Card>
          <SectionHeading
            title="The short version"
            description="The same assessment, written out as a teacher would say it."
          />
          <p className="border-l-2 border-accent/40 pl-4 text-[15px] leading-relaxed">
            {explanation.natural_language_explanation}
          </p>
        </Card>

        {/* ---------------------------------------------------------------- */}
        <section className="grid gap-6 lg:grid-cols-[1.5fr_1fr]">
          <ExplainedChart
            title="How this student's risk has moved"
            reading="Each dot is a separate prediction, made using only the weeks up to that point. The shaded band is how much the model wavered — a wide band means unsure, not worse."
            entry="riskScore"
            footnote={`Weeks ${health.min_prediction_week}–${health.num_weeks}. The vertical line marks the week you have selected.`}
          >
            <TrajectoryChart
              weeks={trajectory.weeks}
              probabilities={trajectory.risk_probabilities}
              uncertainties={trajectory.uncertainty_stds}
              threshold={health.decision_threshold}
              highBand={health.high_band}
              selectedWeek={week}
            />
          </ExplainedChart>

          <Card>
            <SectionHeading
              title="Which weeks the model leaned on"
              description="How to read this: taller bars are weeks that counted for more in this particular judgement. This comes straight out of the model — it is the model reporting on itself, not a guess about it."
              action={
                <span className="hidden items-center gap-1.5 text-xs text-muted-foreground sm:flex">
                  <Brain className="size-3.5" />
                </span>
              }
            />
            <AttentionChart
              weights={explanation.attention_weights}
              topWeeks={explanation.attention_is_concentrated ? topWeeks : []}
            />
            {explanation.attention_is_concentrated ? (
              <p className="mt-2 text-xs text-muted-foreground">
                Highlighted:{" "}
                <span className="font-medium text-foreground">
                  {topWeeks.map((w) => `week ${w}`).join(", ")}
                </span>{" "}
                — the periods this assessment rests on most.
              </p>
            ) : (
              <p className="mt-2 text-xs text-muted-foreground">
                <span className="font-medium text-foreground">
                  Attention is effectively uniform here
                </span>{" "}
                (spread {explanation.attention_spread.toFixed(3)} across{" "}
                {explanation.attention_weights.length} weeks). The model is drawing on the whole
                history evenly rather than singling out a week, so no week is highlighted — calling
                one &ldquo;most important&rdquo; would be reading noise. This is a known property of
                the synthetic cohort; see <em>Limitations</em>.
              </p>
            )}
            <WhatIsThis entry="attention" />
          </Card>
        </section>

        {/* ---------------------------------------------------------------- */}
        {explanation.temporal_window_usage.length > 0 && (
          <Card>
            <SectionHeading
              title="How far back the model looked"
              description="HATF learns its own time windows rather than being given a fixed one. These are the weights it chose for this student — a volatile learner gets read through a short window, a slow drifter through a long one."
            />
            <div className="grid gap-4 sm:grid-cols-3">
              {explanation.temporal_window_usage.map((scale) => {
                const share = scale.usage;
                const dominant =
                  scale.usage ===
                  Math.max(...explanation.temporal_window_usage.map((s) => s.usage));
                return (
                  <div
                    key={scale.scale_weeks}
                    className={cn(
                      "rounded-xl border p-4 transition",
                      dominant ? "border-accent/40 bg-accent/5" : "border-border",
                    )}
                  >
                    <div className="flex items-baseline justify-between gap-2">
                      <span className="text-sm font-medium">{scale.label}</span>
                      <span className="text-lg font-semibold tabular-nums">{pct(share)}</span>
                    </div>
                    <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-surface-muted">
                      <div
                        className={cn("h-full rounded-full", dominant ? "bg-accent" : "bg-slate-400")}
                        style={{ width: `${Math.max(2, share * 100)}%` }}
                      />
                    </div>
                    <p className="mt-2 text-xs text-muted-foreground">
                      {scale.scale_weeks === 1
                        ? "Week-to-week swings"
                        : scale.scale_weeks <= 3
                          ? "Short-term shifts"
                          : "Slow, sustained trends"}
                    </p>
                  </div>
                );
              })}
            </div>
          </Card>
        )}

        {/* ---------------------------------------------------------------- */}
        <section>
          <SectionHeading
            title="Which behaviours moved this score"
            description="How to read this: for each signal we replace it with the cohort average, re-run the model, and see how far the score moves. Bars to the right pushed the risk up; bars to the left pulled it down. This shows what the model is sensitive to — it is not a claim that the behaviour caused anything."
          />

          {allIndicators.length === 0 ? (
            <EmptyState title="No individual signal stands out">
              This student&apos;s behaviour is close to the cohort average across every measured
              signal.
            </EmptyState>
          ) : (
            <div className="grid gap-6 lg:grid-cols-2">
              <Card>
                <IndicatorChart indicators={allIndicators} />
              </Card>

              <Card padded={false} className="overflow-hidden">
                <div className="overflow-x-auto">
                  <table className="w-full text-sm">
                    <thead>
                      <tr className="border-b border-border bg-surface-muted/50 text-left text-xs uppercase tracking-wide text-muted-foreground">
                        <th className="px-4 py-3 font-medium">Signal</th>
                        <th className="px-4 py-3 font-medium">This student</th>
                        <th className="px-4 py-3 font-medium">Cohort</th>
                        <th className="px-4 py-3 font-medium">Effect</th>
                      </tr>
                    </thead>
                    <tbody>
                      {allIndicators.map((indicator) => (
                        <tr
                          key={indicator.feature}
                          className="border-b border-border/60 last:border-0"
                        >
                          <td className="px-4 py-3">
                            <p className="font-medium">{indicator.label}</p>
                            <span
                              className={cn(
                                "mt-1 inline-flex rounded-full px-2 py-0.5 text-[10px] font-semibold ring-1 ring-inset",
                                GROUP_META[indicator.group]?.chip,
                              )}
                            >
                              {GROUP_META[indicator.group]?.label}
                            </span>
                          </td>
                          <td className="px-4 py-3 font-semibold tabular-nums">
                            {indicator.observed_display}
                          </td>
                          <td className="px-4 py-3 tabular-nums text-muted-foreground">
                            {indicator.cohort_display}
                          </td>
                          <td
                            className={cn(
                              "px-4 py-3 font-semibold tabular-nums",
                              indicator.impact_on_risk > 0
                                ? "text-rose-600 dark:text-rose-400"
                                : "text-emerald-600 dark:text-emerald-400",
                            )}
                          >
                            {signedPct(indicator.impact_on_risk)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <p className="border-t border-border px-4 py-3 text-xs text-muted-foreground">
                  Values averaged over {allIndicators[0]?.window ?? "the recent window"}.
                </p>
              </Card>
            </div>
          )}
        </section>

        {/* ---------------------------------------------------------------- */}
        <section className="grid gap-6 lg:grid-cols-[1.4fr_1fr]">
          <Card>
            <SectionHeading
              title="Suggested next steps"
              description="Supportive actions an advisor could take this week."
              action={<ClipboardList className="size-4 text-muted-foreground" />}
            />
            <ul className="space-y-3">
              {explanation.recommended_actions.map((action) => (
                <li key={action} className="flex items-start gap-3 text-sm leading-relaxed">
                  <BadgeCheck className="mt-0.5 size-4 shrink-0 text-accent" />
                  <span>{action}</span>
                </li>
              ))}
            </ul>
          </Card>

          <div className="space-y-4">
            <Callout tone="info" icon={<HandHeart className="size-4" />} title="Before you act">
              {explanation.responsible_ai_note}
            </Callout>
            <Callout tone="note" icon={<Info className="size-4" />} title="How this was computed">
              {explanation.method_note}
            </Callout>
          </div>
        </section>

        {/* ---------------------------------------------------------------- */}
        <details className="group rounded-2xl border border-border bg-surface">
          <summary className="flex cursor-pointer items-center gap-2 px-5 py-4 text-sm font-medium">
            <Eye className="size-4 text-muted-foreground" />
            Raw API response
            <code className="ml-1 rounded bg-surface-muted px-2 py-0.5 font-mono text-xs text-muted-foreground">
              GET /students/{studentId}/explanation?week={week}
            </code>
          </summary>
          <pre className="max-h-96 overflow-auto border-t border-border px-5 py-4 text-xs leading-relaxed text-muted-foreground">
            {JSON.stringify(explanation, null, 2)}
          </pre>
        </details>
      </div>
    );
  } catch (error) {
    if (error instanceof ApiUnavailableError) return <ApiUnavailablePanel />;
    if (error instanceof ApiRequestError && error.status === 404) {
      return (
        <EmptyState title="No such student">
          <p>{error.detail}</p>
          <Link
            href="/cohort"
            className="mt-4 inline-block text-sm font-medium text-accent hover:underline"
          >
            Back to the cohort
          </Link>
        </EmptyState>
      );
    }
    throw error;
  }
}
