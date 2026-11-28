import Link from "next/link";
import { AlertTriangle, ArrowRight, BookOpen, Compass, Sparkles, Users } from "lucide-react";

import { ApiUnavailablePanel } from "@/components/api-error";
import { RiskDistributionChart } from "@/components/charts";
import { BandFilter, ReviewFilter, StudentSearch, WeekSlider } from "@/components/controls";
import { ExplainedChart, ExplainedMetric, PlainSummary, WhatIsThis } from "@/components/explain";
import { Callout, Card, Chip, MetricTile, RiskBadge, RiskBar, SectionHeading } from "@/components/ui";
import { api, ApiUnavailableError, resolveWeek } from "@/lib/api";
import { cn, pct, RISK_META } from "@/lib/utils";
import type { RiskLevel } from "@/lib/types";

export const dynamic = "force-dynamic";

type SearchParams = Promise<Record<string, string | string[] | undefined>>;

export default async function CohortPage({ searchParams }: { searchParams: SearchParams }) {
  const params = await searchParams;

  try {
    const health = await api.health();
    const week = resolveWeek(params.week, health);
    const [cohort, students] = await Promise.all([api.cohort(week), api.students()]);

    const bands = (
      typeof params.band === "string" ? params.band.split(",") : ["high", "medium", "low"]
    ).filter((b): b is RiskLevel => ["high", "medium", "low"].includes(b));
    const reviewOnly = params.review === "1";

    const filtered = cohort.students.filter(
      (s) => bands.includes(s.risk_level) && (!reviewOnly || s.requires_human_review),
    );

    return (
      <div className="animate-rise space-y-8">
        {/* ---------------------------------------------------------------- */}
        <section className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <h1 className="text-2xl font-semibold tracking-tight sm:text-3xl">Cohort overview</h1>
            <p className="mt-1.5 max-w-2xl text-sm text-muted-foreground">
              Who in this cohort might benefit from support this week — and how confident the model
              is about each one.
            </p>
          </div>
          <StudentSearch
            students={students.student_ids}
            demoIds={students.demo_student_ids}
            week={week}
          />
        </section>

        <PlainSummary
          question={`“It's week ${week}. Which of my ${cohort.total_students} students should I be worried about?”`}
          answer="Every student is scored using only what has happened up to the week you pick below. The list at the bottom is sorted so the students most worth a conversation are at the top. Nothing here decides anything — it decides what to look at first."
        >
          <Link
            href="/learn"
            className="inline-flex items-center gap-1.5 text-sm font-medium text-accent hover:underline"
          >
            <BookOpen className="size-3.5" />
            New here? The 8-step walkthrough explains every number on this page
            <ArrowRight className="size-3.5" />
          </Link>
        </PlainSummary>

        <Card className="bg-surface-muted/40">
          <WeekSlider
            week={week}
            minWeek={health.min_prediction_week}
            maxWeek={health.num_weeks}
          />
        </Card>

        {/* ---------------------------------------------------------------- */}
        <section className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <MetricTile
            label="Students in the cohort"
            value={cohort.total_students.toLocaleString()}
            hint="All invented. No real student data is used anywhere in this project."
          />
          <ExplainedMetric
            entry="riskScore"
            label="Average risk this week"
            value={pct(cohort.average_risk)}
            reading={`Averaged across everyone. Roughly ${Math.round(
              cohort.average_risk * 100,
            )} in every 100 students show a pattern resembling those who didn't finish.`}
          />
          <ExplainedMetric
            entry="riskBand"
            label="Worth reaching out to"
            value={cohort.high_risk_count.toLocaleString()}
            accent={RISK_META.high.text}
            reading={`${cohort.high_risk_count} students are in the high band — clearly past the flag point. This is a prompt to look, never a verdict.`}
          />
          <ExplainedMetric
            entry="humanReview"
            label="System isn't sure about"
            value={cohort.review_count.toLocaleString()}
            accent="text-amber-600 dark:text-amber-400"
            reading={`For these ${cohort.review_count} students the system is explicitly saying "don't act on me alone" — either its repeated runs disagreed, or the score sits right on the borderline.`}
          />
        </section>

        {/* ---------------------------------------------------------------- */}
        <section className="grid gap-6 lg:grid-cols-[1.6fr_1fr]">
          <Card>
            <SectionHeading
              title={`How the whole cohort is spread out at week ${week}`}
              description="How to read this: each bar counts the students whose risk falls in that range. Most sit on the left, which is what a healthy cohort looks like. Everyone right of the dashed line would appear on a teacher's list."
            />
            <RiskDistributionChart
              probabilities={cohort.students.map((s) => s.risk_probability)}
              threshold={health.decision_threshold}
              highBand={health.high_band}
            />
            <p className="mt-2 text-xs text-muted-foreground">
              Every score here uses weeks 1–{week} only.
            </p>
          </Card>

          <Card>
            <SectionHeading
              title="Risk bands"
              description="A traffic light, so nobody has to read percentages. “Medium” always means “this student would be flagged”."
            />
            <div className="space-y-4">
              {(["high", "medium", "low"] as RiskLevel[]).map((level) => {
                const count = cohort[`${level}_risk_count` as const] as number;
                const share = count / Math.max(cohort.total_students, 1);
                return (
                  <div key={level}>
                    <div className="mb-1.5 flex items-baseline justify-between gap-2">
                      <RiskBadge level={level} size="sm" />
                      <span className="text-sm font-semibold tabular-nums">
                        {count.toLocaleString()}{" "}
                        <span className="font-normal text-muted-foreground">({pct(share)})</span>
                      </span>
                    </div>
                    <div className="h-2 overflow-hidden rounded-full bg-surface-muted">
                      <div
                        className={cn("h-full rounded-full", RISK_META[level].bar)}
                        style={{ width: `${Math.max(1, share * 100)}%` }}
                      />
                    </div>
                    <p className="mt-1 text-xs text-muted-foreground">{RISK_META[level].blurb}</p>
                  </div>
                );
              })}
            </div>

            <div className="mt-5 space-y-1.5 border-t border-border pt-4 text-xs text-muted-foreground">
              <p className="flex justify-between">
                <span>Flagged from</span>
                <span className="font-semibold tabular-nums text-foreground">
                  {pct(health.decision_threshold)} risk
                </span>
              </p>
              <p className="flex justify-between">
                <span>“High” starts at</span>
                <span className="font-semibold tabular-nums text-foreground">
                  {pct(health.high_band)} risk
                </span>
              </p>
              <p className="flex justify-between">
                <span>Times each score is re-checked</span>
                <span className="font-semibold tabular-nums text-foreground">
                  {health.mc_samples}
                </span>
              </p>
              <WhatIsThis entry="decisionThreshold" label="Why flag from there and not 50%?" />
            </div>
          </Card>
        </section>

        {/* ---------------------------------------------------------------- */}
        {students.demo_student_ids.length > 0 && (
          <Callout tone="info" icon={<Compass className="size-4" />} title="Two-minute demo path">
            <p>
              Open{" "}
              {students.demo_student_ids.slice(0, 3).map((id, i) => (
                <span key={id}>
                  {i > 0 && ", "}
                  <Link
                    href={`/students/${encodeURIComponent(id)}?week=${week}`}
                    className="font-mono text-xs font-semibold text-accent underline-offset-4 hover:underline"
                  >
                    {id}
                  </Link>
                </span>
              ))}{" "}
              to walk through a high, medium and low risk case — each with its own trajectory,
              attention map and recommended actions.
            </p>
          </Callout>
        )}

        {/* ---------------------------------------------------------------- */}
        <section>
          <SectionHeading
            title="Students who may benefit from support"
            description="Sorted by risk. Open any row for the reasoning behind the score."
            action={
              <div className="flex flex-wrap items-center gap-2">
                <BandFilter active={bands} />
                <ReviewFilter active={reviewOnly} />
              </div>
            }
          />

          <Card padded={false} className="overflow-hidden">
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-border bg-surface-muted/50 text-left text-xs uppercase tracking-wide text-muted-foreground">
                    <th className="px-4 py-3 font-medium">Student</th>
                    <th className="px-4 py-3 font-medium">Risk</th>
                    <th className="px-4 py-3 font-medium">Band</th>
                    <th className="hidden px-4 py-3 font-medium md:table-cell">Confidence</th>
                    <th className="hidden px-4 py-3 font-medium lg:table-cell">Course</th>
                    <th className="hidden px-4 py-3 font-medium lg:table-cell">Split</th>
                    <th className="px-4 py-3 font-medium" />
                  </tr>
                </thead>
                <tbody>
                  {filtered.slice(0, 100).map((student) => (
                    <tr
                      key={student.student_id}
                      className="group border-b border-border/60 transition last:border-0 hover:bg-surface-muted/50"
                    >
                      <td className="px-4 py-3">
                        <Link
                          href={`/students/${encodeURIComponent(student.student_id)}?week=${week}`}
                          className="font-mono text-xs font-medium hover:text-accent"
                        >
                          {student.student_id}
                        </Link>
                        {student.requires_human_review && (
                          <span
                            className="ml-2 inline-flex items-center gap-1 text-[10px] font-semibold text-amber-600 dark:text-amber-400"
                            title="Model is unsure, or the score sits near the threshold"
                          >
                            <AlertTriangle className="size-3" /> review
                          </span>
                        )}
                      </td>
                      <td className="w-48 px-4 py-3">
                        <RiskBar value={student.risk_probability} level={student.risk_level} />
                      </td>
                      <td className="px-4 py-3">
                        <RiskBadge level={student.risk_level} size="sm" />
                      </td>
                      <td className="hidden px-4 py-3 tabular-nums text-muted-foreground md:table-cell">
                        {pct(student.confidence_score)}
                      </td>
                      <td className="hidden px-4 py-3 text-muted-foreground lg:table-cell">
                        <Chip>{student.course_id}</Chip>
                      </td>
                      <td className="hidden px-4 py-3 text-muted-foreground lg:table-cell">
                        <Chip tone={student.split === "test" ? "accent" : "neutral"}>
                          {student.split}
                        </Chip>
                      </td>
                      <td className="px-4 py-3 text-right">
                        <Link
                          href={`/students/${encodeURIComponent(student.student_id)}?week=${week}`}
                          className="inline-flex items-center gap-1 text-xs font-medium text-muted-foreground opacity-0 transition group-hover:opacity-100 hover:text-accent"
                        >
                          Open <ArrowRight className="size-3" />
                        </Link>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {filtered.length === 0 && (
              <p className="px-4 py-10 text-center text-sm text-muted-foreground">
                No students match these filters.
              </p>
            )}
          </Card>

          <p className="mt-3 flex items-center gap-1.5 text-xs text-muted-foreground">
            <Users className="size-3.5" />
            Showing {Math.min(filtered.length, 100).toLocaleString()} of{" "}
            {filtered.length.toLocaleString()} matching students. <Sparkles className="size-3" />{" "}
            <span>
              <code className="font-mono">split</code> shows whether a student was seen during
              training — the demo students are all held out.
            </span>
          </p>
        </section>
      </div>
    );
  } catch (error) {
    if (error instanceof ApiUnavailableError) return <ApiUnavailablePanel />;
    throw error;
  }
}
