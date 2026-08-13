import { Scale, Target, TrendingUp } from "lucide-react";

import { ApiUnavailablePanel } from "@/components/api-error";
import { CalibrationChart, GroupMetricChart, WeekwiseChart } from "@/components/charts";
import {
  ExplainedChart,
  ExplainedMetric,
  PlainSummary,
  WhatIsThis,
} from "@/components/explain";
import { Callout, Card, Chip, MetricTile, SectionHeading, StatRow } from "@/components/ui";
import { api, ApiUnavailableError } from "@/lib/api";
import { cn, humanise, num, pct } from "@/lib/utils";

export const dynamic = "force-dynamic";
export const metadata = { title: "Fairness & Uncertainty" };

type SearchParams = Promise<Record<string, string | string[] | undefined>>;

export default async function FairnessPage({ searchParams }: { searchParams: SearchParams }) {
  const params = await searchParams;

  try {
    const [metrics, fairness, health] = await Promise.all([
      api.metrics(),
      api.fairness(),
      api.health(),
    ]);

    const attributeNames = Object.keys(fairness.attributes);
    const selected =
      typeof params.attribute === "string" && attributeNames.includes(params.attribute)
        ? params.attribute
        : (fairness.summary.attribute_with_largest_parity_gap ?? attributeNames[0]);
    const report = fairness.attributes[selected];

    const overall = metrics.overall.pooled_all_weeks;
    const ci = metrics.overall.confidence_intervals_95;
    const uncertainty = metrics.uncertainty;

    return (
      <div className="animate-rise space-y-10">
        <section>
          <h1 className="text-2xl font-semibold tracking-tight sm:text-3xl">
            How good is it, and is it fair?
          </h1>
          <p className="mt-1.5 max-w-3xl text-sm text-muted-foreground">
            Two questions you should ask of any system like this before trusting it.
          </p>
        </section>

        <PlainSummary
          question="“Should I trust this thing, and does it treat everyone the same?”"
          answer="Every number on this page was measured on students the model was never allowed to learn from — that's the only honest way to test it. Nothing here is hard-coded; it is all recomputed each time the model is retrained, including the results that are unflattering."
        />

        {/* ================================================================ */}
        <section>
          <SectionHeading
            title="How early does this become useful?"
            description="How to read this: each point is the system's accuracy if you stopped and judged students at that week, using nothing after it. The lines rise because more of the course has happened. What matters is that they start high enough to be useful — a system that only works at the end is useless, because the student has already gone."
            action={<TrendingUp className="size-4 text-muted-foreground" />}
          />

          <div className="mb-5 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            <ExplainedMetric
              entry="rocAuc"
              value={num(overall.auc_roc)}
              reading={`Show it one student who dropped out and one who didn't: it correctly picks the riskier of the two about ${Math.round(
                overall.auc_roc * 100,
              )}% of the time. A coin flip would be 0.50.`}
            />
            <ExplainedMetric
              entry="recall"
              value={num(overall.recall)}
              reading={`Of the students who really did drop out, it caught about ${Math.round(
                overall.recall * 100,
              )}% of them — and missed the rest.`}
            />
            <ExplainedMetric
              entry="precision"
              value={num(overall.precision)}
              reading={`Of the students it flagged, about ${Math.round(
                overall.precision * 100,
              )}% really did drop out. The others got an unnecessary check-in.`}
            />
          </div>

          <div className="mb-5 grid gap-4 sm:grid-cols-2">
            <ExplainedMetric
              entry="confidenceInterval"
              label="The honest range on that first number"
              value={`${num(ci.auc_roc.lower, 2)} – ${num(ci.auc_roc.upper, 2)}`}
              reading={`We tested on only ${fairness.n_evaluated} students, so the true score sits somewhere in this range rather than exactly at ${num(overall.auc_roc)}. The width is part of the result.`}
            />
            <ExplainedMetric
              entry="tradeOff"
              label="Why precision is lower than recall"
              value="On purpose"
              reading="We tuned it to catch more struggling students, accepting more false alarms. Missing someone who needed help is a real harm; an unnecessary friendly email costs five minutes."
            />
          </div>

          <Card>
            <WeekwiseChart weeks={metrics.weekwise.weeks} />
          </Card>

          <Card padded={false} className="mt-4 overflow-hidden">
            <div className="border-b border-border px-5 py-3">
              <p className="text-sm font-semibold">The same numbers, week by week</p>
              <p className="mt-0.5 text-xs text-muted-foreground">
                A chart is easy to skim but hard to check. Each row is a prediction made using only
                the weeks up to that point.
              </p>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-border bg-surface-muted/50 text-left text-xs uppercase tracking-wide text-muted-foreground">
                    <th className="px-5 py-2.5 font-medium">Week</th>
                    <th className="px-4 py-2.5 text-right font-medium">ROC-AUC</th>
                    <th className="px-4 py-2.5 text-right font-medium">F1</th>
                    <th className="px-4 py-2.5 text-right font-medium">Precision</th>
                    <th className="px-4 py-2.5 text-right font-medium">Recall</th>
                    <th className="px-5 py-2.5 text-right font-medium">Flagged</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.values(metrics.weekwise.weeks)
                    .sort((a, b) => (a.week ?? 0) - (b.week ?? 0))
                    .map((w) => (
                      <tr key={w.week} className="border-b border-border/60 last:border-0">
                        <td className="px-5 py-2.5 font-medium">Week {w.week}</td>
                        <td className="px-4 py-2.5 text-right font-semibold tabular-nums">
                          {num(w.auc_roc)}
                        </td>
                        <td className="px-4 py-2.5 text-right tabular-nums">{num(w.f1_score)}</td>
                        <td className="px-4 py-2.5 text-right tabular-nums text-muted-foreground">
                          {num(w.precision)}
                        </td>
                        <td className="px-4 py-2.5 text-right tabular-nums text-muted-foreground">
                          {num(w.recall)}
                        </td>
                        <td className="px-5 py-2.5 text-right tabular-nums text-muted-foreground">
                          {pct(w.positive_rate)}
                        </td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </div>
            <p className="border-t border-border px-5 py-3 text-xs text-muted-foreground">
              &ldquo;Flagged&rdquo; is the share of the cohort that would appear on a teacher&apos;s
              list that week. It grows as the course runs because more students have had time to
              fall behind.
            </p>
          </Card>

          <Callout tone="note" icon={<Target className="size-4" />} className="mt-4">
            {metrics.overall.confidence_interval_note}
          </Callout>
        </section>

        {/* ================================================================ */}
        <section>
          <SectionHeading
            title="Fairness across groups"
            description="Measured at the final course week so each student is counted exactly once."
            action={<Scale className="size-4 text-muted-foreground" />}
          />

          <div className="mb-5 grid gap-4 sm:grid-cols-2">
            <ExplainedMetric
              entry="demographicParity"
              label="Biggest flag-rate gap between groups"
              value={num(fairness.summary.worst_demographic_parity_difference)}
              reading={`One group gets flagged about ${Math.round(
                fairness.summary.worst_demographic_parity_difference * 100,
              )} percentage points more often than another, in "${humanise(
                String(fairness.summary.attribute_with_largest_parity_gap),
              )}". Compare it with the real dropout rates below before calling it unfair.`}
            />
            <ExplainedMetric
              entry="equalisedOdds"
              label="Biggest gap in who it gets wrong"
              value={num(fairness.summary.worst_equalized_odds_difference)}
              reading="How unevenly the system's mistakes fall across groups. You can flag every group equally often and still make all your errors on one of them — this is the number that catches that."
            />
          </div>

          <div className="mb-4 flex flex-wrap items-center gap-2">
            {attributeNames.map((name) => (
              <a
                key={name}
                href={`/fairness?attribute=${name}`}
                className={cn(
                  "rounded-full px-3.5 py-1.5 text-sm font-medium ring-1 ring-inset transition",
                  name === selected
                    ? "bg-accent/12 text-accent ring-accent/25"
                    : "bg-surface text-muted-foreground ring-border hover:text-foreground",
                )}
              >
                {humanise(name)}
              </a>
            ))}
          </div>

          <Card className="mb-5">
            <div className="grid gap-x-6 sm:grid-cols-2 lg:grid-cols-3">
              <StatRow
                label="Demographic parity difference"
                value={num(report.demographic_parity_difference)}
              />
              <StatRow label="Parity ratio" value={num(report.demographic_parity_ratio)} />
              <StatRow
                label="Equalised-odds ratio"
                value={num(report.equalized_odds_ratio)}
              />
              <StatRow label="TPR gap" value={num(report.equalized_odds_tpr_difference)} />
              <StatRow label="FPR gap" value={num(report.equalized_odds_fpr_difference)} />
              <StatRow label="TPR ratio" value={num(report.equalized_odds_tpr_ratio)} />
            </div>
            <p className="mt-2 text-xs text-muted-foreground">
              Differences are best at 0.0; ratios are best at 1.0. Both scales are shown because the
              paper states equalised odds as a ratio.
            </p>
            <p className="mt-3 text-xs text-muted-foreground">
              Gaps computed over {report.gaps_computed_over} — {report.n_reliable_groups} of{" "}
              {report.n_groups} groups have at least {fairness.min_group_size} students. Faded bars
              are groups too small to be statistically reliable.
            </p>
          </Card>

          <div className="grid gap-6 lg:grid-cols-3">
            <Card>
              <SectionHeading title="Flag rate by group" />
              <GroupMetricChart
                groups={report.groups}
                metric="positive_prediction_rate"
                reference={fairness.overall_positive_prediction_rate}
              />
            </Card>
            <Card>
              <SectionHeading title="True positive rate" />
              <GroupMetricChart groups={report.groups} metric="true_positive_rate" />
            </Card>
            <Card>
              <SectionHeading title="False positive rate" />
              <GroupMetricChart groups={report.groups} metric="false_positive_rate" />
            </Card>
          </div>

          <Card className="mt-6">
            <SectionHeading
              title="Actual dropout rate by group"
              description="The ground truth the model is trying to match. A flag-rate gap that mirrors a base-rate gap is a different situation from one that does not."
            />
            <GroupMetricChart
              groups={report.groups}
              metric="base_rate"
              reference={fairness.overall_base_rate}
            />
          </Card>

          <Card padded={false} className="mt-6 overflow-hidden">
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-border bg-surface-muted/50 text-left text-xs uppercase tracking-wide text-muted-foreground">
                    <th className="px-4 py-3 font-medium">Group</th>
                    <th className="px-4 py-3 font-medium">n</th>
                    <th className="px-4 py-3 font-medium">Flag rate</th>
                    <th className="px-4 py-3 font-medium">Actual rate</th>
                    <th className="px-4 py-3 font-medium">TPR</th>
                    <th className="px-4 py-3 font-medium">FPR</th>
                    <th className="px-4 py-3 font-medium">F1</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(report.groups).map(([name, stats]) => (
                    <tr key={name} className="border-b border-border/60 last:border-0">
                      <td className="px-4 py-3">
                        <span className="font-medium">{name.replace(/_/g, " ")}</span>
                        {!stats.reliable && (
                          <Chip className="ml-2">too small to be reliable</Chip>
                        )}
                      </td>
                      <td className="px-4 py-3 tabular-nums text-muted-foreground">{stats.n}</td>
                      <td className="px-4 py-3 tabular-nums">{pct(stats.positive_prediction_rate, 1)}</td>
                      <td className="px-4 py-3 tabular-nums text-muted-foreground">
                        {pct(stats.base_rate, 1)}
                      </td>
                      <td className="px-4 py-3 tabular-nums">{num(stats.true_positive_rate, 2)}</td>
                      <td className="px-4 py-3 tabular-nums">{num(stats.false_positive_rate, 2)}</td>
                      <td className="px-4 py-3 tabular-nums">{num(stats.f1_score, 2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>

          {fairness.individual_fairness?.counterfactual && (
            <Card className="mt-6">
              <SectionHeading
                title="Individual fairness"
                description="The paper's third criterion, alongside demographic parity and equalised odds: similar students should be treated similarly."
              />
              <div className="grid gap-6 md:grid-cols-2">
                <div>
                  <p className="text-3xl font-semibold tabular-nums">
                    {pct(fairness.individual_fairness.consistency, 1)}
                  </p>
                  <p className="mt-1 text-sm font-medium">Consistency</p>
                  <p className="mt-1 text-xs leading-relaxed text-muted-foreground">
                    How closely each student&apos;s score matches their{" "}
                    {fairness.individual_fairness.k} nearest neighbours in{" "}
                    <strong>behaviour space</strong> — demographics are deliberately excluded from
                    the distance, so two students who behave alike but differ demographically are
                    neighbours by construction.
                  </p>
                </div>
                <div>
                  <p
                    className={cn(
                      "text-3xl font-semibold tabular-nums",
                      fairness.individual_fairness.counterfactual.satisfied
                        ? "text-emerald-600 dark:text-emerald-400"
                        : "text-rose-600 dark:text-rose-400",
                    )}
                  >
                    {fairness.individual_fairness.counterfactual.max_prediction_change.toExponential(1)}
                  </p>
                  <p className="mt-1 text-sm font-medium">
                    Counterfactual change{" "}
                    {fairness.individual_fairness.counterfactual.satisfied && "· satisfied"}
                  </p>
                  <p className="mt-1 text-xs leading-relaxed text-muted-foreground">
                    Largest change in any student&apos;s score when a demographic field is rewritten
                    to every possible value. {fairness.individual_fairness.counterfactual.note}
                  </p>
                </div>
              </div>
            </Card>
          )}

          <div className="mt-5 grid gap-4 lg:grid-cols-2">
            <Callout tone="note" title="Reading these numbers">
              {fairness.interpretation_note}
            </Callout>
            <Callout tone="info" icon={<Scale className="size-4" />} title="How fairness is handled">
              Sensitive attributes are{" "}
              <strong>
                {String(fairness.context.sensitive_attributes_in_model) === "true"
                  ? "used as"
                  : "excluded from"}
              </strong>{" "}
              model inputs, and an in-batch demographic-parity penalty is applied during training
              with weight λ = {String(fairness.context.fairness_lambda)}. Excluding an attribute does
              not make a model fair — correlated behaviour still carries the signal — which is
              exactly why these numbers are measured and published rather than assumed.
            </Callout>
          </div>
        </section>

        {/* ================================================================ */}
        <section>
          <SectionHeading
            title="Uncertainty &amp; calibration"
            description="A single probability tells an advisor what the model thinks but not how firmly. When repeated stochastic passes disagree, the system says so instead of presenting a confident-looking number it cannot support."
          />

          <div className="mb-5 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            <ExplainedMetric
              entry="confidence"
              label="Average confidence"
              value={pct(uncertainty.mean_confidence, 1)}
              reading={`Each score is produced ${uncertainty.mc_samples} times with small random changes. On average those runs agree this closely.`}
            />
            <ExplainedMetric
              entry="calibration"
              value={num(uncertainty.expected_calibration_error)}
              reading={`When the system says "60%", the true figure is off by about ${Math.round(
                uncertainty.expected_calibration_error * 100,
              )} percentage points on average — close enough that the percentages can be read literally.`}
            />
            <ExplainedMetric
              entry="humanReview"
              label="Handed to a human instead"
              value={pct(uncertainty.share_flagged_for_review, 1)}
              reading={`For this share of predictions the system declines to stand behind its own answer — ${pct(
                uncertainty.share_flagged_high_uncertainty,
                0,
              )} because its runs disagreed, ${pct(
                uncertainty.share_flagged_borderline,
                0,
              )} because the score sat on the borderline.`}
            />
          </div>

          <div className="grid gap-6 lg:grid-cols-[1.2fr_1fr]">
            <Card>
              <SectionHeading
                title="Does higher confidence mean higher accuracy?"
                description="If the uncertainty estimate is doing its job, the bars should rise from left to right and track the dashed line."
              />
              <CalibrationChart buckets={uncertainty.confidence_buckets} />
            </Card>

            <Card>
              <SectionHeading title="Calibration and review policy" />
              <dl>
                <StatRow
                  label="Platt slope"
                  value={num(metrics.training.calibration.slope, 3)}
                />
                <StatRow
                  label="Platt intercept"
                  value={num(metrics.training.calibration.intercept, 3)}
                />
                <StatRow
                  label="Validation ECE before"
                  value={num(metrics.training.calibration.validation_ece_before)}
                />
                <StatRow
                  label="Validation ECE after"
                  value={num(metrics.training.calibration.validation_ece_after)}
                />
                <StatRow
                  label="Review threshold (std)"
                  value={num(health.uncertainty_review_threshold, 2)}
                />
                <StatRow
                  label="Uncertainty · dropped out"
                  value={`±${num(uncertainty.uncertainty_by_outcome.dropout, 3)}`}
                />
                <StatRow
                  label="Uncertainty · retained"
                  value={`±${num(uncertainty.uncertainty_by_outcome.retained, 3)}`}
                />
              </dl>
              <p className="mt-3 text-xs text-muted-foreground">
                {metrics.training.calibration.note}
              </p>
            </Card>
          </div>
        </section>
      </div>
    );
  } catch (error) {
    if (error instanceof ApiUnavailableError) return <ApiUnavailablePanel />;
    throw error;
  }
}
