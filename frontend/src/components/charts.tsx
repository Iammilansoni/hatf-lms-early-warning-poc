"use client";

/**
 * Recharts visualisations.
 *
 * Chart choices favour a non-technical reader: bars for comparison, one line
 * with a shaded uncertainty band for trajectories, and an explicit reference
 * line wherever a threshold is being applied — a score means nothing without
 * showing where the cut-off sits.
 */

import {
  Area,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ComposedChart,
  Legend,
  Line,
  ReferenceArea,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { ReactNode } from "react";

import { CHART_COLORS, pct } from "@/lib/utils";
import type { ClassificationMetrics, GroupMetrics, RiskLevel } from "@/lib/types";

const AXIS = {
  stroke: "var(--muted-foreground)",
  fontSize: 12,
  tickLine: false,
} as const;

function ChartTooltip({ children }: { children: ReactNode }) {
  return (
    <div className="rounded-lg border border-border bg-surface px-3 py-2 text-xs shadow-lg">
      {children}
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Cohort risk distribution                                                   */
/* -------------------------------------------------------------------------- */

export function RiskDistributionChart({
  probabilities,
  threshold,
  highBand,
}: {
  probabilities: number[];
  threshold: number;
  highBand: number;
}) {
  const bins = 20;
  const data = Array.from({ length: bins }, (_, i) => {
    const start = i / bins;
    return {
      start,
      label: `${Math.round(start * 100)}–${Math.round(((i + 1) / bins) * 100)}%`,
      count: probabilities.filter((p) => p >= start && p < (i + 1) / bins).length,
    };
  });
  // The final bin is closed on the right so a perfect 1.0 is not dropped.
  data[bins - 1].count = probabilities.filter((p) => p >= (bins - 1) / bins).length;

  const bandOf = (start: number): RiskLevel =>
    start >= highBand ? "high" : start >= threshold ? "medium" : "low";

  return (
    <ResponsiveContainer width="100%" height={260}>
      <BarChart data={data} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
        <CartesianGrid vertical={false} stroke={CHART_COLORS.grid} strokeOpacity={0.3} />
        <XAxis dataKey="label" {...AXIS} interval={3} axisLine={false} />
        <YAxis {...AXIS} axisLine={false} allowDecimals={false} />
        <Tooltip
          cursor={{ fill: "var(--surface-muted)" }}
          content={({ active, payload }) =>
            active && payload?.length ? (
              <ChartTooltip>
                <p className="font-medium">{payload[0].payload.label} risk</p>
                <p className="text-muted-foreground">{payload[0].value} students</p>
              </ChartTooltip>
            ) : null
          }
        />
        <ReferenceLine
          x={data.find((d) => d.start >= threshold - 1e-9)?.label}
          stroke="var(--foreground)"
          strokeDasharray="4 4"
          label={{
            value: `flag ≥ ${pct(threshold)}`,
            position: "insideTopRight",
            fontSize: 11,
            fill: "var(--muted-foreground)",
          }}
        />
        <Bar dataKey="count" radius={[4, 4, 0, 0]}>
          {data.map((entry) => (
            <Cell key={entry.label} fill={CHART_COLORS[bandOf(entry.start)]} fillOpacity={0.85} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

/* -------------------------------------------------------------------------- */
/* Student risk trajectory                                                    */
/* -------------------------------------------------------------------------- */

export function TrajectoryChart({
  weeks,
  probabilities,
  uncertainties,
  threshold,
  highBand,
  selectedWeek,
}: {
  weeks: number[];
  probabilities: number[];
  uncertainties: number[];
  threshold: number;
  highBand: number;
  selectedWeek?: number;
}) {
  const data = weeks.map((week, i) => ({
    week,
    risk: probabilities[i],
    // Recharts stacks an Area from a [low, high] tuple, which draws the
    // ±1 SD band without a second series.
    band: [
      Math.max(0, probabilities[i] - uncertainties[i]),
      Math.min(1, probabilities[i] + uncertainties[i]),
    ] as [number, number],
  }));

  return (
    <ResponsiveContainer width="100%" height={300}>
      <ComposedChart data={data} margin={{ top: 8, right: 12, left: -18, bottom: 0 }}>
        <CartesianGrid vertical={false} stroke={CHART_COLORS.grid} strokeOpacity={0.3} />
        <ReferenceArea y1={highBand} y2={1} fill={CHART_COLORS.high} fillOpacity={0.05} />
        <ReferenceArea y1={threshold} y2={highBand} fill={CHART_COLORS.medium} fillOpacity={0.05} />
        <XAxis dataKey="week" {...AXIS} axisLine={false} />
        <YAxis
          {...AXIS}
          axisLine={false}
          domain={[0, 1]}
          tickFormatter={(v: number) => `${Math.round(v * 100)}%`}
        />
        <Tooltip
          content={({ active, payload, label }) =>
            active && payload?.length ? (
              <ChartTooltip>
                <p className="font-medium">Week {label}</p>
                <p className="text-muted-foreground">
                  Risk {pct(payload[0].payload.risk, 1)} · ±
                  {(payload[0].payload.band[1] - payload[0].payload.risk).toFixed(3)}
                </p>
              </ChartTooltip>
            ) : null
          }
        />
        <ReferenceLine
          y={threshold}
          stroke="var(--foreground)"
          strokeDasharray="4 4"
          label={{
            value: `flag ≥ ${pct(threshold)}`,
            position: "insideBottomLeft",
            fontSize: 11,
            fill: "var(--muted-foreground)",
          }}
        />
        {selectedWeek !== undefined && (
          <ReferenceLine x={selectedWeek} stroke={CHART_COLORS.accent} strokeWidth={1.5} />
        )}
        <Area
          dataKey="band"
          stroke="none"
          fill={CHART_COLORS.accent}
          fillOpacity={0.14}
          isAnimationActive={false}
        />
        <Line
          type="monotone"
          dataKey="risk"
          stroke={CHART_COLORS.accent}
          strokeWidth={2.5}
          dot={{ r: 3.5, strokeWidth: 0, fill: CHART_COLORS.accent }}
          activeDot={{ r: 5.5 }}
        />
      </ComposedChart>
    </ResponsiveContainer>
  );
}

/* -------------------------------------------------------------------------- */
/* Attention over weeks                                                       */
/* -------------------------------------------------------------------------- */

export function AttentionChart({
  weights,
  topWeeks,
}: {
  weights: { week: number; weight: number }[];
  topWeeks: number[];
}) {
  return (
    <ResponsiveContainer width="100%" height={220}>
      <BarChart data={weights} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
        <CartesianGrid vertical={false} stroke={CHART_COLORS.grid} strokeOpacity={0.3} />
        <XAxis dataKey="week" {...AXIS} axisLine={false} />
        <YAxis
          {...AXIS}
          axisLine={false}
          tickFormatter={(v: number) => `${Math.round(v * 100)}%`}
        />
        <Tooltip
          cursor={{ fill: "var(--surface-muted)" }}
          content={({ active, payload, label }) =>
            active && payload?.length ? (
              <ChartTooltip>
                <p className="font-medium">Week {label}</p>
                <p className="text-muted-foreground">
                  {pct(Number(payload[0].value), 1)} of the model&apos;s attention
                </p>
              </ChartTooltip>
            ) : null
          }
        />
        <Bar dataKey="weight" radius={[4, 4, 0, 0]}>
          {weights.map((entry) => (
            <Cell
              key={entry.week}
              fill={topWeeks.includes(entry.week) ? CHART_COLORS.accent : CHART_COLORS.neutral}
              fillOpacity={topWeeks.includes(entry.week) ? 0.95 : 0.45}
            />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

/* -------------------------------------------------------------------------- */
/* Behavioural indicator impact                                               */
/* -------------------------------------------------------------------------- */

export function IndicatorChart({
  indicators,
}: {
  indicators: { label: string; impact_on_risk: number }[];
}) {
  const data = [...indicators].sort((a, b) => a.impact_on_risk - b.impact_on_risk);

  return (
    <ResponsiveContainer width="100%" height={Math.max(200, data.length * 42)}>
      <BarChart data={data} layout="vertical" margin={{ top: 4, right: 16, left: 8, bottom: 4 }}>
        <CartesianGrid horizontal={false} stroke={CHART_COLORS.grid} strokeOpacity={0.3} />
        <XAxis
          type="number"
          {...AXIS}
          axisLine={false}
          tickFormatter={(v: number) => `${v > 0 ? "+" : ""}${Math.round(v * 100)}%`}
        />
        <YAxis type="category" dataKey="label" {...AXIS} axisLine={false} width={150} />
        <Tooltip
          cursor={{ fill: "var(--surface-muted)" }}
          content={({ active, payload }) =>
            active && payload?.length ? (
              <ChartTooltip>
                <p className="font-medium">{payload[0].payload.label}</p>
                <p className="text-muted-foreground">
                  Moves risk by {pct(Number(payload[0].value), 1)} when replaced with the cohort
                  average
                </p>
              </ChartTooltip>
            ) : null
          }
        />
        <ReferenceLine x={0} stroke="var(--muted-foreground)" />
        <Bar dataKey="impact_on_risk" radius={4}>
          {data.map((entry) => (
            <Cell
              key={entry.label}
              fill={entry.impact_on_risk > 0 ? CHART_COLORS.high : CHART_COLORS.low}
              fillOpacity={0.85}
            />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

/* -------------------------------------------------------------------------- */
/* Week-wise performance                                                      */
/* -------------------------------------------------------------------------- */

export function WeekwiseChart({ weeks }: { weeks: Record<string, ClassificationMetrics> }) {
  const data = Object.values(weeks)
    .sort((a, b) => (a.week ?? 0) - (b.week ?? 0))
    .map((m) => ({
      week: m.week,
      "ROC-AUC": m.auc_roc,
      F1: m.f1_score,
      Precision: m.precision,
      Recall: m.recall,
    }));

  const series = [
    { key: "ROC-AUC", color: CHART_COLORS.accent },
    { key: "F1", color: CHART_COLORS.teal },
    { key: "Precision", color: CHART_COLORS.violet },
    { key: "Recall", color: CHART_COLORS.medium },
  ];

  return (
    <ResponsiveContainer width="100%" height={320}>
      <ComposedChart data={data} margin={{ top: 8, right: 12, left: -18, bottom: 0 }}>
        <CartesianGrid vertical={false} stroke={CHART_COLORS.grid} strokeOpacity={0.3} />
        <XAxis dataKey="week" {...AXIS} axisLine={false} />
        <YAxis {...AXIS} axisLine={false} domain={[0, 1]} />
        <Tooltip
          content={({ active, payload, label }) =>
            active && payload?.length ? (
              <ChartTooltip>
                <p className="mb-1 font-medium">Week {label}</p>
                {payload.map((entry) => (
                  <p key={entry.name} className="flex justify-between gap-4">
                    <span style={{ color: entry.color }}>{entry.name}</span>
                    <span className="tabular-nums">{Number(entry.value).toFixed(3)}</span>
                  </p>
                ))}
              </ChartTooltip>
            ) : null
          }
        />
        <Legend
          iconType="plainline"
          wrapperStyle={{ fontSize: 12, paddingTop: 8 }}
        />
        {series.map(({ key, color }) => (
          <Line
            key={key}
            type="monotone"
            dataKey={key}
            stroke={color}
            strokeWidth={key === "ROC-AUC" ? 2.75 : 1.75}
            dot={{ r: 2.5, strokeWidth: 0, fill: color }}
          />
        ))}
      </ComposedChart>
    </ResponsiveContainer>
  );
}

/* -------------------------------------------------------------------------- */
/* Fairness: one metric across the groups of an attribute                     */
/* -------------------------------------------------------------------------- */

export function GroupMetricChart({
  groups,
  metric,
  reference,
}: {
  groups: Record<string, GroupMetrics>;
  metric: keyof GroupMetrics;
  reference?: number;
}) {
  const data = Object.entries(groups)
    .filter(([, stats]) => Number.isFinite(stats[metric] as number))
    .map(([name, stats]) => ({
      name: name.replace(/_/g, " "),
      value: stats[metric] as number,
      reliable: stats.reliable,
      n: stats.n,
    }));

  if (!data.length) {
    return <p className="py-8 text-center text-sm text-muted-foreground">No comparable groups.</p>;
  }

  return (
    <ResponsiveContainer width="100%" height={230}>
      <BarChart data={data} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
        <CartesianGrid vertical={false} stroke={CHART_COLORS.grid} strokeOpacity={0.3} />
        <XAxis dataKey="name" {...AXIS} axisLine={false} interval={0} />
        <YAxis
          {...AXIS}
          axisLine={false}
          domain={[0, 1]}
          tickFormatter={(v: number) => `${Math.round(v * 100)}%`}
        />
        <Tooltip
          cursor={{ fill: "var(--surface-muted)" }}
          content={({ active, payload }) =>
            active && payload?.length ? (
              <ChartTooltip>
                <p className="font-medium">{payload[0].payload.name}</p>
                <p className="text-muted-foreground">
                  {pct(Number(payload[0].value), 1)} · n={payload[0].payload.n}
                </p>
                {!payload[0].payload.reliable && (
                  <p className="mt-1 text-amber-600">Below the reliability cut-off</p>
                )}
              </ChartTooltip>
            ) : null
          }
        />
        {reference !== undefined && Number.isFinite(reference) && (
          <ReferenceLine
            y={reference}
            stroke="var(--foreground)"
            strokeDasharray="4 4"
            label={{
              value: "cohort overall",
              position: "insideTopLeft",
              fontSize: 11,
              fill: "var(--muted-foreground)",
            }}
          />
        )}
        <Bar dataKey="value" radius={[4, 4, 0, 0]}>
          {data.map((entry) => (
            <Cell
              key={entry.name}
              fill={entry.reliable ? CHART_COLORS.accent : CHART_COLORS.neutral}
              fillOpacity={entry.reliable ? 0.9 : 0.45}
            />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

/* -------------------------------------------------------------------------- */
/* Uncertainty: confidence vs observed accuracy                               */
/* -------------------------------------------------------------------------- */

export function CalibrationChart({
  buckets,
}: {
  buckets: { bucket: string; count: number; mean_confidence: number; observed_accuracy: number }[];
}) {
  const data = buckets.filter((b) => b.count > 0 && Number.isFinite(b.observed_accuracy));

  if (!data.length) {
    return (
      <p className="py-8 text-center text-sm text-muted-foreground">
        Not enough predictions to bucket.
      </p>
    );
  }

  return (
    <ResponsiveContainer width="100%" height={280}>
      <ComposedChart data={data} margin={{ top: 8, right: 12, left: -18, bottom: 0 }}>
        <CartesianGrid vertical={false} stroke={CHART_COLORS.grid} strokeOpacity={0.3} />
        <XAxis dataKey="bucket" {...AXIS} axisLine={false} />
        <YAxis
          {...AXIS}
          axisLine={false}
          domain={[0, 1]}
          tickFormatter={(v: number) => `${Math.round(v * 100)}%`}
        />
        <Tooltip
          cursor={{ fill: "var(--surface-muted)" }}
          content={({ active, payload, label }) =>
            active && payload?.length ? (
              <ChartTooltip>
                <p className="mb-1 font-medium">Confidence {label}</p>
                <p className="text-muted-foreground">
                  Observed accuracy {pct(payload[0].payload.observed_accuracy, 1)}
                </p>
                <p className="text-muted-foreground">
                  Stated confidence {pct(payload[0].payload.mean_confidence, 1)} · n=
                  {payload[0].payload.count}
                </p>
              </ChartTooltip>
            ) : null
          }
        />
        <Legend iconType="plainline" wrapperStyle={{ fontSize: 12, paddingTop: 8 }} />
        <Bar
          dataKey="observed_accuracy"
          name="Observed accuracy"
          fill={CHART_COLORS.accent}
          fillOpacity={0.85}
          radius={[4, 4, 0, 0]}
        />
        <Line
          type="monotone"
          dataKey="mean_confidence"
          name="Stated confidence"
          stroke={CHART_COLORS.medium}
          strokeWidth={2}
          strokeDasharray="5 4"
          dot={{ r: 3, strokeWidth: 0, fill: CHART_COLORS.medium }}
        />
      </ComposedChart>
    </ResponsiveContainer>
  );
}

/* -------------------------------------------------------------------------- */
/* Uncertainty distribution                                                   */
/* -------------------------------------------------------------------------- */

export function UncertaintyHistogram({
  values,
  reviewThreshold,
}: {
  values: number[];
  reviewThreshold: number;
}) {
  const max = Math.max(reviewThreshold * 2, ...values, 0.01);
  const bins = 24;
  const data = Array.from({ length: bins }, (_, i) => {
    const start = (i / bins) * max;
    const end = ((i + 1) / bins) * max;
    return {
      start,
      label: start.toFixed(3),
      count: values.filter((v) => v >= start && v < end).length,
      flagged: start >= reviewThreshold,
    };
  });

  return (
    <ResponsiveContainer width="100%" height={260}>
      <BarChart data={data} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
        <CartesianGrid vertical={false} stroke={CHART_COLORS.grid} strokeOpacity={0.3} />
        <XAxis dataKey="label" {...AXIS} axisLine={false} interval={4} />
        <YAxis {...AXIS} axisLine={false} allowDecimals={false} />
        <Tooltip
          cursor={{ fill: "var(--surface-muted)" }}
          content={({ active, payload }) =>
            active && payload?.length ? (
              <ChartTooltip>
                <p className="font-medium">± {payload[0].payload.label}</p>
                <p className="text-muted-foreground">{payload[0].value} predictions</p>
                {payload[0].payload.flagged && (
                  <p className="mt-1 text-amber-600">Escalated for human review</p>
                )}
              </ChartTooltip>
            ) : null
          }
        />
        <ReferenceLine
          x={data.find((d) => d.start >= reviewThreshold)?.label}
          stroke="var(--foreground)"
          strokeDasharray="4 4"
          label={{
            value: "review threshold",
            position: "insideTopRight",
            fontSize: 11,
            fill: "var(--muted-foreground)",
          }}
        />
        <Bar dataKey="count" radius={[4, 4, 0, 0]}>
          {data.map((entry) => (
            <Cell
              key={entry.label}
              fill={entry.flagged ? CHART_COLORS.medium : CHART_COLORS.violet}
              fillOpacity={0.85}
            />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}
