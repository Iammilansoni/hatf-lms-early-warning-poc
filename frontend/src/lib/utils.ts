import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

import type { RiskLevel } from "./types";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

/* -------------------------------------------------------------------------- */
/* Formatting                                                                 */
/* -------------------------------------------------------------------------- */

export const pct = (value: number, digits = 0) =>
  Number.isFinite(value) ? `${(value * 100).toFixed(digits)}%` : "—";

export const num = (value: number, digits = 3) =>
  Number.isFinite(value) ? value.toFixed(digits) : "—";

export const signedPct = (value: number, digits = 1) =>
  Number.isFinite(value) ? `${value >= 0 ? "+" : ""}${(value * 100).toFixed(digits)}%` : "—";

/* -------------------------------------------------------------------------- */
/* Risk vocabulary                                                            */
/*                                                                            */
/* Deliberately calm. This surface exists to prompt supportive outreach, so    */
/* "high risk" is styled as something to look at, never as an alarm.           */
/* -------------------------------------------------------------------------- */

export const RISK_META: Record<
  RiskLevel,
  { label: string; blurb: string; chip: string; dot: string; bar: string; text: string }
> = {
  low: {
    label: "Low",
    blurb: "Engagement in line with the cohort",
    chip: "bg-emerald-500/10 text-emerald-700 ring-emerald-600/20 dark:text-emerald-300 dark:ring-emerald-400/25",
    dot: "bg-emerald-500",
    bar: "bg-emerald-500",
    text: "text-emerald-700 dark:text-emerald-300",
  },
  medium: {
    label: "Medium",
    blurb: "Some early signs — worth a check-in",
    chip: "bg-amber-500/10 text-amber-700 ring-amber-600/20 dark:text-amber-300 dark:ring-amber-400/25",
    dot: "bg-amber-500",
    bar: "bg-amber-500",
    text: "text-amber-700 dark:text-amber-300",
  },
  high: {
    label: "High",
    blurb: "May benefit from proactive outreach",
    chip: "bg-rose-500/10 text-rose-700 ring-rose-600/20 dark:text-rose-300 dark:ring-rose-400/25",
    dot: "bg-rose-500",
    bar: "bg-rose-500",
    text: "text-rose-700 dark:text-rose-300",
  },
};

/** Hex values for chart marks, which cannot use Tailwind classes. */
export const CHART_COLORS = {
  low: "#10b981",
  medium: "#f59e0b",
  high: "#f43f5e",
  accent: "#6366f1",
  accentSoft: "#a5b4fc",
  teal: "#14b8a6",
  violet: "#8b5cf6",
  neutral: "#94a3b8",
  grid: "#cbd5e1",
} as const;

export const GROUP_META: Record<string, { label: string; chip: string }> = {
  activity: {
    label: "Activity",
    chip: "bg-sky-500/10 text-sky-700 ring-sky-600/20 dark:text-sky-300 dark:ring-sky-400/25",
  },
  assessment: {
    label: "Assessment",
    chip: "bg-violet-500/10 text-violet-700 ring-violet-600/20 dark:text-violet-300 dark:ring-violet-400/25",
  },
  interaction: {
    label: "Interaction",
    chip: "bg-teal-500/10 text-teal-700 ring-teal-600/20 dark:text-teal-300 dark:ring-teal-400/25",
  },
  temporal: {
    label: "Timing",
    chip: "bg-amber-500/10 text-amber-700 ring-amber-600/20 dark:text-amber-300 dark:ring-amber-400/25",
  },
};

export const RESPONSIBLE_AI_BANNER =
  "This system is a decision-support tool. It does not replace human judgement. Risk flags indicate that a student may benefit from timely support and should be reviewed by an educator or advisor.";

/** Turn `age_group` into `Age group` for labels and table headers. */
export const humanise = (value: string) =>
  value.replace(/_/g, " ").replace(/^\w/, (c) => c.toUpperCase());
