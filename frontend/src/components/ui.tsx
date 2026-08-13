/**
 * Small, unstyled-by-default primitives used across the dashboard.
 *
 * Hand-rolled rather than pulled from a component library: the surface is small,
 * and keeping it here means the whole design system is one readable file.
 */

import type { ReactNode } from "react";

import { cn, pct, RISK_META } from "@/lib/utils";
import type { RiskLevel } from "@/lib/types";

/* -------------------------------------------------------------------------- */

export function Card({
  children,
  className,
  padded = true,
}: {
  children: ReactNode;
  className?: string;
  padded?: boolean;
}) {
  return (
    <div
      className={cn(
        "rounded-2xl border border-border bg-surface shadow-sm shadow-slate-900/5",
        padded && "p-5",
        className,
      )}
    >
      {children}
    </div>
  );
}

export function SectionHeading({
  title,
  description,
  action,
  className,
}: {
  title: string;
  description?: string;
  action?: ReactNode;
  className?: string;
}) {
  return (
    <div className={cn("mb-4 flex items-start justify-between gap-4", className)}>
      <div>
        <h2 className="text-base font-semibold tracking-tight">{title}</h2>
        {description && (
          <p className="mt-1 max-w-3xl text-sm text-muted-foreground">{description}</p>
        )}
      </div>
      {action}
    </div>
  );
}

/* -------------------------------------------------------------------------- */

export function MetricTile({
  label,
  value,
  hint,
  accent,
  trend,
}: {
  label: string;
  value: ReactNode;
  hint?: string;
  accent?: string;
  trend?: ReactNode;
}) {
  return (
    <Card className="flex flex-col justify-between gap-2">
      <p className="text-xs font-medium uppercase tracking-wide text-muted-foreground">{label}</p>
      <p className={cn("text-3xl font-semibold tabular-nums tracking-tight", accent)}>{value}</p>
      {trend}
      {hint && <p className="text-xs leading-relaxed text-muted-foreground">{hint}</p>}
    </Card>
  );
}

/* -------------------------------------------------------------------------- */

export function RiskBadge({
  level,
  probability,
  size = "md",
}: {
  level: RiskLevel;
  probability?: number;
  size?: "sm" | "md";
}) {
  const meta = RISK_META[level];
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1.5 rounded-full font-semibold ring-1 ring-inset",
        meta.chip,
        size === "sm" ? "px-2 py-0.5 text-xs" : "px-3 py-1 text-sm",
      )}
    >
      <span className={cn("size-1.5 rounded-full", meta.dot)} aria-hidden />
      {meta.label}
      {probability !== undefined && (
        <span className="tabular-nums opacity-80">· {pct(probability)}</span>
      )}
    </span>
  );
}

export function Chip({
  children,
  className,
  tone = "neutral",
}: {
  children: ReactNode;
  className?: string;
  tone?: "neutral" | "accent";
}) {
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-xs font-medium ring-1 ring-inset",
        tone === "accent"
          ? "bg-indigo-500/10 text-indigo-700 ring-indigo-600/20 dark:text-indigo-300 dark:ring-indigo-400/25"
          : "bg-surface-muted text-muted-foreground ring-border",
        className,
      )}
    >
      {children}
    </span>
  );
}

/* -------------------------------------------------------------------------- */

export function RiskBar({ value, level }: { value: number; level: RiskLevel }) {
  return (
    <div className="flex items-center gap-2">
      <div className="h-1.5 w-full min-w-16 overflow-hidden rounded-full bg-surface-muted">
        <div
          className={cn("h-full rounded-full transition-all", RISK_META[level].bar)}
          style={{ width: `${Math.max(2, Math.min(100, value * 100))}%` }}
        />
      </div>
      <span className="w-11 shrink-0 text-right text-xs font-semibold tabular-nums">
        {pct(value)}
      </span>
    </div>
  );
}

/* -------------------------------------------------------------------------- */

export function Callout({
  children,
  tone = "info",
  icon,
  title,
  className,
}: {
  children: ReactNode;
  tone?: "info" | "warn" | "note";
  icon?: ReactNode;
  title?: string;
  className?: string;
}) {
  const tones = {
    info: "border-indigo-500/25 bg-indigo-500/5",
    warn: "border-amber-500/30 bg-amber-500/5",
    note: "border-border bg-surface-muted",
  } as const;

  return (
    <div className={cn("rounded-xl border p-4 text-sm leading-relaxed", tones[tone], className)}>
      <div className="flex gap-3">
        {icon && <span className="mt-0.5 shrink-0 text-muted-foreground">{icon}</span>}
        <div className="min-w-0">
          {title && <p className="mb-1 font-semibold">{title}</p>}
          <div className="text-muted-foreground [&_strong]:text-foreground">{children}</div>
        </div>
      </div>
    </div>
  );
}

/* -------------------------------------------------------------------------- */

export function StatRow({ label, value }: { label: string; value: ReactNode }) {
  return (
    <div className="flex items-baseline justify-between gap-4 border-b border-border py-2 last:border-0">
      <dt className="text-sm text-muted-foreground">{label}</dt>
      <dd className="text-sm font-semibold tabular-nums">{value}</dd>
    </div>
  );
}

export function EmptyState({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <Card className="py-12 text-center">
      <p className="font-semibold">{title}</p>
      {children && <div className="mx-auto mt-2 max-w-md text-sm text-muted-foreground">{children}</div>}
    </Card>
  );
}
