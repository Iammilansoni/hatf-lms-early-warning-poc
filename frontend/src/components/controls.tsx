"use client";

/**
 * Interactive controls.
 *
 * State lives in the URL rather than in React: the week and the filters become
 * `?week=5&band=high`, so a page is shareable, back/forward works, and the
 * server component re-renders with fresh data on every change.
 */

import { useRouter, useSearchParams, usePathname } from "next/navigation";
import { useCallback, useMemo, useState, useTransition } from "react";
import { Check, ChevronsUpDown, Loader2, Search } from "lucide-react";
import Link from "next/link";

import { cn, RISK_META } from "@/lib/utils";
import type { RiskLevel } from "@/lib/types";

function useQueryUpdater() {
  const router = useRouter();
  const pathname = usePathname();
  const searchParams = useSearchParams();
  const [pending, startTransition] = useTransition();

  const update = useCallback(
    (patch: Record<string, string | null>) => {
      const params = new URLSearchParams(searchParams.toString());
      for (const [key, value] of Object.entries(patch)) {
        if (value === null || value === "") params.delete(key);
        else params.set(key, value);
      }
      startTransition(() => {
        router.replace(`${pathname}?${params.toString()}`, { scroll: false });
      });
    },
    [pathname, router, searchParams],
  );

  return { update, pending, searchParams };
}

/* -------------------------------------------------------------------------- */

export function WeekSlider({
  week,
  minWeek,
  maxWeek,
}: {
  week: number;
  minWeek: number;
  maxWeek: number;
}) {
  const { update, pending } = useQueryUpdater();
  const [value, setValue] = useState(week);

  const weeks = useMemo(
    () => Array.from({ length: maxWeek - minWeek + 1 }, (_, i) => minWeek + i),
    [minWeek, maxWeek],
  );

  return (
    <div className="flex flex-wrap items-center gap-3">
      <div className="flex items-center gap-2 text-sm">
        <span className="font-medium">Course week</span>
        {pending ? (
          <Loader2 className="size-3.5 animate-spin text-muted-foreground" />
        ) : (
          <span className="tabular-nums font-semibold text-accent">{value}</span>
        )}
      </div>

      <div className="flex items-center gap-1 rounded-xl border border-border bg-surface p-1">
        {weeks.map((w) => (
          <button
            key={w}
            type="button"
            onClick={() => {
              setValue(w);
              update({ week: String(w) });
            }}
            aria-pressed={value === w}
            className={cn(
              "min-w-9 rounded-lg px-2.5 py-1.5 text-sm font-medium tabular-nums transition",
              value === w
                ? "bg-accent text-white shadow-sm"
                : "text-muted-foreground hover:bg-surface-muted hover:text-foreground",
            )}
          >
            {w}
          </button>
        ))}
      </div>

      <p className="text-xs text-muted-foreground">
        Predictions use weeks 1–{value} only. Week {minWeek} is the earliest supported.
      </p>
    </div>
  );
}

/* -------------------------------------------------------------------------- */

export function BandFilter({ active }: { active: RiskLevel[] }) {
  const { update } = useQueryUpdater();
  const bands: RiskLevel[] = ["high", "medium", "low"];

  const toggle = (band: RiskLevel) => {
    const next = active.includes(band) ? active.filter((b) => b !== band) : [...active, band];
    update({ band: next.length && next.length < 3 ? next.join(",") : null });
  };

  return (
    <div className="flex flex-wrap items-center gap-1.5">
      {bands.map((band) => {
        const on = active.includes(band);
        return (
          <button
            key={band}
            type="button"
            onClick={() => toggle(band)}
            aria-pressed={on}
            className={cn(
              "inline-flex items-center gap-1.5 rounded-full px-3 py-1.5 text-xs font-semibold ring-1 ring-inset transition",
              on ? RISK_META[band].chip : "bg-surface text-muted-foreground ring-border hover:text-foreground",
            )}
          >
            <span className={cn("size-1.5 rounded-full", on ? RISK_META[band].dot : "bg-slate-400")} />
            {RISK_META[band].label}
            {on && <Check className="size-3" />}
          </button>
        );
      })}
    </div>
  );
}

export function ReviewFilter({ active }: { active: boolean }) {
  const { update } = useQueryUpdater();
  return (
    <button
      type="button"
      onClick={() => update({ review: active ? null : "1" })}
      aria-pressed={active}
      className={cn(
        "rounded-full px-3 py-1.5 text-xs font-semibold ring-1 ring-inset transition",
        active
          ? "bg-amber-500/10 text-amber-700 ring-amber-500/25 dark:text-amber-300"
          : "bg-surface text-muted-foreground ring-border hover:text-foreground",
      )}
    >
      Needs human review
    </button>
  );
}

/* -------------------------------------------------------------------------- */

export function StudentSearch({
  students,
  demoIds,
  week,
}: {
  students: string[];
  demoIds: string[];
  week: number;
}) {
  const [query, setQuery] = useState("");
  const [open, setOpen] = useState(false);

  const ordered = useMemo(() => {
    const rest = students.filter((id) => !demoIds.includes(id));
    return [...demoIds, ...rest];
  }, [students, demoIds]);

  const matches = useMemo(() => {
    const needle = query.trim().toLowerCase();
    const pool = needle ? ordered.filter((id) => id.toLowerCase().includes(needle)) : ordered;
    return pool.slice(0, 30);
  }, [ordered, query]);

  return (
    <div className="relative w-full max-w-md">
      <div className="flex items-center gap-2 rounded-xl border border-border bg-surface px-3 py-2 focus-within:ring-2 focus-within:ring-accent/40">
        <Search className="size-4 shrink-0 text-muted-foreground" />
        <input
          value={query}
          onChange={(e) => {
            setQuery(e.target.value);
            setOpen(true);
          }}
          onFocus={() => setOpen(true)}
          onBlur={() => window.setTimeout(() => setOpen(false), 150)}
          placeholder="Search a student id…"
          className="w-full bg-transparent text-sm outline-none placeholder:text-muted-foreground"
        />
        <ChevronsUpDown className="size-3.5 shrink-0 text-muted-foreground" />
      </div>

      {open && matches.length > 0 && (
        <ul className="absolute z-30 mt-2 max-h-80 w-full overflow-y-auto rounded-xl border border-border bg-surface p-1 shadow-xl">
          {matches.map((id) => (
            <li key={id}>
              <Link
                href={`/students/${encodeURIComponent(id)}?week=${week}`}
                className="flex items-center justify-between gap-2 rounded-lg px-3 py-2 text-sm hover:bg-surface-muted"
              >
                <span className="font-mono text-xs">{id}</span>
                {demoIds.includes(id) && (
                  <span className="rounded-full bg-accent/10 px-2 py-0.5 text-[10px] font-semibold text-accent">
                    demo
                  </span>
                )}
              </Link>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
