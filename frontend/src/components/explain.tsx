/**
 * Components that make the dashboard teach while it is used.
 *
 * The rule this file exists to enforce: **no number appears without a plain
 * sentence saying what it means.** The plain sentence is always visible; the
 * mechanics ("how is this worked out?") sit one click away so they inform without
 * crowding.
 *
 * Everything is a native <details> element, so it works with keyboard, screen
 * readers and JavaScript disabled.
 */

import type { ReactNode } from "react";
import { HelpCircle } from "lucide-react";

import { GLOSSARY, type GlossaryEntry, type GlossaryKey } from "@/lib/glossary";
import { cn } from "@/lib/utils";
import { Card } from "@/components/ui";

/* -------------------------------------------------------------------------- */
/* The disclosure that answers "what is this?"                                */
/* -------------------------------------------------------------------------- */

export function WhatIsThis({
  entry,
  label = "What does this mean?",
  className,
}: {
  entry: GlossaryKey;
  label?: string;
  className?: string;
}) {
  // Widened to the interface so optional fields (`good`) stay reachable - the
  // `satisfies` in glossary.ts narrows each entry to its own literal shape.
  const item: GlossaryEntry = GLOSSARY[entry];

  return (
    <details className={cn("group/wit mt-2", className)}>
      <summary className="inline-flex cursor-pointer list-none items-center gap-1.5 rounded-md text-xs font-medium text-accent transition hover:underline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent">
        <HelpCircle className="size-3.5" />
        <span className="group-open/wit:hidden">{label}</span>
        <span className="hidden group-open/wit:inline">Hide</span>
      </summary>

      <div className="mt-3 space-y-3 rounded-xl border border-border bg-surface-muted/60 p-4 text-sm leading-relaxed">
        <Line heading="In plain English" body={item.plain} />
        <Line heading="How it's worked out" body={item.how} />
        <Line heading="What it tells you" body={item.means} />
        <Line heading="Why it's here at all" body={item.why} />
        {item.good && <Line heading="What counts as good" body={item.good} />}
      </div>
    </details>
  );
}

function Line({ heading, body }: { heading: string; body: string }) {
  return (
    <div>
      <p className="text-[11px] font-semibold uppercase tracking-wide text-muted-foreground">
        {heading}
      </p>
      <p className="mt-0.5">{body}</p>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* A number that explains itself                                              */
/* -------------------------------------------------------------------------- */

export function ExplainedMetric({
  entry,
  value,
  reading,
  accent,
  label,
}: {
  entry: GlossaryKey;
  value: ReactNode;
  /** What this particular value means, in context. Always visible. */
  reading: string;
  accent?: string;
  label?: string;
}) {
  // Widened to the interface so optional fields (`good`) stay reachable - the
  // `satisfies` in glossary.ts narrows each entry to its own literal shape.
  const item: GlossaryEntry = GLOSSARY[entry];

  return (
    <Card className="flex flex-col">
      <p className="text-xs font-medium uppercase tracking-wide text-muted-foreground">
        {label ?? item.term}
      </p>
      <p className={cn("mt-1.5 text-3xl font-semibold tabular-nums tracking-tight", accent)}>
        {value}
      </p>
      <p className="mt-2 text-sm leading-relaxed text-foreground/90">{reading}</p>
      <WhatIsThis entry={entry} label="How is this worked out?" />
    </Card>
  );
}

/* -------------------------------------------------------------------------- */
/* The plain-English summary that opens every page                            */
/* -------------------------------------------------------------------------- */

export function PlainSummary({
  question,
  answer,
  children,
}: {
  /** The question this page answers, in the reader's words. */
  question: string;
  answer: string;
  children?: ReactNode;
}) {
  return (
    <Card className="border-accent/25 bg-accent/[0.04]">
      <p className="text-xs font-semibold uppercase tracking-wide text-accent">
        What this page is for
      </p>
      <p className="mt-2 text-lg font-medium leading-snug">{question}</p>
      <p className="mt-2 max-w-3xl text-sm leading-relaxed text-muted-foreground">{answer}</p>
      {children && <div className="mt-3">{children}</div>}
    </Card>
  );
}

/* -------------------------------------------------------------------------- */
/* Numbered teaching step                                                     */
/* -------------------------------------------------------------------------- */

export function Step({
  number,
  title,
  question,
  children,
  id,
}: {
  number: number;
  title: string;
  /** The plain question this step answers. */
  question: string;
  children: ReactNode;
  id: string;
}) {
  return (
    <section id={id} className="scroll-mt-32">
      <div className="mb-4 flex items-start gap-4">
        <span className="grid size-9 shrink-0 place-items-center rounded-full bg-accent text-sm font-semibold text-white">
          {number}
        </span>
        <div>
          <h2 className="text-xl font-semibold tracking-tight">{title}</h2>
          <p className="mt-1 text-sm text-muted-foreground">{question}</p>
        </div>
      </div>
      <div className="space-y-4 sm:pl-13">{children}</div>
    </section>
  );
}

/* -------------------------------------------------------------------------- */
/* "Behind the scenes" disclosure for mechanics                               */
/* -------------------------------------------------------------------------- */

export function BehindTheScenes({
  title = "What happens behind the scenes",
  children,
}: {
  title?: string;
  children: ReactNode;
}) {
  return (
    <details className="group/bts rounded-xl border border-border bg-surface">
      <summary className="flex cursor-pointer list-none items-center gap-2 px-4 py-3 text-sm font-medium transition hover:bg-surface-muted/50">
        <span className="grid size-5 place-items-center rounded-full border border-border text-[11px] text-muted-foreground transition group-open/bts:rotate-45">
          +
        </span>
        {title}
      </summary>
      <div className="border-t border-border px-4 py-4 text-sm leading-relaxed text-muted-foreground [&_code]:rounded [&_code]:bg-surface-muted [&_code]:px-1.5 [&_code]:py-0.5 [&_code]:font-mono [&_code]:text-xs [&_strong]:text-foreground">
        {children}
      </div>
    </details>
  );
}

/* -------------------------------------------------------------------------- */
/* Plain-language wrapper for a chart                                         */
/* -------------------------------------------------------------------------- */

export function ExplainedChart({
  title,
  reading,
  entry,
  children,
  footnote,
}: {
  title: string;
  /** One sentence telling the reader how to read this chart. */
  reading: string;
  entry?: GlossaryKey;
  children: ReactNode;
  footnote?: string;
}) {
  return (
    <Card>
      <h3 className="text-base font-semibold tracking-tight">{title}</h3>
      <p className="mt-1 max-w-3xl text-sm leading-relaxed text-muted-foreground">
        <span className="font-medium text-foreground">How to read this: </span>
        {reading}
      </p>
      <div className="mt-4">{children}</div>
      {footnote && <p className="mt-2 text-xs text-muted-foreground">{footnote}</p>}
      {entry && <WhatIsThis entry={entry} />}
    </Card>
  );
}

/* -------------------------------------------------------------------------- */
/* Inline jargon marker                                                       */
/* -------------------------------------------------------------------------- */

export function Term({ entry }: { entry: GlossaryKey }) {
  // Widened to the interface so optional fields (`good`) stay reachable - the
  // `satisfies` in glossary.ts narrows each entry to its own literal shape.
  const item: GlossaryEntry = GLOSSARY[entry];
  return (
    <abbr
      title={item.plain}
      className="cursor-help underline decoration-dotted underline-offset-4"
    >
      {item.term}
    </abbr>
  );
}
