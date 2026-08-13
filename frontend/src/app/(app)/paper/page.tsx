import Link from "next/link";
import {
  ArrowRight,
  Award,
  BookOpen,
  Building2,
  CalendarDays,
  ExternalLink,
  FileText,
  Users,
} from "lucide-react";

import { Callout, Card, Chip, SectionHeading } from "@/components/ui";
import { PAPER } from "@/lib/paper";
import { cn } from "@/lib/utils";

export const metadata = {
  title: "The research paper",
  description:
    "Publication details, authors and reported results for the HATF paper this project implements.",
};

const STATUS_STYLE = {
  faithful: {
    label: "Implemented as described",
    chip: "bg-emerald-500/10 text-emerald-700 ring-emerald-600/20 dark:text-emerald-300 dark:ring-emerald-400/25",
  },
  interpreted: {
    label: "One reading of it",
    chip: "bg-sky-500/10 text-sky-700 ring-sky-600/20 dark:text-sky-300 dark:ring-sky-400/25",
  },
  partial: {
    label: "Partly implemented",
    chip: "bg-amber-500/10 text-amber-700 ring-amber-600/20 dark:text-amber-300 dark:ring-amber-400/25",
  },
} as const;

export default function PaperPage() {
  const r = PAPER.reportedResults;

  return (
    <div className="animate-rise space-y-12">
      {/* ================================================================= */}
      <header className="mx-auto max-w-4xl">
        <div className="flex flex-wrap items-center gap-2">
          <Chip tone="accent">
            <FileText className="size-3" /> Peer-reviewed conference paper
          </Chip>
          <Chip>{PAPER.publication.indexing}</Chip>
          <Chip>{PAPER.venue.paperId}</Chip>
        </div>

        <h1 className="mt-5 text-2xl font-semibold leading-snug tracking-tight sm:text-4xl">
          {PAPER.title}
        </h1>

        <p className="mt-5 text-sm leading-relaxed text-muted-foreground">
          {PAPER.affiliation}, {PAPER.affiliationLocation}
        </p>

        <div className="mt-6 flex flex-wrap gap-3">
          {PAPER.publication.url ? (
            <a
              href={PAPER.publication.url}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-2 rounded-lg bg-accent px-4 py-2.5 text-sm font-medium text-white transition hover:opacity-90"
            >
              Read the paper <ExternalLink className="size-3.5" />
            </a>
          ) : (
            <span className="inline-flex items-center gap-2 rounded-lg border border-dashed border-border px-4 py-2.5 text-sm text-muted-foreground">
              <FileText className="size-3.5" />
              Full text link will be added once IET publishes the proceedings
            </span>
          )}
          <Link
            href="/learn"
            className="inline-flex items-center gap-2 rounded-lg border border-border px-4 py-2.5 text-sm font-medium transition hover:bg-surface-muted"
          >
            See the working implementation <ArrowRight className="size-3.5" />
          </Link>
        </div>
      </header>

      {/* ================================================================= */}
      <section className="mx-auto max-w-4xl">
        <SectionHeading title="Authors" description={`Listed in publication order. ${PAPER.affiliation}.`} />
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {PAPER.authors.map((a) => (
            <div
              key={a.name}
              className={cn(
                "rounded-xl border p-4 transition",
                a.isMe ? "border-accent/40 bg-accent/[0.05]" : "border-border",
              )}
            >
              <div className="flex items-start justify-between gap-2">
                <div>
                  <p className="font-semibold">{a.name}</p>
                  <p className="mt-0.5 text-xs text-muted-foreground">Author {a.order} of 6</p>
                </div>
                {a.isMe && (
                  <span className="shrink-0 rounded-full bg-accent px-2 py-0.5 text-[10px] font-semibold text-white">
                    this portfolio
                  </span>
                )}
              </div>
              {a.presented && (
                <p className="mt-2 inline-flex items-center gap-1 text-xs text-muted-foreground">
                  <Award className="size-3" /> Presented the paper at the conference
                </p>
              )}
            </div>
          ))}
        </div>
      </section>

      {/* ================================================================= */}
      <section className="mx-auto max-w-4xl">
        <SectionHeading title="Where it was published" />
        <div className="grid gap-4 md:grid-cols-2">
          <Card>
            <div className="flex items-start gap-3">
              <span className="grid size-9 shrink-0 place-items-center rounded-xl bg-accent/10 text-accent">
                <Building2 className="size-4" />
              </span>
              <div>
                <p className="font-semibold leading-snug">{PAPER.venue.name}</p>
                <p className="mt-1 text-sm text-muted-foreground">{PAPER.venue.shortName}</p>
                <p className="mt-3 text-sm leading-relaxed text-muted-foreground">
                  <span className="italic">&ldquo;{PAPER.venue.theme}&rdquo;</span>
                </p>
                <p className="mt-3 text-xs text-muted-foreground">{PAPER.venue.organiser}</p>
              </div>
            </div>
          </Card>

          <Card>
            <div className="flex items-start gap-3">
              <span className="grid size-9 shrink-0 place-items-center rounded-xl bg-accent/10 text-accent">
                <CalendarDays className="size-4" />
              </span>
              <div className="w-full">
                <p className="font-semibold">Publication details</p>
                <dl className="mt-3 space-y-2 text-sm">
                  {[
                    ["Conference dates", PAPER.venue.dates],
                    ["Proceedings", PAPER.publication.proceedings],
                    ["Indexing", PAPER.publication.indexing],
                    ["Paper ID", PAPER.venue.paperId],
                    ["Status", PAPER.publication.status],
                  ].map(([k, v]) => (
                    <div key={k} className="flex justify-between gap-4 border-b border-border pb-2 last:border-0">
                      <dt className="shrink-0 text-muted-foreground">{k}</dt>
                      <dd className="text-right font-medium">{v}</dd>
                    </div>
                  ))}
                </dl>
              </div>
            </div>
          </Card>
        </div>
      </section>

      {/* ================================================================= */}
      <section className="mx-auto max-w-4xl">
        <SectionHeading
          title="What the paper says"
          description="The abstract, in plain language."
        />
        <Card>
          <div className="space-y-3 text-[15px] leading-relaxed">
            {PAPER.abstractPlain.map((p) => (
              <p key={p.slice(0, 40)}>{p}</p>
            ))}
          </div>
          <div className="mt-5 flex flex-wrap gap-2 border-t border-border pt-4">
            {PAPER.keywords.map((k) => (
              <Chip key={k}>{k}</Chip>
            ))}
          </div>
        </Card>
      </section>

      {/* ================================================================= */}
      <section className="mx-auto max-w-4xl">
        <SectionHeading
          title="What the paper reported"
          description="Results on three real LMS datasets. These are the paper's numbers, not this project's — the two are measured on completely different data and are not comparable."
          action={<Users className="size-4 text-muted-foreground" />}
        />

        <div className="mb-4 grid gap-4 sm:grid-cols-3">
          {r.datasets.map((d) => (
            <Card key={d.label}>
              <p className="text-sm font-medium">{d.label}</p>
              <p className="mt-2 text-2xl font-semibold tabular-nums">
                {d.students.toLocaleString()}
              </p>
              <p className="mt-0.5 text-xs text-muted-foreground">
                students across {d.courses} courses
              </p>
            </Card>
          ))}
        </div>

        <Card padded={false} className="overflow-hidden">
          <div className="border-b border-border px-5 py-3">
            <p className="text-sm font-semibold">HATF against the baselines (paper, Table 2)</p>
            <p className="mt-0.5 text-xs text-muted-foreground">
              All figures are percentages, on {r.totalStudents.toLocaleString()} real students across{" "}
              {r.totalCourses} courses.
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-border bg-surface-muted/50 text-left text-xs uppercase tracking-wide text-muted-foreground">
                  <th className="px-5 py-3 font-medium">Model</th>
                  <th className="px-4 py-3 text-right font-medium">Accuracy</th>
                  <th className="px-4 py-3 text-right font-medium">Precision</th>
                  <th className="px-4 py-3 text-right font-medium">F1</th>
                  <th className="px-5 py-3 text-right font-medium">AUC</th>
                </tr>
              </thead>
              <tbody>
                {r.baselineTable.map((row) => {
                  const proposed = "isProposed" in row && row.isProposed;
                  return (
                    <tr
                      key={row.model}
                      className={cn(
                        "border-b border-border/60 last:border-0",
                        proposed && "bg-accent/[0.06] font-semibold",
                      )}
                    >
                      <td className="px-5 py-2.5">{row.model}</td>
                      <td className="px-4 py-2.5 text-right tabular-nums">{row.accuracy}</td>
                      <td className="px-4 py-2.5 text-right tabular-nums">{row.precision}</td>
                      <td className="px-4 py-2.5 text-right tabular-nums">{row.f1}</td>
                      <td className="px-5 py-2.5 text-right tabular-nums">{row.auc}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </Card>

        <div className="mt-4 grid gap-4 md:grid-cols-2">
          <Card>
            <p className="text-sm font-semibold">Early prediction (paper, Figure 2)</p>
            <p className="mt-0.5 text-xs text-muted-foreground">
              The point of the framework — usable results before the course ends.
            </p>
            <div className="mt-4 space-y-2.5">
              {r.weekwise.map((wk) => (
                <div key={wk.week}>
                  <div className="flex items-baseline justify-between text-sm">
                    <span className="text-muted-foreground">Week {wk.week}</span>
                    <span className="tabular-nums">
                      F1 <span className="font-semibold">{wk.f1}</span> · AUC{" "}
                      <span className="font-semibold">{wk.auc}</span>
                    </span>
                  </div>
                  <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-surface-muted">
                    <div className="h-full rounded-full bg-accent" style={{ width: `${wk.auc}%` }} />
                  </div>
                </div>
              ))}
            </div>
          </Card>

          <Card>
            <p className="text-sm font-semibold">Fairness (paper, Table 3)</p>
            <p className="mt-0.5 text-xs text-muted-foreground">
              Parity difference is best near 0; the odds ratio is best near 1.
            </p>
            <dl className="mt-4 space-y-2 text-sm">
              {r.fairness.map((f) => (
                <div
                  key={f.group}
                  className="flex justify-between gap-4 border-b border-border pb-2 last:border-0"
                >
                  <dt className="text-muted-foreground">{f.group}</dt>
                  <dd className="text-right tabular-nums">
                    parity {f.parityDifference} · ratio{" "}
                    <span className="font-semibold">{f.equalisedOddsRatio}</span>
                  </dd>
                </div>
              ))}
            </dl>
            <p className="mt-4 text-xs leading-relaxed text-muted-foreground">
              The paper also reports a calibration error of {r.uncertainty.calibrationError}, with{" "}
              {r.uncertainty.highConfidenceAccuracy}% accuracy on high-confidence predictions falling
              to {r.uncertainty.lowConfidenceAccuracy}% on low-confidence ones — which is the
              behaviour you want from an uncertainty estimate.
            </p>
          </Card>
        </div>

        <Callout tone="note" title="A note on one inconsistency" className="mt-4">
          The paper&apos;s abstract states F1 {r.abstractDiscrepancy.abstract.f1}% and AUC{" "}
          {r.abstractDiscrepancy.abstract.auc}%, while Table 2, the Discussion and the Conclusion all
          state F1 {r.abstractDiscrepancy.table.f1}% and AUC {r.abstractDiscrepancy.table.auc}%. This
          page uses the Table 2 figures — the ones tied to the results table and repeated twice more —
          and flags the difference rather than quietly choosing one.
        </Callout>
      </section>

      {/* ================================================================= */}
      <section className="mx-auto max-w-4xl">
        <SectionHeading
          title="How this project implements it"
          description="Component by component, with an honest label on each: implemented as described, one possible reading of an underspecified idea, or only partly done."
          action={<BookOpen className="size-4 text-muted-foreground" />}
        />
        <div className="space-y-3">
          {PAPER.implementationMap.map((item) => {
            const style = STATUS_STYLE[item.status];
            return (
              <Card key={item.component}>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <p className="font-semibold">{item.component}</p>
                  <span
                    className={cn(
                      "rounded-full px-2.5 py-0.5 text-xs font-semibold ring-1 ring-inset",
                      style.chip,
                    )}
                  >
                    {style.label}
                  </span>
                </div>
                <div className="mt-3 grid gap-3 sm:grid-cols-2">
                  <div>
                    <p className="text-[11px] font-semibold uppercase tracking-wide text-muted-foreground">
                      In the paper
                    </p>
                    <p className="mt-1 text-sm leading-relaxed">{item.paper}</p>
                  </div>
                  <div>
                    <p className="text-[11px] font-semibold uppercase tracking-wide text-muted-foreground">
                      In this codebase
                    </p>
                    <p className="mt-1 text-sm leading-relaxed">{item.here}</p>
                  </div>
                </div>
              </Card>
            );
          })}
        </div>
      </section>

      {/* ================================================================= */}
      <section className="mx-auto max-w-4xl">
        <Callout tone="warn" title="Why this project's numbers are lower than the paper's">
          <p>
            The paper measures HATF on {r.totalStudents.toLocaleString()} real students. This project
            runs on <strong>500 invented students</strong>, because using real student records in a
            portfolio project would be a privacy problem, not an achievement.
          </p>
          <p className="mt-2">
            Simulated behaviour is simpler than real behaviour, so there is less for a deep model to
            find — which is why the benchmark here shows HATF losing to simpler models, and why that
            result is published rather than hidden. It demonstrates that the <em>system</em> works
            end to end; it cannot and does not verify the paper&apos;s findings.
          </p>
          <p className="mt-3">
            <Link href="/fairness" className="font-medium text-accent hover:underline">
              See this project&apos;s own measured results →
            </Link>
          </p>
        </Callout>
      </section>

      {/* ================================================================= */}
      <section className="mx-auto max-w-4xl">
        <SectionHeading title="Cite it" />
        <Card padded={false}>
          <pre className="overflow-x-auto p-5 font-mono text-xs leading-relaxed text-muted-foreground">
{`@inproceedings{jha2026hatf,
  title     = {${PAPER.title}},
  author    = {${PAPER.authors.map((a) => a.name).join(" and ")}},
  booktitle = {${PAPER.venue.name} (${PAPER.venue.shortName})},
  address   = {${PAPER.affiliationLocation}},
  year      = {2026},
  month     = {May},
  publisher = {${PAPER.publication.proceedings}},
  note      = {${PAPER.publication.indexing}. Paper ID ${PAPER.venue.paperId}}
}`}
          </pre>
        </Card>
      </section>
    </div>
  );
}
