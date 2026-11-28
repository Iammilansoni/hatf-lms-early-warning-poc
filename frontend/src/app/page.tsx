import Link from "next/link";
import {
  Activity,
  ArrowRight,
  BarChart3,
  BookOpen,
  Boxes,
  Brain,
  CheckCircle2,
  Clock,
  Cpu,
  Database,
  FileText,
  Gauge,
  GitCompare,
  HandHeart,
  Layers,
  LineChart,
  Lock,
  Scale,
  ShieldCheck,
  Terminal,
} from "lucide-react";

import { CopyButton, LandingNav, Reveal } from "@/components/landing";
import { API_URL } from "@/lib/api";

/**
 * The project's landing page.
 *
 * Deliberately static: it holds no API calls, so it renders identically whether
 * or not the FastAPI service is running. Every number below is copied from the
 * committed artifacts in `artifacts/` — this page never invents a result.
 */

/* -------------------------------------------------------------------------- */
/* Measured numbers. Single source per figure, so nothing drifts on this page. */
/* -------------------------------------------------------------------------- */

const WEEKWISE = [
  { week: 2, auc: 0.789 },
  { week: 3, auc: 0.804 },
  { week: 4, auc: 0.831 },
  { week: 5, auc: 0.847 },
  { week: 6, auc: 0.862 },
  { week: 7, auc: 0.875 },
  { week: 8, auc: 0.876 },
];

/** `student_high_risk_001`, weeks 2–8 — real output on a held-out student. */
const DEMO_TRAJECTORY = [0.2775, 0.2469, 0.2999, 0.4138, 0.4782, 0.5278, 0.5697];

const BASELINES = [
  { model: "Transformer", auc: 0.875, params: "40,449" },
  { model: "CNN", auc: 0.87, params: "8,321" },
  { model: "LSTM", auc: 0.869, params: "28,097" },
  { model: "Attention-CNN", auc: 0.866, params: "20,081" },
  { model: "CNN-LSTM", auc: 0.863, params: "38,529" },
  { model: "HATF (fixed windows)", auc: 0.857, params: "59,873" },
  { model: "Random Forest", auc: 0.854, params: "—" },
  { model: "Logistic Regression", auc: 0.853, params: "—" },
  { model: "SVM", auc: 0.845, params: "—" },
  { model: "HATF (proposed)", auc: 0.845, params: "59,951", ours: true },
];

const QUICKSTART = `make install     # venv + dependencies
make pipeline    # data → features → train → predict
make api         # http://localhost:8000/docs
make web         # http://localhost:3000`;

/* -------------------------------------------------------------------------- */
/* Small presentational pieces, local to this page.                           */
/* -------------------------------------------------------------------------- */

function SectionTitle({
  eyebrow,
  title,
  lede,
  id,
}: {
  eyebrow: string;
  title: string;
  lede?: string;
  id?: string;
}) {
  return (
    <div id={id} className="mb-8 max-w-2xl scroll-mt-24">
      <p className="mb-3 flex items-center gap-2 text-xs font-semibold uppercase tracking-[0.18em] text-accent">
        <span className="h-px w-6 bg-accent/50" aria-hidden />
        {eyebrow}
      </p>
      <h2 className="text-balance text-2xl font-semibold tracking-tight sm:text-3xl">{title}</h2>
      {lede && <p className="mt-3 text-pretty text-sm leading-relaxed text-muted-foreground">{lede}</p>}
    </div>
  );
}

function Panel({
  children,
  className = "",
  hover = false,
}: {
  children: React.ReactNode;
  className?: string;
  hover?: boolean;
}) {
  return (
    <div
      className={`rounded-2xl border border-border bg-surface p-5 shadow-sm shadow-slate-900/5 ${
        hover ? "lift" : ""
      } ${className}`}
    >
      {children}
    </div>
  );
}

/** The hero's risk trajectory, drawn from real committed predictions. */
function Sparkline() {
  const w = 320;
  const h = 88;
  const pad = 6;
  const max = 0.7;
  const points = DEMO_TRAJECTORY.map((p, i) => {
    const x = pad + (i * (w - pad * 2)) / (DEMO_TRAJECTORY.length - 1);
    const y = h - pad - (p / max) * (h - pad * 2);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });
  const line = `M ${points.join(" L ")}`;
  const area = `${line} L ${w - pad},${h} L ${pad},${h} Z`;
  const thresholdY = h - pad - (0.26 / max) * (h - pad * 2);

  return (
    <svg
      viewBox={`0 0 ${w} ${h}`}
      className="h-22 w-full"
      role="img"
      aria-label="Risk trajectory rising from 28% in week 2 to 57% in week 8"
    >
      <defs>
        <linearGradient id="spark-fill" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="#f43f5e" stopOpacity="0.26" />
          <stop offset="100%" stopColor="#f43f5e" stopOpacity="0" />
        </linearGradient>
      </defs>
      <line
        x1={pad}
        y1={thresholdY}
        x2={w - pad}
        y2={thresholdY}
        stroke="currentColor"
        strokeWidth="1"
        strokeDasharray="4 4"
        className="text-muted-foreground/50"
      />
      <path d={area} fill="url(#spark-fill)" />
      <path
        d={line}
        fill="none"
        stroke="#f43f5e"
        strokeWidth="2.25"
        strokeLinecap="round"
        strokeLinejoin="round"
        className="animate-draw"
      />
      {points.map((p, i) => {
        const [x, y] = p.split(",");
        return (
          <circle
            key={i}
            cx={x}
            cy={y}
            r={i === points.length - 1 ? 4 : 2.5}
            fill="#f43f5e"
            stroke="var(--surface)"
            strokeWidth="1.5"
          />
        );
      })}
    </svg>
  );
}

/** Week-wise ROC-AUC. The baseline is 0.70 and the axis says so. */
function WeekwiseChart() {
  const floor = 0.7;
  const ceiling = 0.91;
  return (
    <div className="flex flex-1 flex-col">
      <div className="flex h-44 gap-2 sm:gap-3">
        {WEEKWISE.map(({ week, auc }) => {
          const height = ((auc - floor) / (ceiling - floor)) * 100;
          return (
            <div key={week} className="group flex flex-1 flex-col items-center gap-2">
              <span className="text-xs font-semibold tabular-nums">{auc.toFixed(3)}</span>
              {/* The bar is absolutely positioned so its percentage height has a
                  definite containing block — a flex-grown parent alone is not one. */}
              <div className="relative w-full flex-1">
                <div
                  className="absolute inset-x-0 bottom-0 rounded-t-md bg-gradient-to-t from-accent/40 to-accent transition-colors group-hover:from-accent/60"
                  style={{ height: `${height}%` }}
                />
              </div>
              <span className="text-xs text-muted-foreground">W{week}</span>
            </div>
          );
        })}
      </div>
      <p className="mt-4 border-t border-border pt-3 text-xs leading-relaxed text-muted-foreground">
        Bars start at <span className="font-semibold text-foreground">0.700</span>, not zero, so the
        trend is visible. Each week uses only weeks 1..t, and this synthetic task tops out around
        0.91 — so the curve is close to its ceiling from week 4 onwards.
      </p>
    </div>
  );
}

/* -------------------------------------------------------------------------- */

export default function LandingPage() {
  return (
    <div className="overflow-x-hidden">
      {/* Without JS the reveal animation never fires, so unhide everything. */}
      <noscript>
        <style>{`.reveal{opacity:1 !important;transform:none !important}`}</style>
      </noscript>

      <LandingNav />

      {/* ================================================================== */}
      {/* Hero                                                               */}
      {/* ================================================================== */}
      <section className="relative isolate">
        <div className="hero-aurora animate-drift absolute inset-0 -z-20" aria-hidden />
        <div className="grid-lines absolute inset-0 -z-10 opacity-60" aria-hidden />

        <div className="mx-auto max-w-6xl px-4 pb-16 pt-12 sm:px-6 sm:pt-16">
          <div className="grid items-center gap-10 lg:grid-cols-[1.05fr_0.95fr]">
            <div className="animate-rise">
              <div className="mb-5 inline-flex flex-wrap items-center gap-2 rounded-full border border-border bg-surface/70 px-3 py-1.5 text-xs backdrop-blur">
                <span className="inline-flex items-center gap-1.5 font-semibold text-accent">
                  <FileText className="size-3.5" /> Accepted research
                </span>
                <span className="text-muted-foreground">
                  PiCET-2026 · in press, IET Conference Proceedings
                </span>
              </div>

              <h1 className="text-balance text-4xl font-semibold leading-[1.08] tracking-tight sm:text-5xl lg:text-6xl">
                Reach students <span className="text-gradient">before they disappear.</span>
              </h1>

              <p className="mt-5 max-w-xl text-pretty text-base leading-relaxed text-muted-foreground sm:text-lg">
                One in three students who enrol online never finish, and institutions usually notice
                too late. This system predicts dropout risk from{" "}
                <span className="font-semibold text-foreground">week 2 of 8</span>, explains every
                score in behaviours an advisor can check, and says out loud when it doesn’t know.
              </p>

              <div className="mt-7 flex flex-wrap items-center gap-3">
                <Link
                  href="/cohort"
                  className="shine inline-flex items-center gap-2 rounded-xl bg-accent px-5 py-3 text-sm font-semibold text-white shadow-lg shadow-accent/25 transition hover:opacity-90"
                >
                  Open the live dashboard <ArrowRight className="size-4" />
                </Link>
                <Link
                  href="/learn"
                  className="inline-flex items-center gap-2 rounded-xl border border-border bg-surface/80 px-5 py-3 text-sm font-semibold backdrop-blur transition hover:bg-surface-muted"
                >
                  <BookOpen className="size-4" /> 8-step walkthrough
                </Link>
              </div>

              <p className="mt-6 flex flex-wrap items-center gap-x-5 gap-y-2 text-xs text-muted-foreground">
                <span className="inline-flex items-center gap-1.5">
                  <ShieldCheck className="size-3.5 text-emerald-500" /> 100% synthetic data
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <Cpu className="size-3.5 text-accent" /> Trains on a CPU
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <Lock className="size-3.5 text-accent" /> No cloud, no login, no PII
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <CheckCircle2 className="size-3.5 text-emerald-500" /> 110 tests passing
                </span>
              </p>
            </div>

            {/* --- the product, shown rather than described ----------------- */}
            <div className="animate-rise" style={{ animationDelay: "120ms" }}>
              <div className="rounded-3xl border border-border bg-surface/85 p-5 shadow-2xl shadow-slate-900/10 backdrop-blur-xl">
                <div className="flex items-start justify-between gap-4">
                  <div>
                    <p className="font-mono text-sm font-semibold">student_high_risk_001</p>
                    <p className="mt-1 text-xs text-muted-foreground">
                      Held-out test student · week 8 of 8
                    </p>
                  </div>
                  <span className="inline-flex items-center gap-1.5 rounded-full bg-amber-500/10 px-3 py-1 text-xs font-semibold text-amber-700 ring-1 ring-inset ring-amber-600/20 dark:text-amber-300 dark:ring-amber-400/25">
                    <span className="size-1.5 rounded-full bg-amber-500" aria-hidden />
                    Medium · 57%
                  </span>
                </div>

                <div className="mt-4">
                  <Sparkline />
                  <div className="mt-1 flex justify-between text-[11px] text-muted-foreground">
                    <span>Week 2 · 28%</span>
                    <span>flag line 26%</span>
                    <span>Week 8 · 57%</span>
                  </div>
                </div>

                <dl className="mt-4 grid grid-cols-2 gap-3 border-t border-border pt-4 text-sm">
                  <div>
                    <dt className="text-xs text-muted-foreground">Confidence</dt>
                    <dd className="mt-0.5 font-semibold tabular-nums">87.7%</dd>
                  </div>
                  <div>
                    <dt className="text-xs text-muted-foreground">First flagged</dt>
                    <dd className="mt-0.5 font-semibold tabular-nums">Week 2</dd>
                  </div>
                </dl>

                <p className="mt-4 rounded-xl border border-indigo-500/25 bg-indigo-500/5 p-3 text-xs leading-relaxed text-muted-foreground">
                  <span className="font-semibold text-foreground">Six weeks of warning.</span> The
                  score crossed the flag line in week 2 and kept climbing. This student did not
                  finish — and the model never trained on them.
                </p>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* ================================================================== */}
      {/* Stat band                                                          */}
      {/* ================================================================== */}
      <section className="border-y border-border bg-surface/50">
        <div className="mx-auto grid max-w-6xl grid-cols-2 divide-border px-4 sm:px-6 lg:grid-cols-4 lg:divide-x">
          {[
            { value: "0.789", label: "ROC-AUC at week 2", hint: "Early enough to act on" },
            { value: "0.876", label: "ROC-AUC by week 8", hint: "Useful early, better later" },
            { value: "28.4%", label: "Sent to a human", hint: "Rather than guessing" },
            { value: "0.038", label: "Calibration error", hint: "0.30 really means ~30%" },
          ].map(({ value, label, hint }, i) => (
            <Reveal key={label} delay={i * 70}>
              <div className="px-2 py-7 lg:px-6">
                <p className="text-3xl font-semibold tabular-nums tracking-tight">{value}</p>
                <p className="mt-1.5 text-sm font-medium">{label}</p>
                <p className="mt-0.5 text-xs text-muted-foreground">{hint}</p>
              </div>
            </Reveal>
          ))}
        </div>
      </section>

      {/* ================================================================== */}
      {/* The problem                                                        */}
      {/* ================================================================== */}
      <section className="mx-auto max-w-6xl px-4 py-16 sm:px-6">
        <Reveal>
          <SectionTitle
            id="problem"
            eyebrow="The problem"
            title="An early-warning system has an awkward shape most tutorials skip."
            lede="Four constraints decide the whole design. Every engineering decision traces back to one of them."
          />
        </Reveal>

        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {[
            {
              icon: Clock,
              title: "It has to be early",
              body: "95% accuracy in the final week is useless — the student has gone. Performance is reported per week, never pooled into one flattering number.",
            },
            {
              icon: Lock,
              title: "Time flows one way",
              body: "Week 3 predicted with week 7 data gives beautiful metrics and a worthless system. Causality is enforced in the architecture and proved by tests.",
            },
            {
              icon: Scale,
              title: "The costs are asymmetric",
              body: "Missing a struggling student is a real harm; an unnecessary check-in costs five minutes. The threshold is tuned on F2, capped at a 40% flag rate.",
            },
            {
              icon: HandHeart,
              title: "It must stay support",
              body: "A score without a reason can’t be argued with or overruled. No endpoint does anything to a student, and the language is supportive by contract.",
              accent: true,
            },
          ].map(({ icon: Icon, title, body, accent }, i) => (
            <Reveal key={title} delay={i * 70}>
              <Panel hover className="h-full">
                <span
                  className={`mb-3 grid size-9 place-items-center rounded-xl ring-1 ring-inset ${
                    accent
                      ? "bg-accent/15 text-accent ring-accent/25"
                      : "bg-surface-muted text-muted-foreground ring-border"
                  }`}
                >
                  <Icon className="size-4" />
                </span>
                <h3 className="text-sm font-semibold tracking-tight">{title}</h3>
                <p className="mt-1.5 text-xs leading-relaxed text-muted-foreground">{body}</p>
              </Panel>
            </Reveal>
          ))}
        </div>
      </section>

      <div className="rule mx-auto max-w-6xl" />

      {/* ================================================================== */}
      {/* The system                                                         */}
      {/* ================================================================== */}
      <section className="mx-auto max-w-6xl px-4 py-16 sm:px-6">
        <Reveal>
          <SectionTitle
            id="system"
            eyebrow="The system"
            title="A paper ends at a results table. A product has to answer “why this student?”"
            lede="Synthetic LMS logs in, a triage list an advisor can work through on a Monday morning out."
          />
        </Reveal>

        <Reveal>
          <div className="mb-10 grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
            {[
              { icon: Database, step: "01", title: "Synthetic data", body: "500 students, 8 weeks, 7 behavioural archetypes." },
              { icon: Layers, step: "02", title: "Causal features", body: "25 weekly features, every one from weeks ≤ t." },
              { icon: Brain, step: "03", title: "One HATF model", body: "59,951 parameters serve every prediction week." },
              { icon: Boxes, step: "04", title: "REST API", body: "Nine FastAPI endpoints with OpenAPI docs." },
              { icon: LineChart, step: "05", title: "The dashboard", body: "Triage, reasoning, fairness and a model card." },
            ].map(({ icon: Icon, step, title, body }, i) => (
              <div key={step} className="relative">
                <Panel hover className="h-full">
                  <div className="mb-2.5 flex items-center justify-between">
                    <span className="grid size-8 place-items-center rounded-lg bg-accent/12 text-accent ring-1 ring-inset ring-accent/20">
                      <Icon className="size-4" />
                    </span>
                    <span className="font-mono text-[11px] text-muted-foreground">{step}</span>
                  </div>
                  <h3 className="text-sm font-semibold tracking-tight">{title}</h3>
                  <p className="mt-1 text-xs leading-relaxed text-muted-foreground">{body}</p>
                </Panel>
                {i < 4 && (
                  <ArrowRight
                    className="absolute -right-2.5 top-1/2 z-10 hidden size-4 -translate-y-1/2 text-muted-foreground/50 lg:block"
                    aria-hidden
                  />
                )}
              </div>
            ))}
          </div>
        </Reveal>

        <Reveal delay={80}>
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {[
              {
                icon: Gauge,
                title: "Explains every score",
                body: "Which behaviours moved the number, in real units against the cohort average — with safeguards that stop the explanation contradicting itself.",
              },
              {
                icon: Activity,
                title: "Says when it doesn’t know",
                body: "Monte Carlo Dropout escalates 28.4% of predictions for human review instead of guessing.",
              },
              {
                icon: Scale,
                title: "Measures its own bias",
                body: "Fairness across gender, age group and academic background — published including the parts that did not work.",
              },
              {
                icon: GitCompare,
                title: "Checks its own homework",
                body: "Eleven models trained under identical conditions, and the comparison published even though HATF loses.",
              },
            ].map(({ icon: Icon, title, body }) => (
              <Panel key={title} hover className="h-full">
                <Icon className="mb-2.5 size-5 text-accent" />
                <h3 className="text-sm font-semibold tracking-tight">{title}</h3>
                <p className="mt-1.5 text-xs leading-relaxed text-muted-foreground">{body}</p>
              </Panel>
            ))}
          </div>
        </Reveal>

        <Reveal>
          <p className="mt-6 flex flex-wrap items-center gap-x-2 gap-y-1 rounded-xl border border-border bg-surface-muted/50 px-4 py-3 text-xs text-muted-foreground">
            <span className="font-semibold text-foreground">Inside the model:</span>
            <span>multi-scale causal convolutions (k = 1/3/7)</span>
            <span aria-hidden>→</span>
            <span>unidirectional LSTM</span>
            <span aria-hidden>→</span>
            <span>masked temporal attention</span>
            <span aria-hidden>→</span>
            <span>MC-dropout head, 30 passes</span>
          </p>
        </Reveal>
      </section>

      <div className="rule mx-auto max-w-6xl" />

      {/* ================================================================== */}
      {/* Results                                                            */}
      {/* ================================================================== */}
      <section className="mx-auto max-w-6xl px-4 py-16 sm:px-6">
        <Reveal>
          <SectionTitle
            id="results"
            eyebrow="Results"
            title="How early does it actually work?"
            lede="Measured on held-out test students (500 students × 8 weeks, seed 42) and regenerated by every pipeline run."
          />
        </Reveal>

        <div className="grid gap-5 lg:grid-cols-[1.4fr_1fr]">
          <Reveal>
            <Panel className="flex h-full flex-col">
              <h3 className="mb-5 text-sm font-semibold tracking-tight">
                ROC-AUC by prediction week
              </h3>
              <WeekwiseChart />
            </Panel>
          </Reveal>

          <Reveal delay={80}>
            <Panel className="h-full">
              <h3 className="text-sm font-semibold tracking-tight">Pooled across weeks 2–8</h3>
              <dl className="mt-3">
                {[
                  { k: "ROC-AUC", v: "0.845", ci: "95% CI 0.751 – 0.924" },
                  { k: "F1", v: "0.693", ci: "95% CI 0.569 – 0.794" },
                  { k: "Recall", v: "0.816", ci: "the error that matters" },
                  { k: "Operating threshold", v: "0.26", ci: "F2-optimal, capped at 40%" },
                ].map(({ k, v, ci }) => (
                  <div
                    key={k}
                    className="flex items-baseline justify-between gap-4 border-b border-border py-2 last:border-0"
                  >
                    <dt className="text-sm text-muted-foreground">
                      {k}
                      <span className="block text-[11px] opacity-70">{ci}</span>
                    </dt>
                    <dd className="text-lg font-semibold tabular-nums">{v}</dd>
                  </div>
                ))}
              </dl>
              <p className="mt-3 rounded-xl border border-amber-500/30 bg-amber-500/5 p-3 text-xs leading-relaxed text-muted-foreground">
                <span className="font-semibold text-foreground">The intervals are the result.</span>{" "}
                The test split is 83 students and the bootstrap resamples at the <em>student</em>{" "}
                level. Wide intervals are a real property of this POC, not something to round away.
              </p>
            </Panel>
          </Reveal>
        </div>
      </section>

      <div className="rule mx-auto max-w-6xl" />

      {/* ================================================================== */}
      {/* Honesty                                                            */}
      {/* ================================================================== */}
      <section className="mx-auto max-w-6xl px-4 py-16 sm:px-6">
        <Reveal>
          <SectionTitle
            id="honesty"
            eyebrow="The uncomfortable part"
            title="The proposed model finishes last. Here is the table anyway."
            lede="Eleven models, identical splits, seed, class weighting, calibration and threshold. A baseline table you only publish when you win is not a baseline table."
          />
        </Reveal>

        <div className="grid gap-5 lg:grid-cols-[1fr_1fr]">
          <Reveal>
            <Panel className="overflow-hidden p-0">
              <div className="overflow-x-auto">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="border-b border-border bg-surface-muted/60 text-left text-xs uppercase tracking-wide text-muted-foreground">
                      <th className="px-5 py-2.5 font-medium">Model</th>
                      <th className="px-5 py-2.5 text-right font-medium">ROC-AUC</th>
                      <th className="hidden px-5 py-2.5 text-right font-medium sm:table-cell">
                        Params
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {BASELINES.map(({ model, auc, params, ours }) => (
                      <tr
                        key={model}
                        className={`border-b border-border/60 last:border-0 ${
                          ours ? "bg-accent/8" : ""
                        }`}
                      >
                        <td className={`px-5 py-2 ${ours ? "font-semibold text-accent" : ""}`}>
                          {model}
                        </td>
                        <td className="px-5 py-2 text-right tabular-nums">{auc.toFixed(3)}</td>
                        <td className="hidden px-5 py-2 text-right tabular-nums text-muted-foreground sm:table-cell">
                          {params}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Panel>
          </Reveal>

          <Reveal delay={80}>
            <div className="space-y-4">
              <Panel>
                <h3 className="text-sm font-semibold tracking-tight">
                  The whole table sits inside the noise
                </h3>
                <p className="mt-1.5 text-xs leading-relaxed text-muted-foreground">
                  Best-to-worst spread is 0.030 AUC; the 95% interval on any single model is about
                  ±0.05. Eighty-two test students cannot rank eleven architectures. Capacity is also
                  mismatched — 59,951 parameters against 320 training students, while a CNN gets
                  within 0.03 on 8,321. On the 1,200-student profile HATF moves from last to 6th.
                </p>
              </Panel>
              <Panel className="border-accent/30 bg-accent/5">
                <h3 className="text-sm font-semibold tracking-tight">So why does HATF still ship?</h3>
                <p className="mt-1.5 text-xs leading-relaxed text-muted-foreground">
                  A product reason, not a metric one. At statistically indistinguishable accuracy it
                  is the only model here that also produces attention, adaptive-window usage and
                  MC-dropout uncertainty — everything the explanation layer and the review rule are
                  built on.
                </p>
              </Panel>
              <div className="grid gap-4 sm:grid-cols-2">
                <Panel className="border-emerald-500/30 bg-emerald-500/5">
                  <p className="text-xl font-semibold tabular-nums tracking-tight">0.000000</p>
                  <p className="mt-0.5 text-xs font-medium">Counterfactual invariance</p>
                  <p className="mt-1.5 text-xs leading-relaxed text-muted-foreground">
                    Every demographic of every test student rewritten, the model re-run. Largest
                    change: zero.
                  </p>
                </Panel>
                <Panel className="border-amber-500/30 bg-amber-500/5">
                  <p className="text-xl font-semibold tracking-tight">No change</p>
                  <p className="mt-0.5 text-xs font-medium">From the fairness penalty</p>
                  <p className="mt-1.5 text-xs leading-relaxed text-muted-foreground">
                    It moved every held-out gap by 0.0000. A free no-op rather than a trade-off —
                    reported as one.
                  </p>
                </Panel>
              </div>
            </div>
          </Reveal>
        </div>

        <Reveal>
          <Panel className="mt-6 border-dashed">
            <div className="flex flex-col gap-5 sm:flex-row sm:items-start">
              <h3 className="shrink-0 text-sm font-semibold tracking-tight sm:w-56">
                Limitations, stated plainly
                <span className="mt-1 block text-xs font-normal text-muted-foreground">
                  A POC that oversells itself is worse than one that doesn’t exist.
                </span>
              </h3>
              <ul className="grid flex-1 gap-2 sm:grid-cols-2">
                {[
                  "Synthetic data may not reflect real student behaviour.",
                  "Not validated for production — no external validation, no deployment.",
                  "Attention came out effectively uniform, and is reported that way.",
                  "Fairness is measured, not solved. Some groups are below the reliability threshold.",
                ].map((item) => (
                  <li key={item} className="flex gap-2 text-xs leading-relaxed text-muted-foreground">
                    <span className="mt-1.5 size-1 shrink-0 rounded-full bg-muted-foreground/60" />
                    {item}
                  </li>
                ))}
              </ul>
            </div>
          </Panel>
        </Reveal>
      </section>

      <div className="rule mx-auto max-w-6xl" />

      {/* ================================================================== */}
      {/* Run it                                                             */}
      {/* ================================================================== */}
      <section className="mx-auto max-w-6xl px-4 py-16 sm:px-6">
        <Reveal>
          <SectionTitle
            id="start"
            eyebrow="Run it"
            title="Four commands, no cloud account."
            lede="Everything runs locally on CPU. No API keys, no database, no login — the whole pipeline takes about ninety seconds."
          />
        </Reveal>

        <div className="grid gap-5 lg:grid-cols-2">
          <Reveal>
            <Panel className="h-full overflow-hidden p-0">
              <div className="flex items-center justify-between border-b border-border bg-surface-muted/60 px-4 py-2.5">
                <span className="flex items-center gap-2 text-xs font-medium text-muted-foreground">
                  <Terminal className="size-3.5" /> Quickstart
                </span>
                <CopyButton text={QUICKSTART} />
              </div>
              <pre className="overflow-x-auto p-5 font-mono text-xs leading-relaxed">
                <code>{QUICKSTART}</code>
              </pre>
              <p className="border-t border-border px-5 py-3 text-xs text-muted-foreground">
                Windows: <code className="font-mono">.\make.ps1</code> — or{" "}
                <code className="font-mono">docker compose up --build</code> to skip the toolchain.
              </p>
            </Panel>
          </Reveal>

          <Reveal delay={80}>
            <Panel className="h-full">
              <h3 className="text-sm font-semibold tracking-tight">Nine REST endpoints</h3>
              <p className="mt-1 text-xs text-muted-foreground">
                The dashboard is a pure client of this API — it holds no model and no data of its
                own.
              </p>
              <ul className="mt-4 space-y-2 font-mono text-xs">
                {[
                  ["POST", "/predict", "risk for one student at one week"],
                  ["GET", "/students/{id}/explanation", "attention, indicators, actions"],
                  ["GET", "/cohort?week=", "the whole cohort, re-scored"],
                  ["GET", "/fairness-report", "every sensitive attribute"],
                ].map(([method, path, note]) => (
                  <li key={path} className="flex flex-wrap items-baseline gap-2">
                    <span
                      className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                        method === "POST"
                          ? "bg-accent/15 text-accent"
                          : "bg-surface-muted text-muted-foreground"
                      }`}
                    >
                      {method}
                    </span>
                    <span className="font-medium">{path}</span>
                    <span className="font-sans text-[11px] text-muted-foreground">{note}</span>
                  </li>
                ))}
              </ul>
              <a
                href={`${API_URL}/docs`}
                target="_blank"
                rel="noreferrer"
                className="mt-4 inline-flex items-center gap-1.5 text-sm font-semibold text-accent hover:underline"
              >
                Interactive OpenAPI docs <ArrowRight className="size-3.5" />
              </a>
            </Panel>
          </Reveal>
        </div>

        <Reveal>
          <div className="mt-8 flex flex-wrap items-center gap-2">
            <span className="mr-1 text-xs font-semibold uppercase tracking-wide text-muted-foreground">
              Built with
            </span>
            {[
              "PyTorch",
              "FastAPI",
              "pydantic",
              "scikit-learn",
              "Next.js 15",
              "React 19",
              "TypeScript",
              "Tailwind 4",
              "pytest",
              "uv",
              "Docker",
            ].map((tech) => (
              <span
                key={tech}
                className="rounded-full border border-border bg-surface px-3 py-1.5 text-xs font-medium text-muted-foreground"
              >
                {tech}
              </span>
            ))}
          </div>
        </Reveal>
      </section>

      {/* ================================================================== */}
      {/* The paper + CTA                                                    */}
      {/* ================================================================== */}
      <section className="relative isolate border-t border-border">
        <div className="hero-aurora absolute inset-0 -z-10 opacity-70" aria-hidden />
        <div className="mx-auto max-w-6xl px-4 py-20 sm:px-6">
          <Reveal>
            <div className="mx-auto max-w-2xl text-center">
              <p className="mb-3 text-xs font-semibold uppercase tracking-[0.18em] text-accent">
                The research
              </p>
              <h2 className="text-balance text-2xl font-semibold tracking-tight sm:text-3xl">
                Hybrid Attention-Based Temporal Modeling for Early Dropout Prediction
              </h2>
              <p className="mt-4 text-sm leading-relaxed text-muted-foreground">
                Jha · Mathur · Purohit ·{" "}
                <span className="font-semibold text-foreground">Soni</span> · Singhal · Joshi —
                PiCET-2026, in press with IET Conference Proceedings (Scopus). The paper reports F1
                94.2% and AUC 96.1% on 7,935 real students; this POC runs on synthetic data and
                reports its own numbers, so the two are not comparable. What it delivers is one of
                the paper’s own future-work items — the dashboard that gets the prediction in front
                of an educator in time.
              </p>

              <div className="mt-8 flex flex-wrap justify-center gap-3">
                <Link
                  href="/cohort"
                  className="shine inline-flex items-center gap-2 rounded-xl bg-accent px-5 py-3 text-sm font-semibold text-white shadow-lg shadow-accent/25 transition hover:opacity-90"
                >
                  Open the live dashboard <ArrowRight className="size-4" />
                </Link>
                <Link
                  href="/paper"
                  className="inline-flex items-center gap-2 rounded-xl border border-border bg-surface px-5 py-3 text-sm font-semibold transition hover:bg-surface-muted"
                >
                  <FileText className="size-4" /> Paper → product
                </Link>
                <Link
                  href="/fairness"
                  className="inline-flex items-center gap-2 rounded-xl border border-border bg-surface px-5 py-3 text-sm font-semibold transition hover:bg-surface-muted"
                >
                  <BarChart3 className="size-4" /> How good & how fair
                </Link>
              </div>
            </div>
          </Reveal>
        </div>
      </section>

      {/* ================================================================== */}
      {/* Footer                                                             */}
      {/* ================================================================== */}
      <footer className="border-t border-border bg-surface/40">
        <div className="mx-auto max-w-6xl px-4 py-10 sm:px-6">
          <div className="flex flex-col gap-8 sm:flex-row sm:justify-between">
            <div className="max-w-sm">
              <div className="flex items-center gap-2.5">
                <span className="grid size-9 place-items-center rounded-xl bg-accent/15 text-accent ring-1 ring-inset ring-accent/25">
                  <HandHeart className="size-5" />
                </span>
                <span className="text-sm font-semibold tracking-tight">HATF Early Warning</span>
              </div>
              <p className="mt-3 text-xs leading-relaxed text-muted-foreground">
                A research-to-product proof of concept by Milan Soni. Synthetic data only, not
                validated for production use.
              </p>
            </div>

            <div className="grid grid-cols-2 gap-x-12 gap-y-2 text-xs">
              <div className="space-y-2">
                <p className="font-semibold">Dashboard</p>
                {[
                  ["/learn", "Start here"],
                  ["/cohort", "Cohort"],
                  ["/students", "Students"],
                  ["/fairness", "How good & how fair"],
                ].map(([href, label]) => (
                  <Link
                    key={href}
                    href={href}
                    className="block text-muted-foreground transition hover:text-foreground"
                  >
                    {label}
                  </Link>
                ))}
              </div>
              <div className="space-y-2">
                <p className="font-semibold">Project</p>
                {[
                  ["/paper", "The paper"],
                  ["/research", "Model card"],
                ].map(([href, label]) => (
                  <Link
                    key={href}
                    href={href}
                    className="block text-muted-foreground transition hover:text-foreground"
                  >
                    {label}
                  </Link>
                ))}
                <a
                  href={`${API_URL}/docs`}
                  target="_blank"
                  rel="noreferrer"
                  className="block text-muted-foreground transition hover:text-foreground"
                >
                  API docs
                </a>
              </div>
            </div>
          </div>

          <div className="mt-8 flex flex-col gap-2 border-t border-border pt-5 text-xs text-muted-foreground sm:flex-row sm:items-center sm:justify-between">
            <p>MIT licensed · © 2026 Milan Soni</p>
            <p>Decision support, not a verdict. All data shown is synthetic.</p>
          </div>
        </div>
      </footer>
    </div>
  );
}
