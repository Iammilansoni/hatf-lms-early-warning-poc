import { BookOpen, FileText, FlaskConical, HandHeart, ShieldAlert, Wrench } from "lucide-react";

import { ApiUnavailablePanel } from "@/components/api-error";
import { Callout, Card, Chip, MetricTile, SectionHeading, StatRow } from "@/components/ui";
import { api, ApiUnavailableError } from "@/lib/api";
import { cn, num, pct } from "@/lib/utils";

export const dynamic = "force-dynamic";
export const metadata = { title: "Research & Model Card" };

const ARCHITECTURE_DIAGRAM = `weekly engagement sequence   (batch, weeks, features)
      │
      │  multi-scale CAUSAL 1-D convolutions, kernels {1, 3, 7}
      │  → very short / short / medium-term behavioural change
      ▼
      │  unidirectional LSTM
      │  → longer-range sequential dependency
      ▼
      │  multi-head attention over weeks (padding masked)
      │  → which weeks this assessment rests on
      ▼
  context vector  (+ residual last state, + week & course embeddings)
      │
      │  MLP head, dropout kept ACTIVE at inference
      │  → Monte Carlo Dropout posterior over the risk score
      ▼
  risk probability + uncertainty + attention map`;

export default async function ResearchPage() {
  try {
    const [card, metrics] = await Promise.all([api.modelCard(), api.metrics()]);
    const research = card.research_connection;
    const architecture = card.architecture;

    return (
      <div className="animate-rise space-y-10">
        {/* ================================================================ */}
        <section>
          <Chip tone="accent" className="mb-3">
            <FileText className="size-3" /> Accepted research paper
          </Chip>
          <h1 className="max-w-4xl text-2xl font-semibold leading-snug tracking-tight sm:text-3xl">
            {research.paper_title}
          </h1>
          <p className="mt-3 text-sm text-muted-foreground">
            {research.status} · {research.author_note}
          </p>
        </section>

        <Card className="bg-surface-muted/40">
          <p className="max-w-4xl text-[15px] leading-relaxed">
            The paper introduces the <strong>Hybrid Attention Temporal Framework (HATF)</strong> for
            predicting student dropout risk early in a course, from the behavioural traces a
            Learning Management System already collects. It combines multi-scale temporal
            convolution, recurrent sequence modelling and temporal attention, with Bayesian-style
            uncertainty estimation and fairness-aware evaluation.
          </p>
          <p className="mt-4 max-w-4xl text-[15px] leading-relaxed">
            <strong>This application is the product side of that work.</strong> It takes the
            architecture and evaluation protocol from the paper and builds the thing an institution
            would actually use: a REST API, an educator dashboard, an explanation for every score,
            and an explicit human-in-the-loop framing.
          </p>
        </Card>

        <Callout tone="warn" icon={<ShieldAlert className="size-4" />} title="On results">
          {research.poc_relationship} The paper reports strong results on real LMS datasets; the
          numbers on this page are this proof of concept&apos;s own measurements on{" "}
          <strong>synthetic data</strong> and should not be read as a reproduction of the
          paper&apos;s results.
        </Callout>

        {/* ================================================================ */}
        <section>
          <SectionHeading
            title="How HATF works"
            description="Each block maps onto a component described in the paper."
            action={<FlaskConical className="size-4 text-muted-foreground" />}
          />

          <div className="grid gap-6 lg:grid-cols-[1.1fr_1fr]">
            <Card padded={false}>
              <pre className="overflow-x-auto p-5 font-mono text-[11px] leading-relaxed text-muted-foreground sm:text-xs">
                {ARCHITECTURE_DIAGRAM}
              </pre>
            </Card>

            <Card>
              <dl>
                <StatRow label="Parameters" value={architecture.num_parameters.toLocaleString()} />
                <StatRow label="Weekly features" value={architecture.num_features} />
                <StatRow
                  label="Convolution kernels"
                  value={`{${architecture.conv_kernel_sizes.join(", ")}}`}
                />
                <StatRow label="Convolution padding" value={architecture.conv_padding} />
                <StatRow label="LSTM" value={`${architecture.lstm_layers}× ${architecture.lstm_direction}`} />
                <StatRow label="Attention heads" value={architecture.attention_heads} />
                <StatRow label="Hidden size" value={architecture.hidden_size} />
                <StatRow label="Dropout" value={architecture.dropout_rate} />
                <StatRow
                  label="Static inputs"
                  value={architecture.static_features_used.join(", ") || "none"}
                />
              </dl>
            </Card>
          </div>

          <div className="mt-6 grid gap-4 lg:grid-cols-2">
            <Callout tone="note" title="Causal convolutions">
              Each convolution is left-padded, so week <em>t</em> can never see week <em>t+1</em>. A
              standard same-padded convolution would silently leak future behaviour into an
              early-week prediction — inflating exactly the metric this system exists to report.
            </Callout>
            <Callout tone="note" title="Sensitive attributes">
              They are{" "}
              <strong>
                {architecture.sensitive_attributes_in_model ? "used as" : "excluded from"}
              </strong>{" "}
              model inputs; the network sees only{" "}
              <code className="font-mono text-xs">
                {architecture.static_features_used.join(", ")}
              </code>
              . Fairness is then measured across gender, age group and academic background rather
              than assumed away.
            </Callout>
          </div>
        </section>

        {/* ================================================================ */}
        {metrics.baselines && (
          <section>
            <SectionHeading
              title="Does HATF actually beat the alternatives?"
              description={`Every model trained under identical conditions on the same ${metrics.baselines.test_students} held-out students. Ablations of HATF are shown in amber.`}
              action={<FlaskConical className="size-4 text-muted-foreground" />}
            />

            <Card padded={false} className="overflow-hidden">
              <div className="overflow-x-auto">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="border-b border-border bg-surface-muted/50 text-left text-xs uppercase tracking-wide text-muted-foreground">
                      <th className="px-4 py-3 font-medium">Model</th>
                      <th className="px-4 py-3 font-medium">ROC-AUC</th>
                      <th className="px-4 py-3 font-medium">F1</th>
                      <th className="hidden px-4 py-3 font-medium sm:table-cell">
                        Week-{Object.values(metrics.baselines.results)[0]?.early_week} AUC
                      </th>
                      <th className="hidden px-4 py-3 font-medium md:table-cell">Params</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(metrics.baselines.results).map(([name, row]) => (
                      <tr
                        key={name}
                        className={cn(
                          "border-b border-border/60 last:border-0",
                          row.family === "proposed" && "bg-accent/5 font-medium",
                        )}
                      >
                        <td className="px-4 py-3">
                          {name}
                          {row.family === "ablation" && (
                            <Chip className="ml-2 bg-amber-500/10 text-amber-700 ring-amber-600/20 dark:text-amber-300">
                              ablation
                            </Chip>
                          )}
                        </td>
                        <td className="px-4 py-3 tabular-nums">{num(row.auc_roc)}</td>
                        <td className="px-4 py-3 tabular-nums">{num(row.f1_score)}</td>
                        <td className="hidden px-4 py-3 tabular-nums text-muted-foreground sm:table-cell">
                          {num(row.early_week_auc)}
                        </td>
                        <td className="hidden px-4 py-3 tabular-nums text-muted-foreground md:table-cell">
                          {row.parameters ? row.parameters.toLocaleString() : "—"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>

            <Callout tone="note" className="mt-4">
              {metrics.baselines.note}
            </Callout>
          </section>
        )}

        {/* ================================================================ */}
        <section>
          <SectionHeading
            title="From research to product"
            action={<Wrench className="size-4 text-muted-foreground" />}
          />
          <div className="grid gap-4 md:grid-cols-3">
            {[
              {
                title: "Research",
                body: "Architecture, early-prediction protocol, fairness-aware evaluation.",
              },
              {
                title: "Engineering",
                body: "Reproducible synthetic data, leakage-controlled feature pipeline, one checkpoint serving every prediction week, calibrated probabilities, REST API, dashboard.",
              },
              {
                title: "Product",
                body: "An explanation for every score, uncertainty surfaced instead of hidden, human-in-the-loop framing, supportive language, concrete advisor actions.",
              },
            ].map(({ title, body }) => (
              <Card key={title}>
                <p className="text-sm font-semibold">{title}</p>
                <p className="mt-2 text-sm leading-relaxed text-muted-foreground">{body}</p>
              </Card>
            ))}
          </div>
        </section>

        {/* ================================================================ */}
        <section>
          <SectionHeading
            title="Model card"
            description="Measured on held-out test students. Synthetic data."
            action={<BookOpen className="size-4 text-muted-foreground" />}
          />

          <div className="mb-5 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <MetricTile
              label="ROC-AUC"
              value={num(Number(card.performance_summary.auc_roc))}
              hint="Pooled across every prediction week."
            />
            <MetricTile label="F1" value={num(Number(card.performance_summary.f1_score))} />
            <MetricTile
              label="Calibration error"
              value={num(Number(card.uncertainty_summary.expected_calibration_error))}
              hint="Expected Calibration Error after Platt scaling."
            />
            <MetricTile
              label="Worst parity gap"
              value={num(Number(card.fairness_summary.worst_demographic_parity_difference))}
              hint={`Largest in ${String(card.fairness_summary.attribute_with_largest_parity_gap)}.`}
            />
          </div>

          <div className="grid gap-6 lg:grid-cols-2">
            <Card>
              <SectionHeading title="Intended use" />
              <p className="text-sm leading-relaxed">{card.intended_use.primary}</p>
              <div className="mt-3 flex flex-wrap gap-2">
                {card.intended_use.users.map((user) => (
                  <Chip key={user}>{user}</Chip>
                ))}
              </div>

              <p className="mb-2 mt-6 text-sm font-semibold">Out of scope</p>
              <ul className="space-y-2 text-sm text-muted-foreground">
                {card.out_of_scope_use.map((item) => (
                  <li key={item} className="flex gap-2">
                    <span className="mt-1.5 size-1 shrink-0 rounded-full bg-rose-500" />
                    {item}
                  </li>
                ))}
              </ul>
            </Card>

            <Card>
              <SectionHeading title="Training data & run" />
              <dl>
                <StatRow label="Source" value={card.training_data.source} />
                <StatRow label="Students" value={card.training_data.students.toLocaleString()} />
                <StatRow label="Weeks" value={card.training_data.weeks} />
                <StatRow label="Features" value={card.training_data.features} />
                <StatRow
                  label="Contains personal data"
                  value={card.training_data.contains_personal_data ? "Yes" : "No"}
                />
                <StatRow label="Epochs run" value={metrics.training.epochs_run} />
                <StatRow label="Best epoch" value={metrics.training.best_epoch} />
                <StatRow
                  label="Training time"
                  value={`${metrics.training.training_seconds.toFixed(0)}s on CPU`}
                />
                <StatRow label="Fairness λ" value={metrics.training.fairness_lambda} />
                <StatRow
                  label="Decision threshold"
                  value={pct(metrics.training.decision_threshold)}
                />
              </dl>
              <p className="mt-3 text-xs leading-relaxed text-muted-foreground">
                {metrics.training.decision_threshold_source}
              </p>
            </Card>
          </div>

          <div className="mt-6 grid gap-4 md:grid-cols-2">
            <Card>
              <SectionHeading title="Limitations" />
              <ul className="space-y-2 text-sm text-muted-foreground">
                {card.limitations.map((item) => (
                  <li key={item} className="flex gap-2">
                    <span className="mt-1.5 size-1 shrink-0 rounded-full bg-amber-500" />
                    {item}
                  </li>
                ))}
              </ul>
            </Card>

            <Card>
              <SectionHeading title="Future work" />
              <ul className="space-y-2 text-sm text-muted-foreground">
                {[
                  "Integration with a real LMS (Moodle / Canvas) under institutional governance.",
                  "Multimodal signals such as forum text.",
                  "Federated learning across institutions so data never leaves campus.",
                  "Intervention tracking: did the outreach actually help?",
                  "Longitudinal evaluation across multiple cohorts.",
                  "Longer term, the same temporal-risk framing could extend to other sequential human-behaviour domains — future research, not part of this POC.",
                ].map((item) => (
                  <li key={item} className="flex gap-2">
                    <span className="mt-1.5 size-1 shrink-0 rounded-full bg-accent" />
                    {item}
                  </li>
                ))}
              </ul>
            </Card>
          </div>
        </section>

        <Callout tone="info" icon={<HandHeart className="size-4" />} title="Responsible AI">
          {card.responsible_ai_note}
        </Callout>
      </div>
    );
  } catch (error) {
    if (error instanceof ApiUnavailableError) return <ApiUnavailablePanel />;
    throw error;
  }
}
