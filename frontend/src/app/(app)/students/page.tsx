import Link from "next/link";
import { ArrowRight } from "lucide-react";

import { ApiUnavailablePanel } from "@/components/api-error";
import { StudentSearch } from "@/components/controls";
import { Card, Chip, RiskBadge, RiskBar, SectionHeading } from "@/components/ui";
import { api, ApiUnavailableError, resolveWeek } from "@/lib/api";
import { pct } from "@/lib/utils";

export const dynamic = "force-dynamic";
export const metadata = { title: "Students" };

type SearchParams = Promise<Record<string, string | string[] | undefined>>;

/** A directory page, so the demo students are always one click away. */
export default async function StudentsPage({ searchParams }: { searchParams: SearchParams }) {
  const params = await searchParams;

  try {
    const health = await api.health();
    const week = resolveWeek(params.week, health);
    const [students, cohort] = await Promise.all([api.students(), api.cohort(week)]);

    const byId = new Map(cohort.students.map((s) => [s.student_id, s]));
    const demo = students.demo_student_ids
      .map((id) => byId.get(id))
      .filter((s): s is NonNullable<typeof s> => Boolean(s));

    return (
      <div className="animate-rise space-y-8">
        <section className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <h1 className="text-2xl font-semibold tracking-tight sm:text-3xl">Students</h1>
            <p className="mt-1.5 max-w-2xl text-sm text-muted-foreground">
              {students.count.toLocaleString()} simulated students. Scores shown at week {week}.
            </p>
          </div>
          <StudentSearch
            students={students.student_ids}
            demoIds={students.demo_student_ids}
            week={week}
          />
        </section>

        <section>
          <SectionHeading
            title="Demo students"
            description="Ordinary members of the cohort, selected after generation because their simulated risk lands cleanly in a band, then renamed. All of them are held-out test students."
          />
          <div className="grid gap-4 md:grid-cols-3">
            {demo.map((student) => (
              <Link
                key={student.student_id}
                href={`/students/${encodeURIComponent(student.student_id)}?week=${week}`}
                className="group"
              >
                <Card className="h-full transition hover:border-accent/40 hover:shadow-md">
                  <div className="flex items-start justify-between gap-2">
                    <span className="font-mono text-xs font-medium">{student.student_id}</span>
                    <RiskBadge level={student.risk_level} size="sm" />
                  </div>
                  <p className="mt-4 text-3xl font-semibold tabular-nums tracking-tight">
                    {pct(student.risk_probability)}
                  </p>
                  <p className="mt-1 text-xs text-muted-foreground">
                    Confidence {pct(student.confidence_score)} · ±
                    {student.uncertainty_std.toFixed(3)}
                  </p>
                  <div className="mt-4 flex items-center gap-2">
                    <Chip>{student.course_id}</Chip>
                    <Chip tone="accent">{student.split}</Chip>
                  </div>
                  <p className="mt-4 inline-flex items-center gap-1 text-xs font-medium text-accent opacity-0 transition group-hover:opacity-100">
                    Open detail <ArrowRight className="size-3" />
                  </p>
                </Card>
              </Link>
            ))}
          </div>
        </section>

        <section>
          <SectionHeading title="All students" description="Sorted by risk at the selected week." />
          <Card padded={false} className="overflow-hidden">
            <div className="max-h-[36rem] overflow-auto">
              <table className="w-full text-sm">
                <thead className="sticky top-0 z-10">
                  <tr className="border-b border-border bg-surface text-left text-xs uppercase tracking-wide text-muted-foreground">
                    <th className="px-4 py-3 font-medium">Student</th>
                    <th className="px-4 py-3 font-medium">Risk</th>
                    <th className="px-4 py-3 font-medium">Band</th>
                    <th className="hidden px-4 py-3 font-medium md:table-cell">Confidence</th>
                    <th className="hidden px-4 py-3 font-medium lg:table-cell">Course</th>
                  </tr>
                </thead>
                <tbody>
                  {cohort.students.map((student) => (
                    <tr
                      key={student.student_id}
                      className="border-b border-border/60 transition last:border-0 hover:bg-surface-muted/50"
                    >
                      <td className="px-4 py-2.5">
                        <Link
                          href={`/students/${encodeURIComponent(student.student_id)}?week=${week}`}
                          className="font-mono text-xs hover:text-accent"
                        >
                          {student.student_id}
                        </Link>
                      </td>
                      <td className="w-48 px-4 py-2.5">
                        <RiskBar value={student.risk_probability} level={student.risk_level} />
                      </td>
                      <td className="px-4 py-2.5">
                        <RiskBadge level={student.risk_level} size="sm" />
                      </td>
                      <td className="hidden px-4 py-2.5 tabular-nums text-muted-foreground md:table-cell">
                        {pct(student.confidence_score)}
                      </td>
                      <td className="hidden px-4 py-2.5 text-muted-foreground lg:table-cell">
                        {student.course_id}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        </section>
      </div>
    );
  } catch (error) {
    if (error instanceof ApiUnavailableError) return <ApiUnavailablePanel />;
    throw error;
  }
}
