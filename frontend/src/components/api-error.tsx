import { Terminal } from "lucide-react";

import { API_URL } from "@/lib/api";
import { Card } from "@/components/ui";

/**
 * Shown when the FastAPI service cannot be reached.
 *
 * A blank page with a stack trace teaches a reviewer nothing; the exact command
 * to fix it teaches them everything.
 */
export function ApiUnavailablePanel({ detail }: { detail?: string }) {
  return (
    <Card className="mx-auto max-w-2xl">
      <div className="flex items-start gap-3">
        <span className="grid size-9 shrink-0 place-items-center rounded-xl bg-amber-500/10 text-amber-600 ring-1 ring-inset ring-amber-500/25">
          <Terminal className="size-4" />
        </span>
        <div className="min-w-0">
          <h2 className="font-semibold">The HATF API isn&apos;t running</h2>
          <p className="mt-1 text-sm text-muted-foreground">
            This dashboard is a client of the FastAPI service at{" "}
            <code className="rounded bg-surface-muted px-1.5 py-0.5 font-mono text-xs">
              {API_URL}
            </code>
            . Start it from the project root:
          </p>

          <pre className="mt-3 overflow-x-auto rounded-xl bg-slate-950 p-4 text-xs leading-relaxed text-slate-200">
            <code>{`# one-time: build data, features and the model
make pipeline          # Windows: .\\make.ps1 pipeline

# then serve the API
make api               # Windows: .\\make.ps1 api`}</code>
          </pre>

          <p className="mt-3 text-xs text-muted-foreground">
            Point the dashboard elsewhere with{" "}
            <code className="rounded bg-surface-muted px-1.5 py-0.5 font-mono">
              NEXT_PUBLIC_API_URL
            </code>
            .
          </p>
          {detail && (
            <p className="mt-2 text-xs text-muted-foreground">
              <span className="font-medium">Details:</span> {detail}
            </p>
          )}
        </div>
      </div>
    </Card>
  );
}
