import Link from "next/link";

/**
 * Root 404. It sits outside the `(app)` group, so it draws no dashboard chrome
 * and has to stand on its own.
 */
export default function NotFound() {
  return (
    <div className="aurora grid min-h-screen place-items-center px-6">
      <div className="mx-auto max-w-xl rounded-2xl border border-border bg-surface p-8 text-center shadow-sm">
        <p className="font-mono text-xs uppercase tracking-[0.2em] text-muted-foreground">404</p>
        <h2 className="mt-2 text-lg font-semibold">Page not found</h2>
        <p className="mt-2 text-sm text-muted-foreground">
          That route doesn&apos;t exist in this project.
        </p>
        <div className="mt-6 flex flex-wrap justify-center gap-3">
          <Link
            href="/cohort"
            className="rounded-lg bg-accent px-4 py-2 text-sm font-medium text-white transition hover:opacity-90"
          >
            Back to the cohort
          </Link>
          <Link
            href="/"
            className="rounded-lg border border-border bg-surface px-4 py-2 text-sm font-medium transition hover:bg-surface-muted"
          >
            Project overview
          </Link>
        </div>
      </div>
    </div>
  );
}
