# HATF Early Warning — dashboard

The educator-facing interface for the [HATF LMS Early Warning POC](../README.md). Next.js 15 (App
Router), React 19, TypeScript, Tailwind CSS 4 and Recharts.

## Running it

The dashboard is a **pure client of the FastAPI service** — it holds no model and no data of its own.
Start the API first, from the project root:

```bash
make pipeline    # once: build data, features and the model
make api         # http://localhost:8000
```

Then:

```bash
npm install
npm run dev      # http://localhost:3000
```

Point it elsewhere with `NEXT_PUBLIC_API_URL` (see `.env.example`). If the API is unreachable, every
page renders a panel with the exact command to fix it rather than a stack trace.

## Pages

| Route | Purpose |
|---|---|
| `/` | Landing page — what the project is, the measured results, and how to run it |
| `/cohort` | Cohort triage — risk distribution, band breakdown, filterable student table |
| `/students` | Directory, with the demo students surfaced first |
| `/students/[id]` | Trajectory, attention map, behavioural indicators, uncertainty, advisor actions |
| `/fairness` | Week-wise performance, fairness across groups, calibration diagnostics |
| `/research` | The paper, the architecture, and the full model card |

The landing page sits outside the `(app)` route group so it can run full-bleed with its own
navigation; every dashboard route is wrapped by `app/(app)/layout.tsx`, which supplies the header,
the responsible-AI banner and the footer. `/` is fully static and makes no API calls, so it renders
whether or not the FastAPI service is up.

## How it is built

- **Server Components fetch on the server.** Pages arrive rendered — no loading spinners, no
  client-side API keys, no waterfall.
- **State lives in the URL.** The selected week and filters are `?week=5&band=high`, so views are
  shareable and browser back/forward works. `useTransition` keeps the UI responsive during the
  server round-trip.
- **Types mirror the API contract** by hand in `src/lib/types.ts`. The surface is small enough that a
  readable file beats a codegen step.
- **Charts are the only client components.** Recharts needs hooks; everything else stays on the server.
- **Theme is set before paint** by a tiny inline script, so a dark-mode reload never flashes white.
  Light is the default; only an explicit choice from the toggle switches to dark.

## Scripts

| Command | |
|---|---|
| `npm run dev` | Development server on `:3000` |
| `npm run build` | Production build |
| `npm run start` | Serve the production build |
| `npm run typecheck` | `tsc --noEmit` |

## Design intent

This is a support tool, so the visual language stays calm: muted risk colours, no alarm styling on
"high risk", supportive wording on every band, and a responsible-AI banner on every page rather than
buried in a help menu. The header reads *"student support, not surveillance"* because that is the
product decision the whole interface is expressing.
