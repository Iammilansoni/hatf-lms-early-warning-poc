import type { Metadata } from "next";

import "./globals.css";

export const metadata: Metadata = {
  title: {
    default: "HATF Early Warning — reach students before they disappear",
    template: "%s · HATF Early Warning",
  },
  description:
    "An accepted research paper turned into a working product: early dropout prediction for Learning Management Systems, with explanations, calibrated uncertainty and fairness measurement. Synthetic data, decision support only.",
  authors: [{ name: "Milan Soni" }],
  keywords: [
    "early warning system",
    "dropout prediction",
    "learning analytics",
    "HATF",
    "temporal attention",
    "responsible AI",
  ],
};

/**
 * Applied before first paint so a dark-mode reload never flashes white.
 * Kept inline and tiny for exactly that reason.
 *
 * Light is the default: this is a tool an educator might have open all day, and
 * the palette is designed light-first. The OS preference is deliberately not
 * consulted — only an explicit choice from the toggle switches to dark.
 */
const THEME_SCRIPT = `
(function () {
  try {
    if (localStorage.getItem('hatf-theme') === 'dark') {
      document.documentElement.classList.add('dark');
    }
  } catch (e) {}
})();
`;

/**
 * The root layout owns the document and the theme, nothing else.
 *
 * The dashboard chrome (header, responsible-AI banner, footer, the 1400px
 * content column) lives in `app/(app)/layout.tsx` instead, so the landing page
 * at `/` can run full-bleed with its own navigation.
 */
export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: THEME_SCRIPT }} />
      </head>
      <body className="min-h-screen antialiased">{children}</body>
    </html>
  );
}
