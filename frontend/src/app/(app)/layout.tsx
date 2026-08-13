import { Footer, Header, ResponsibleAiBanner } from "@/components/shell";

/**
 * Chrome for every dashboard route. The landing page at `/` deliberately sits
 * outside this group so it can run edge-to-edge.
 */
export default function AppLayout({ children }: { children: React.ReactNode }) {
  return (
    <>
      <Header />
      <ResponsibleAiBanner />
      <main className="mx-auto max-w-[1400px] px-4 py-8 sm:px-6">{children}</main>
      <Footer />
    </>
  );
}
