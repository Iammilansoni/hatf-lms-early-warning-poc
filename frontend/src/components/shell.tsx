"use client";

/** App shell: brand, navigation, theme toggle and the responsible-AI banner. */

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import {
  BookOpen,
  FileText,
  GraduationCap,
  HandHeart,
  LayoutDashboard,
  Moon,
  Scale,
  Sun,
  User,
} from "lucide-react";

import { API_URL } from "@/lib/api";
import { cn, RESPONSIBLE_AI_BANNER } from "@/lib/utils";

const NAV = [
  { href: "/learn", label: "Start here", icon: BookOpen },
  { href: "/cohort", label: "Cohort", icon: LayoutDashboard },
  { href: "/students", label: "Students", icon: User },
  { href: "/fairness", label: "How good & how fair", icon: Scale },
  { href: "/paper", label: "The paper", icon: FileText },
  { href: "/research", label: "Model card", icon: GraduationCap },
];

export function ThemeToggle() {
  const [dark, setDark] = useState(false);

  useEffect(() => {
    setDark(document.documentElement.classList.contains("dark"));
  }, []);

  const toggle = () => {
    const next = !dark;
    setDark(next);
    document.documentElement.classList.toggle("dark", next);
    try {
      localStorage.setItem("hatf-theme", next ? "dark" : "light");
    } catch {
      /* private browsing; the toggle still works for this session */
    }
  };

  return (
    <button
      type="button"
      onClick={toggle}
      aria-label={dark ? "Switch to light theme" : "Switch to dark theme"}
      className="rounded-lg border border-border bg-surface p-2 text-muted-foreground transition hover:text-foreground focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
    >
      {dark ? <Sun className="size-4" /> : <Moon className="size-4" />}
    </button>
  );
}

export function Header() {
  const pathname = usePathname();

  return (
    <header className="aurora sticky top-0 z-40 border-b border-border bg-background/80 backdrop-blur-xl">
      <div className="mx-auto flex max-w-[1400px] items-center gap-4 px-4 py-3 sm:px-6">
        <Link href="/cohort" className="flex items-center gap-2.5 shrink-0">
          <span className="grid size-9 place-items-center rounded-xl bg-accent/15 text-accent ring-1 ring-inset ring-accent/25">
            <HandHeart className="size-5" />
          </span>
          <span className="leading-tight">
            <span className="block text-sm font-semibold tracking-tight">HATF Early Warning</span>
            <span className="block text-[11px] text-muted-foreground">
              Student support, not surveillance
            </span>
          </span>
        </Link>

        <nav className="ml-auto flex min-w-0 items-center gap-1 overflow-x-auto py-0.5 pr-1">
          {NAV.map(({ href, label, icon: Icon }) => {
            const active = pathname === href || pathname.startsWith(`${href}/`);
            return (
              <Link
                key={href}
                href={href}
                className={cn(
                  "flex items-center gap-1.5 whitespace-nowrap rounded-lg px-3 py-2 text-sm font-medium transition",
                  active
                    ? "bg-accent/12 text-accent ring-1 ring-inset ring-accent/25"
                    : "text-muted-foreground hover:bg-surface-muted hover:text-foreground",
                )}
              >
                <Icon className="size-4" />
                <span className="hidden sm:inline">{label}</span>
              </Link>
            );
          })}
        </nav>
        <div className="shrink-0">
          <ThemeToggle />
        </div>
      </div>
    </header>
  );
}

export function ResponsibleAiBanner() {
  return (
    <div className="border-b border-border bg-surface-muted/60">
      <div className="mx-auto flex max-w-[1400px] items-start gap-2.5 px-4 py-2.5 text-xs leading-relaxed text-muted-foreground sm:px-6">
        <HandHeart className="mt-0.5 size-3.5 shrink-0 text-accent" />
        <p>
          <span className="font-semibold text-foreground">Decision support, not a verdict.</span>{" "}
          {RESPONSIBLE_AI_BANNER.replace(
            "This system is a decision-support tool. It does not replace human judgement. ",
            "",
          )}{" "}
          <span className="opacity-80">All data shown is synthetic.</span>
        </p>
      </div>
    </div>
  );
}

export function Footer() {
  return (
    <footer className="mt-16 border-t border-border">
      <div className="mx-auto flex max-w-[1400px] flex-col gap-2 px-4 py-8 text-xs text-muted-foreground sm:flex-row sm:items-center sm:justify-between sm:px-6">
        <p>
          <span className="font-medium text-foreground">HATF LMS Early Warning POC</span> — a
          research-to-product proof of concept by Milan Soni.{" "}
          <Link href="/" className="font-medium text-accent underline-offset-4 hover:underline">
            Project overview
          </Link>
        </p>
        <p>
          Synthetic data only. Not validated for production use.{" "}
          <a
            href={`${API_URL}/docs`}
            target="_blank"
            rel="noreferrer"
            className="font-medium text-accent underline-offset-4 hover:underline"
          >
            API docs
          </a>
        </p>
      </div>
    </footer>
  );
}
