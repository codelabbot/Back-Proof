"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { Activity, BarChart3, CheckCircle2, Clock, FileText, MessageSquare } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { usePlanner } from "@/components/planner-provider";
import { cn } from "@/lib/utils";

const NAV_ITEMS = [
  { href: "/", label: "Planner", icon: BarChart3 },
  { href: "/copilot", label: "Disagreements & chat", icon: MessageSquare },
  { href: "/health", label: "Data & model health", icon: Activity },
  { href: "/docs", label: "Report & demo", icon: FileText },
];

export function AppNav() {
  const pathname = usePathname();
  const { approvedAt } = usePlanner();

  return (
    <header className="sticky top-0 z-30 border-b bg-card/95 backdrop-blur">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
        <div className="flex items-center gap-6">
          <Link href="/" className="flex items-center gap-2 font-semibold tracking-tight text-foreground">
            <span className="flex h-8 w-8 items-center justify-center rounded-md bg-primary text-primary-foreground text-sm font-bold">
              BP
            </span>
            <span>BackProof</span>
          </Link>
          <nav className="flex items-center gap-1">
            {NAV_ITEMS.map(({ href, label, icon: Icon }) => {
              const active = pathname === href;
              return (
                <Link
                  key={href}
                  href={href}
                  className={cn(
                    "inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-sm font-medium transition-colors",
                    active
                      ? "bg-primary/10 text-primary"
                      : "text-muted-foreground hover:bg-muted hover:text-foreground"
                  )}
                >
                  <Icon className="h-4 w-4" />
                  <span>{label}</span>
                </Link>
              );
            })}
          </nav>
        </div>

        {approvedAt ? (
          <Badge variant="success">
            <CheckCircle2 className="h-3.5 w-3.5" />
            Approved for spend
          </Badge>
        ) : (
          <Badge variant="warning">
            <Clock className="h-3.5 w-3.5" />
            Pending approval (Rs 0 spent)
          </Badge>
        )}
      </div>
    </header>
  );
}
