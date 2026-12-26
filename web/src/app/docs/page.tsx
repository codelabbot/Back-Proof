"use client";

import React, { useEffect, useState } from "react";
import { AlertCircle } from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { api } from "@/lib/api";
import { cn } from "@/lib/utils";

const DOCS = [
  { key: "final_report", label: "Final report (<= 6 pages)" },
  { key: "demo_script", label: "2-minute demo script" },
  { key: "declarations", label: "Declarations log" },
] as const;

export default function DocsPage() {
  const [active, setActive] = useState<string>("final_report");
  const [content, setContent] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setError(null);
    api
      .report(active)
      .then((res) => setContent(res.content))
      .catch((err) =>
        setError(
          err instanceof Error
            ? `${err.message} (make sure FastAPI is running at ${api.baseUrl})`
            : "Could not load document."
        )
      );
  }, [active]);

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">Report &amp; demo</h1>
        <p className="text-sm text-muted-foreground">
          Generated from real repository result files. Past posts suggest, but do not prove, future results.
        </p>
      </div>

      <div className="flex flex-wrap gap-2">
        {DOCS.map((d) => (
          <button
            key={d.key}
            type="button"
            onClick={() => setActive(d.key)}
            className={cn(
              "rounded-md border px-3 py-1.5 text-sm font-medium",
              active === d.key ? "border-primary bg-primary/10 text-primary" : "bg-card text-muted-foreground hover:bg-muted"
            )}
          >
            {d.label}
          </button>
        ))}
      </div>

      {error && (
        <div className="flex items-start gap-2 rounded-md border border-red-200 bg-red-50 p-3 text-sm text-red-700">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      <Card>
        <CardHeader>
          <CardTitle>{DOCS.find((d) => d.key === active)?.label}</CardTitle>
          <CardDescription>Served read-only from the FastAPI allowlist.</CardDescription>
        </CardHeader>
        <CardContent>
          <pre className="max-h-[65vh] overflow-auto whitespace-pre-wrap rounded-md border bg-muted p-4 text-xs leading-relaxed">
            {content ?? "Loading..."}
          </pre>
        </CardContent>
      </Card>
    </div>
  );
}
