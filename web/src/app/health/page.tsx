"use client";

import React, { useEffect, useState } from "react";
import { AlertCircle, CheckCircle2, RefreshCw, XCircle } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { useAuth } from "@/components/auth-provider";
import { api } from "@/lib/api";
import type { ArtifactsResponse } from "@/types/backproof";

export default function HealthPage() {
  const { token } = useAuth();
  const [artifacts, setArtifacts] = useState<ArtifactsResponse | null>(null);
  const [deps, setDeps] = useState<Record<string, boolean> | null>(null);
  const [day7, setDay7] = useState<string | null>(null);
  const [dataNote, setDataNote] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function loadAll() {
    setError(null);
    try {
      const [h, a, d7, dn] = await Promise.all([
        api.health(),
        api.artifacts(),
        api.report("day7_summary"),
        api.report("data_note"),
      ]);
      setDeps(h.dependencies);
      setArtifacts(a);
      setDay7(d7.content);
      setDataNote(dn.content);
    } catch (err) {
      setError(
        err instanceof Error
          ? `${err.message} (make sure FastAPI is running at ${api.baseUrl})`
          : "Failed to load health status."
      );
    }
  }

  useEffect(() => {
    loadAll();
  }, []);

  async function handleReproduce() {
    if (!token) {
      setError("Please sign in on the Login page to rebuild non-final reports.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      await api.reproduce(token);
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Reproduce failed.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">Data &amp; model health</h1>
          <p className="text-sm text-muted-foreground">Live artifact readiness from FastAPI. Zero simulated numbers.</p>
        </div>
        <Button onClick={handleReproduce} disabled={busy} variant="outline">
          <RefreshCw className={busy ? "h-4 w-4 animate-spin" : "h-4 w-4"} />
          Rebuild non-final reports
        </Button>
      </div>

      {error && (
        <div className="flex items-start gap-2 rounded-md border border-red-200 bg-red-50 p-3 text-sm text-red-700">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {deps && (
        <Card>
          <CardHeader>
            <CardTitle>Python backend dependencies</CardTitle>
            <CardDescription>Checked live on the FastAPI server.</CardDescription>
          </CardHeader>
          <CardContent className="flex flex-wrap gap-2">
            {Object.entries(deps).map(([name, installed]) => (
              <Badge key={name} variant={installed ? "success" : "warning"}>
                {installed ? <CheckCircle2 className="h-3 w-3" /> : <XCircle className="h-3 w-3" />}
                {name}
              </Badge>
            ))}
          </CardContent>
        </Card>
      )}

      {artifacts && (
        <Card>
          <CardHeader>
            <CardTitle>
              Artifacts present: {artifacts.present_count} / {artifacts.total_count}
            </CardTitle>
            <CardDescription>Last checked: {artifacts.checked_at_utc}</CardDescription>
          </CardHeader>
          <CardContent className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b bg-muted/60 text-muted-foreground">
                <tr>
                  <th className="px-3 py-2">Artifact</th>
                  <th className="px-3 py-2">Path</th>
                  <th className="px-3 py-2">Status</th>
                  <th className="px-3 py-2 text-right">Size (bytes)</th>
                </tr>
              </thead>
              <tbody className="divide-y">
                {Object.entries(artifacts.artifacts).map(([k, info]) => (
                  <tr key={k}>
                    <td className="px-3 py-2 font-medium">{k}</td>
                    <td className="px-3 py-2 font-mono text-muted-foreground">{info.path}</td>
                    <td className="px-3 py-2">
                      {info.present ? (
                        <Badge variant="success">Present</Badge>
                      ) : (
                        <Badge variant="outline">Missing</Badge>
                      )}
                    </td>
                    <td className="px-3 py-2 text-right font-mono">{info.size_bytes.toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </CardContent>
        </Card>
      )}

      <div className="grid gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle>Day 7 summary</CardTitle>
          </CardHeader>
          <CardContent>
            <pre className="max-h-96 overflow-auto whitespace-pre-wrap rounded-md border bg-muted p-3 text-xs">
              {day7 ?? "Pending (start FastAPI to view live report)."}
            </pre>
          </CardContent>
        </Card>
        <Card>
          <CardHeader>
            <CardTitle>Data note</CardTitle>
          </CardHeader>
          <CardContent>
            <pre className="max-h-96 overflow-auto whitespace-pre-wrap rounded-md border bg-muted p-3 text-xs">
              {dataNote ?? "Pending (start FastAPI to view live report)."}
            </pre>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
