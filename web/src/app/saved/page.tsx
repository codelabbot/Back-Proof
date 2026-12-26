"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { AlertCircle, CheckCircle2, FolderOpen, LogIn, Trash2 } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { useAuth } from "@/components/auth-provider";
import { usePlanner } from "@/components/planner-provider";
import { api } from "@/lib/api";
import { formatINR } from "@/lib/utils";
import type { SavedPlanSummary } from "@/types/backproof";

export default function SavedPlansPage() {
  const router = useRouter();
  const { user, token, loading } = useAuth();
  const {
    setBriefText,
    setParsedBrief,
    setBudget,
    setProfile,
    setCandidates,
    setPlan,
    setApprovedAt,
    setDisagreementText,
  } = usePlanner();

  const [plans, setPlans] = useState<SavedPlanSummary[]>([]);
  const [busyId, setBusyId] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function refresh() {
    if (!token) return;
    setError(null);
    try {
      const res = await api.listSavedPlans(token);
      setPlans(res.plans);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load saved plans.");
    }
  }

  useEffect(() => {
    refresh();
  }, [token]);

  async function handleLoad(id: number) {
    if (!token) return;
    setBusyId(id);
    setError(null);
    try {
      const res = await api.getSavedPlan(token, id);
      const s = res.saved;
      setBriefText(s.brief_text);
      setParsedBrief(s.parsed_brief);
      setBudget(s.budget_inr);
      setProfile(s.profile);
      setCandidates(s.candidates);
      setPlan(s.plan);
      setApprovedAt(s.approved_at_utc);
      setDisagreementText(null);
      router.push("/");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load plan.");
    } finally {
      setBusyId(null);
    }
  }

  async function handleDelete(id: number) {
    if (!token) return;
    setBusyId(id);
    setError(null);
    try {
      await api.deleteSavedPlan(token, id);
      setPlans((prev) => prev.filter((p) => p.id !== id));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not delete plan.");
    } finally {
      setBusyId(null);
    }
  }

  if (loading) {
    return <p className="py-12 text-center text-sm text-muted-foreground">Checking session...</p>;
  }

  if (!user || !token) {
    return (
      <Card className="mx-auto max-w-lg py-6 text-center">
        <CardHeader>
          <CardTitle>Sign in to access saved plans</CardTitle>
          <CardDescription>
            Campaign briefs, budgets, creator pools, and approvals are stored privately per account in SQLite.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <Link
            href="/login"
            className="inline-flex h-9 items-center gap-2 rounded-md bg-primary px-4 text-sm font-medium text-primary-foreground hover:bg-primary/90"
          >
            <LogIn className="h-4 w-4" />
            Go to sign in
          </Link>
        </CardContent>
      </Card>
    );
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">Saved plans</h1>
        <p className="text-sm text-muted-foreground">
          Signed in as <span className="font-medium text-foreground">{user.email}</span> · Stored persistently in SQLite.
        </p>
      </div>

      {error && (
        <div className="flex items-start gap-2 rounded-md border border-red-300 bg-red-50 p-3 text-sm text-red-700 dark:border-red-500/30 dark:bg-red-500/10 dark:text-red-300">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {plans.length === 0 ? (
        <Card>
          <CardContent className="py-10 text-center text-sm text-muted-foreground">
            No saved plans yet. Build a plan on the Planner page and click <strong>Save plan</strong>.
          </CardContent>
        </Card>
      ) : (
        <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
          {plans.map((p) => (
            <Card key={p.id} className="flex flex-col justify-between transition-shadow hover:shadow-md">
              <CardHeader className="space-y-2">
                <div className="flex items-start justify-between gap-2">
                  <CardTitle className="line-clamp-1">{p.title}</CardTitle>
                  {p.approved_at_utc ? (
                    <Badge variant="success">
                      <CheckCircle2 className="h-3 w-3" />
                      Approved
                    </Badge>
                  ) : (
                    <Badge variant="outline">{p.status}</Badge>
                  )}
                </div>
                <CardDescription className="line-clamp-2">
                  {p.brief_text || "No brief text saved."}
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-4">
                <div className="grid grid-cols-2 gap-2 rounded-md border bg-muted/50 p-2.5 text-xs">
                  <div>
                    <p className="text-muted-foreground">Budget</p>
                    <p className="font-mono font-semibold">{formatINR(p.budget_inr)}</p>
                  </div>
                  <div>
                    <p className="text-muted-foreground">Profile</p>
                    <p className="font-semibold">{p.profile}</p>
                  </div>
                  <div>
                    <p className="text-muted-foreground">Spend</p>
                    <p className="font-mono">{formatINR(p.total_spend_inr)}</p>
                  </div>
                  <div>
                    <p className="text-muted-foreground">Saved</p>
                    <p>{new Date(p.updated_at_utc).toLocaleDateString()}</p>
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <Button size="sm" className="flex-1" disabled={busyId === p.id} onClick={() => handleLoad(p.id)}>
                    <FolderOpen className="h-3.5 w-3.5" />
                    Load plan
                  </Button>
                  <Button
                    size="sm"
                    variant="outline"
                    disabled={busyId === p.id}
                    onClick={() => handleDelete(p.id)}
                    aria-label="Delete saved plan"
                  >
                    <Trash2 className="h-3.5 w-3.5 text-red-500" />
                  </Button>
                </div>
              </CardContent>
            </Card>
          ))}
        </div>
      )}
    </div>
  );
}
