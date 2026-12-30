"use client";

import React, { useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { AlertCircle, CheckCircle2, Download, Play, Save, Upload } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { useAuth } from "@/components/auth-provider";
import { usePlanner } from "@/components/planner-provider";
import { api } from "@/lib/api";
import { cn, formatINR, formatNum } from "@/lib/utils";
import type { CandidateCreator, RiskProfile } from "@/types/backproof";

const PROFILES: RiskProfile[] = ["Cautious", "Balanced", "Bold"];

export default function PlannerPage() {
  const {
    briefText,
    setBriefText,
    parsedBrief,
    setParsedBrief,
    budget,
    setBudget,
    profile,
    setProfile,
    candidates,
    setCandidates,
    plan,
    setPlan,
    approvedAt,
    setApprovedAt,
    resetApproval,
    addUsageLog,
    setDisagreementText,
  } = usePlanner();

  const { token } = useAuth();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [saveNotice, setSaveNotice] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<"rejected" | "sensitivity">("rejected");

  async function handleSaveToWorkspace() {
    if (!token) {
      setError("Please sign in on the Login page to save your brief and plan.");
      return;
    }
    setBusy(true);
    setError(null);
    setSaveNotice(null);
    try {
      const title = briefText.trim()
        ? briefText.trim().slice(0, 48)
        : `${profile} plan — ${formatINR(budget)}`;
      const res = await api.savePlan(token, {
        title,
        brief_text: briefText,
        parsed_brief: parsedBrief,
        budget_inr: budget,
        profile,
        candidates,
        plan,
        approved_at_utc: approvedAt,
      });
      setSaveNotice(`Saved "${res.saved.title}" to your workspace.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not save plan.");
    } finally {
      setBusy(false);
    }
  }

  async function runOptimize(nextCands = candidates, nextBudget = budget, nextProfile = profile) {
    if (!nextCands.length) {
      setPlan(null);
      return;
    }
    const nextPlan = await api.buildPlan(nextCands, nextBudget, nextProfile);
    setPlan(nextPlan);
    setDisagreementText(null);
  }

  async function handleBuildPlan() {
    setBusy(true);
    setError(null);
    try {
      let effBudget = budget;
      if (briefText.trim()) {
        const res = await api.parseBrief(briefText);
        setParsedBrief(res.parsed_brief);
        addUsageLog(res.usage_log);
        const parsedBudget = res.parsed_brief.limits?.budget_inr;
        if (typeof parsedBudget === "number" && parsedBudget > 0) {
          effBudget = Math.round(parsedBudget);
          setBudget(effBudget);
        }
      }
      resetApproval();
      await runOptimize(candidates, effBudget, profile);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to build plan.");
    } finally {
      setBusy(false);
    }
  }

  async function handleProfileChange(next: RiskProfile) {
    setProfile(next);
    resetApproval();
    if (!candidates.length) return;
    setBusy(true);
    setError(null);
    try {
      await runOptimize(candidates, budget, next);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to re-run planner.");
    } finally {
      setBusy(false);
    }
  }

  async function handleUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setError(null);
    try {
      const text = await file.text();
      const parsed = JSON.parse(text) as unknown;
      if (!Array.isArray(parsed)) {
        throw new Error("Uploaded JSON must be an array of candidate creator objects.");
      }
      const next = parsed as CandidateCreator[];
      setCandidates(next);
      resetApproval();
      await runOptimize(next, budget, profile);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load candidate file.");
    }
  }

  async function handleApprove() {
    if (!plan) return;
    if (!token) {
      setError("Please sign in on the Login page before approving a spending plan.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const res = await api.approvePlan(plan, token);
      setApprovedAt(res.record.approved_at_utc);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Approval failed.");
    } finally {
      setBusy(false);
    }
  }

  function handleDownloadJson() {
    if (!plan) return;
    const blob = new Blob([JSON.stringify(plan, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "backproof_plan.json";
    a.click();
    URL.revokeObjectURL(url);
  }

  const rangeData = (plan?.selected || []).map((c) => ({
    creator: c.channel_id,
    "Low views": Math.round(c.low_views_weighted),
    "Expected views": Math.round(c.expected_views_weighted),
  }));

  const decompData = (plan?.selected || []).map((c) => ({
    creator: c.channel_id,
    "Base value": Number(c.base_value.toFixed(1)),
    "Trend boost": Number(c.trend_boost.toFixed(1)),
    "Risk penalty": -Number(c.risk_penalty.toFixed(1)),
    "Auditor penalty": -Number(c.auditor_penalty.toFixed(1)),
  }));

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">Creator spending planner</h1>
          <p className="text-sm text-muted-foreground">
            All calculations run in the FastAPI + OR-Tools backend. Nothing is spent without explicit approval.
          </p>
        </div>
        <label className="inline-flex cursor-pointer items-center gap-2 rounded-md border bg-card px-3 py-2 text-xs font-medium hover:bg-muted">
          <Upload className="h-3.5 w-3.5" />
          <span>Upload candidate JSON ({candidates.length} loaded)</span>
          <input type="file" accept=".json" className="hidden" onChange={handleUpload} />
        </label>
      </div>

      {error && (
        <div className="flex items-start gap-2 rounded-md border border-red-300 bg-red-50 p-3 text-sm text-red-700 dark:border-red-500/30 dark:bg-red-500/10 dark:text-red-300">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Brief & controls */}
      <div className="grid gap-4 lg:grid-cols-3">
        <Card className="lg:col-span-2">
          <CardHeader>
            <CardTitle>Campaign brief</CardTitle>
            <CardDescription>
              Describe goals, topics, budget, and topics to avoid. Numeric limits are never invented.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-3">
            <textarea
              value={briefText}
              onChange={(e) => {
                setBriefText(e.target.value);
                resetApproval();
              }}
              rows={3}
              placeholder="Example: Promote our developer laptop launch to Indian tech creators. Budget Rs 10,00,000. Focus on coding and benchmarks. Avoid gambling or crypto."
              className="w-full rounded-md border bg-background px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-primary/40"
            />
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2">
                <Button onClick={handleBuildPlan} disabled={busy}>
                  <Play className="h-4 w-4" />
                  {busy ? "Running planner..." : "Parse brief & build plan"}
                </Button>
                <Button variant="outline" onClick={handleSaveToWorkspace} disabled={busy}>
                  <Save className="h-4 w-4" />
                  Save plan
                </Button>
              </div>
              <span className="text-xs text-muted-foreground">
                {saveNotice ?? (approvedAt ? `Approved at ${approvedAt}` : "Pending approval — Rs 0 spent until you approve.")}
              </span>
            </div>
            {parsedBrief && (
              <pre className="max-h-40 overflow-auto rounded-md border bg-muted p-3 text-xs">
                {JSON.stringify(parsedBrief, null, 2)}
              </pre>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Budget &amp; risk profile</CardTitle>
            <CardDescription>Adjusting controls resets approval immediately.</CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div>
              <label className="mb-1 block text-xs font-medium text-muted-foreground">Campaign budget (INR)</label>
              <input
                type="number"
                min={10000}
                step={50000}
                value={budget}
                onChange={(e) => {
                  const val = Math.max(10000, Number(e.target.value) || 0);
                  setBudget(val);
                  resetApproval();
                }}
                className="w-full rounded-md border bg-background px-3 py-2 text-sm"
              />
            </div>
            <div>
              <label className="mb-1.5 block text-xs font-medium text-muted-foreground">Risk profile</label>
              <div className="grid grid-cols-3 gap-1 rounded-md border bg-muted p-1">
                {PROFILES.map((p) => (
                  <button
                    key={p}
                    type="button"
                    onClick={() => handleProfileChange(p)}
                    className={cn(
                      "rounded px-2 py-1.5 text-xs font-medium transition-colors",
                      profile === p ? "bg-card text-primary shadow-sm" : "text-muted-foreground hover:text-foreground"
                    )}
                  >
                    {p}
                  </button>
                ))}
              </div>
            </div>
            <p className="text-[11px] text-muted-foreground">
              Limits: 4+ creators · max 2 at 1M+ followers · max 3 posts &amp; 35% budget each.
            </p>
          </CardContent>
        </Card>
      </div>

      {/* Honest empty state */}
      {!candidates.length && (
        <Card className="border-amber-300 bg-amber-50/70 dark:border-amber-500/30 dark:bg-amber-500/10">
          <CardContent className="flex items-start gap-3 py-5 text-sm text-amber-900 dark:text-amber-200">
            <AlertCircle className="mt-0.5 h-5 w-5 shrink-0" />
            <div>
              <p className="font-semibold">No candidate creator pool loaded</p>
              <p className="mt-1 text-xs">
                Collect real data via <code className="rounded bg-amber-100 px-1 dark:bg-amber-500/20">python scripts/download_data.py</code>{" "}
                (requires <code className="rounded bg-amber-100 px-1 dark:bg-amber-500/20">data/seed_channels.csv</code> and server-side{" "}
                <code className="rounded bg-amber-100 px-1 dark:bg-amber-500/20">YOUTUBE_API_KEY</code>) or upload a candidate JSON array above.
                No synthetic creators are fabricated.
              </p>
            </div>
          </CardContent>
        </Card>
      )}

      {plan && plan.status === "infeasible" && (
        <Card className="border-red-200 bg-red-50">
          <CardContent className="py-4 text-sm text-red-700">
            <strong>Plan infeasible:</strong> {plan.reason}
          </CardContent>
        </Card>
      )}

      {plan && plan.status !== "infeasible" && plan.totals && (
        <>
          {/* KPIs */}
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <Card>
              <CardHeader className="pb-2">
                <CardDescription>Total spend</CardDescription>
                <CardTitle className="text-2xl">{formatINR(plan.total_spend_inr)}</CardTitle>
              </CardHeader>
              <CardContent className="text-xs text-muted-foreground">
                Remaining {formatINR(plan.remaining_budget_inr)}
              </CardContent>
            </Card>
            <Card>
              <CardHeader className="pb-2">
                <CardDescription>Creators selected</CardDescription>
                <CardTitle className="text-2xl">{plan.n_selected_creators}</CardTitle>
              </CardHeader>
              <CardContent className="text-xs text-muted-foreground">
                {plan.n_selected_1m_plus} with 1M+ followers
              </CardContent>
            </Card>
            <Card>
              <CardHeader className="pb-2">
                <CardDescription>Weighted views (low – expected)</CardDescription>
                <CardTitle className="text-xl">
                  {formatNum(plan.totals.low_views_weighted)} – {formatNum(plan.totals.expected_views_weighted)}
                </CardTitle>
              </CardHeader>
              <CardContent className="text-xs text-muted-foreground">
                Past posts suggest, not prove, future results
              </CardContent>
            </Card>
            <Card>
              <CardHeader className="pb-2">
                <CardDescription>Net objective value</CardDescription>
                <CardTitle className="text-2xl">{formatNum(plan.totals.net_value, 1)}</CardTitle>
              </CardHeader>
              <CardContent className="text-xs text-muted-foreground">
                Trend +{formatNum(plan.totals.trend_boost)} · Audit -{formatNum(plan.totals.auditor_penalty)}
              </CardContent>
            </Card>
          </div>

          {/* Recharts */}
          <div className="grid gap-4 lg:grid-cols-2">
            <Card>
              <CardHeader>
                <CardTitle>View estimate ranges</CardTitle>
                <CardDescription>Weighted low (q10) vs expected views per selected creator.</CardDescription>
              </CardHeader>
              <CardContent className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={rangeData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" />
                    <XAxis dataKey="creator" fontSize={12} stroke="hsl(var(--muted-foreground))" />
                    <YAxis fontSize={12} stroke="hsl(var(--muted-foreground))" />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "hsl(var(--card))",
                        borderColor: "hsl(var(--border))",
                        color: "hsl(var(--foreground))",
                        borderRadius: "8px",
                      }}
                    />
                    <Legend />
                    <Bar dataKey="Low views" fill="#94a3b8" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="Expected views" fill="#1d4ed8" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>Value decomposition</CardTitle>
                <CardDescription>Separate Trend boost, Risk penalty, and Auditor penalty terms.</CardDescription>
              </CardHeader>
              <CardContent className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={decompData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" />
                    <XAxis dataKey="creator" fontSize={12} stroke="hsl(var(--muted-foreground))" />
                    <YAxis fontSize={12} stroke="hsl(var(--muted-foreground))" />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "hsl(var(--card))",
                        borderColor: "hsl(var(--border))",
                        color: "hsl(var(--foreground))",
                        borderRadius: "8px",
                      }}
                    />
                    <Legend />
                    <Bar dataKey="Base value" fill="#1d4ed8" />
                    <Bar dataKey="Trend boost" fill="#059669" />
                    <Bar dataKey="Risk penalty" fill="#d97706" />
                    <Bar dataKey="Auditor penalty" fill="#dc2626" />
                  </BarChart>
                </ResponsiveContainer>
              </CardContent>
            </Card>
          </div>

          {/* Plan Table & Approve */}
          <Card>
            <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-3">
              <div>
                <CardTitle>Creator spending plan</CardTitle>
                <CardDescription>Every term is computed by the OR-Tools optimizer.</CardDescription>
              </div>
              <div className="flex items-center gap-2">
                <Button variant="outline" size="sm" onClick={handleDownloadJson}>
                  <Download className="h-3.5 w-3.5" />
                  Download JSON
                </Button>
                <Button size="sm" onClick={handleApprove} disabled={busy || Boolean(approvedAt)}>
                  <CheckCircle2 className="h-3.5 w-3.5" />
                  {approvedAt ? "Approved" : "Approve plan"}
                </Button>
              </div>
            </CardHeader>
            <CardContent className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b bg-muted/60 text-muted-foreground">
                  <tr>
                    <th className="px-3 py-2 font-medium">Creator</th>
                    <th className="px-3 py-2 font-medium">Posts</th>
                    <th className="px-3 py-2 font-medium">Band</th>
                    <th className="px-3 py-2 font-medium text-right">Spend</th>
                    <th className="px-3 py-2 font-medium text-right">Low views</th>
                    <th className="px-3 py-2 font-medium text-right">Expected views</th>
                    <th className="px-3 py-2 font-medium text-right">Trend boost</th>
                    <th className="px-3 py-2 font-medium text-right">Audit penalty</th>
                    <th className="px-3 py-2 font-medium text-right">Net value</th>
                    <th className="px-3 py-2 font-medium">Trust</th>
                  </tr>
                </thead>
                <tbody className="divide-y">
                  {plan.selected.map((row) => (
                    <tr key={row.channel_id} className="hover:bg-muted/30">
                      <td className="px-3 py-2 font-medium">{row.channel_id}</td>
                      <td className="px-3 py-2">{row.posts}</td>
                      <td className="px-3 py-2">
                        <Badge variant="outline">{row.follower_band}</Badge>
                      </td>
                      <td className="px-3 py-2 text-right font-mono">{formatINR(row.spend_inr)}</td>
                      <td className="px-3 py-2 text-right font-mono">{formatNum(row.low_views_weighted)}</td>
                      <td className="px-3 py-2 text-right font-mono">{formatNum(row.expected_views_weighted)}</td>
                      <td className="px-3 py-2 text-right font-mono text-emerald-700">+{formatNum(row.trend_boost, 1)}</td>
                      <td className="px-3 py-2 text-right font-mono text-red-700">-{formatNum(row.auditor_penalty, 1)}</td>
                      <td className="px-3 py-2 text-right font-mono font-semibold">{formatNum(row.net_value, 1)}</td>
                      <td className="px-3 py-2">
                        <div className="flex items-center gap-2">
                          <div className="h-1.5 w-16 overflow-hidden rounded-full bg-muted">
                            <div
                              className="h-full bg-primary"
                              style={{ width: `${Math.min(100, Math.max(0, row.trust_score ?? 0))}%` }}
                            />
                          </div>
                          <span>{row.trust_score !== null ? row.trust_score.toFixed(0) : "—"}</span>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </CardContent>
          </Card>

          {/* Rejected / Sensitivity */}
          <Card>
            <CardHeader>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setActiveTab("rejected")}
                  className={cn(
                    "rounded-md px-3 py-1.5 text-sm font-medium",
                    activeTab === "rejected" ? "bg-primary/10 text-primary" : "text-muted-foreground hover:bg-muted"
                  )}
                >
                  Rejected candidates ({plan.rejected.length})
                </button>
                <button
                  type="button"
                  onClick={() => setActiveTab("sensitivity")}
                  className={cn(
                    "rounded-md px-3 py-1.5 text-sm font-medium",
                    activeTab === "sensitivity" ? "bg-primary/10 text-primary" : "text-muted-foreground hover:bg-muted"
                  )}
                >
                  What would change the plan ({plan.what_would_change_plan.length})
                </button>
              </div>
            </CardHeader>
            <CardContent className="overflow-x-auto">
              {activeTab === "rejected" ? (
                <table className="w-full text-left text-xs">
                  <thead className="border-b bg-muted/60 text-muted-foreground">
                    <tr>
                      <th className="px-3 py-2">Creator</th>
                      <th className="px-3 py-2">Stage</th>
                      <th className="px-3 py-2 text-right">Price/post</th>
                      <th className="px-3 py-2 text-right">28d posts</th>
                      <th className="px-3 py-2">Reasons</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y">
                    {plan.rejected.map((r) => (
                      <tr key={r.channel_id}>
                        <td className="px-3 py-2 font-medium">{r.channel_id}</td>
                        <td className="px-3 py-2">
                          <Badge variant="outline">{r.stage}</Badge>
                        </td>
                        <td className="px-3 py-2 text-right font-mono">{formatINR(r.price_per_post_inr)}</td>
                        <td className="px-3 py-2 text-right">{r.posts_prev_28d ?? "—"}</td>
                        <td className="px-3 py-2 text-muted-foreground">{r.reasons.join("; ")}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              ) : (
                <table className="w-full text-left text-xs">
                  <thead className="border-b bg-muted/60 text-muted-foreground">
                    <tr>
                      <th className="px-3 py-2">Scenario</th>
                      <th className="px-3 py-2">Status</th>
                      <th className="px-3 py-2">Changes</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y">
                    {plan.what_would_change_plan.map((s) => (
                      <tr key={s.scenario}>
                        <td className="px-3 py-2 font-medium">{s.scenario}</td>
                        <td className="px-3 py-2">
                          <Badge variant="outline">{s.status}</Badge>
                        </td>
                        <td className="px-3 py-2 text-muted-foreground">
                          {s.changes.length ? s.changes.join("; ") : "No change"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </CardContent>
          </Card>
        </>
      )}
    </div>
  );
}
