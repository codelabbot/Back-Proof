"use client";

import React, { useState } from "react";
import { AlertCircle, Send, Sparkles } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { usePlanner } from "@/components/planner-provider";
import { api } from "@/lib/api";
import { formatINR, formatNum } from "@/lib/utils";

export default function CopilotPage() {
  const {
    candidates,
    plan,
    setPlan,
    budget,
    setBudget,
    profile,
    setProfile,
    resetApproval,
    messages,
    addMessage,
    usageLogs,
    addUsageLog,
    disagreementText,
    setDisagreementText,
  } = usePlanner();

  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleExplain() {
    if (!plan) return;
    setBusy(true);
    setError(null);
    try {
      const res = await api.explainDisagreements(plan);
      setDisagreementText(res.explanation);
      addUsageLog(res.usage_log);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Explanation failed.");
    } finally {
      setBusy(false);
    }
  }

  async function sendMessage(text: string) {
    const trimmed = text.trim();
    if (!trimmed) return;
    setInput("");
    addMessage({ role: "user", content: trimmed });
    if (!plan) {
      addMessage({ role: "assistant", content: "Load a candidate pool on the Planner page first." });
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const res = await api.chat({
        message: trimmed,
        candidates,
        current_plan: plan,
        current_budget_inr: budget,
        current_profile: profile,
      });
      addUsageLog(res.usage_log);
      if (res.plan_changed) {
        setBudget(res.budget_inr);
        setProfile(res.profile);
        setPlan(res.plan);
        resetApproval();
      }
      addMessage({ role: "assistant", content: res.reply });
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Chat request failed.";
      setError(msg);
      addMessage({ role: "assistant", content: `Error: ${msg}` });
    } finally {
      setBusy(false);
    }
  }

  const totalTokens = usageLogs.reduce((acc, r) => acc + (r.total_tokens || 0), 0);
  const meanLatency = usageLogs.length
    ? usageLogs.reduce((acc, r) => acc + (r.latency_ms || 0), 0) / usageLogs.length
    : 0;
  const rejectedGuard = usageLogs.filter((r) => r.guard_rejected).length;

  const suggestions = [
    "Explain disagreements",
    "Cut budget to 6,00,000",
    "Switch profile to Cautious",
    ...(plan?.rejected?.[0] ? [`Why not ${plan.rejected[0].channel_id}?`] : []),
  ];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">Disagreements &amp; copilot chat</h1>
        <p className="text-sm text-muted-foreground">
          The LLM never writes raw numbers or spelled-out quantities — every value comes from code-filled placeholders.
        </p>
      </div>

      {error && (
        <div className="flex items-start gap-2 rounded-md border border-red-200 bg-red-50 p-3 text-sm text-red-700">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Disagreement Ledger */}
      <Card>
        <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-3">
          <div>
            <CardTitle>Disagreement ledger</CardTitle>
            <CardDescription>Changes caused by Trend boost and Auditor penalty vs the unadjusted baseline.</CardDescription>
          </div>
          <Button variant="outline" size="sm" onClick={handleExplain} disabled={!plan || busy}>
            <Sparkles className="h-3.5 w-3.5" />
            Explain disagreements
          </Button>
        </CardHeader>
        <CardContent className="space-y-3 overflow-x-auto">
          {!plan ? (
            <p className="text-xs text-muted-foreground">Build a plan on the Planner page to inspect disagreements.</p>
          ) : plan.disagreements.length === 0 ? (
            <p className="text-xs text-muted-foreground">No disagreements recorded for the current plan.</p>
          ) : (
            <table className="w-full text-left text-xs">
              <thead className="border-b bg-muted/60 text-muted-foreground">
                <tr>
                  <th className="px-3 py-2">Creator</th>
                  <th className="px-3 py-2">Decision</th>
                  <th className="px-3 py-2">Before</th>
                  <th className="px-3 py-2">After</th>
                  <th className="px-3 py-2 text-right">Trend boost</th>
                  <th className="px-3 py-2 text-right">Auditor penalty</th>
                  <th className="px-3 py-2">Reason</th>
                </tr>
              </thead>
              <tbody className="divide-y">
                {plan.disagreements.map((d) => (
                  <tr key={d.channel_id}>
                    <td className="px-3 py-2 font-medium">{d.channel_id}</td>
                    <td className="px-3 py-2">
                      <Badge variant="outline">{d.decision}</Badge>
                    </td>
                    <td className="px-3 py-2 font-mono">
                      {d.allocation_before.posts} ({formatINR(d.allocation_before.spend_inr)})
                    </td>
                    <td className="px-3 py-2 font-mono">
                      {d.allocation_after.posts} ({formatINR(d.allocation_after.spend_inr)})
                    </td>
                    <td className="px-3 py-2 text-right font-mono text-emerald-700">
                      +{formatNum(d.agent_views.trend_boost, 1)}
                    </td>
                    <td className="px-3 py-2 text-right font-mono text-red-700">
                      -{formatNum(d.agent_views.auditor_penalty, 1)}
                    </td>
                    <td className="px-3 py-2 text-muted-foreground">{d.reason}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}

          {disagreementText && (
            <div className="rounded-md border border-primary/20 bg-primary/5 p-3 text-xs whitespace-pre-line">
              {disagreementText}
            </div>
          )}
        </CardContent>
      </Card>

      {/* Chat */}
      <Card>
        <CardHeader>
          <CardTitle>Planner chat</CardTitle>
          <CardDescription>Ask why a creator was excluded, or command budget/profile changes to re-run OR-Tools.</CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="flex flex-wrap gap-2">
            {suggestions.map((s) => (
              <button
                key={s}
                type="button"
                onClick={() => sendMessage(s)}
                disabled={busy}
                className="rounded-full border bg-muted px-3 py-1 text-xs hover:bg-primary/10 hover:text-primary"
              >
                {s}
              </button>
            ))}
          </div>

          <div className="max-h-80 space-y-2 overflow-y-auto rounded-md border bg-background p-3">
            {messages.length === 0 ? (
              <p className="text-xs text-muted-foreground">No messages yet.</p>
            ) : (
              messages.map((m, i) => (
                <div
                  key={i}
                  className={
                    m.role === "user"
                      ? "ml-auto max-w-[80%] rounded-lg bg-primary px-3 py-2 text-xs text-primary-foreground"
                      : "mr-auto max-w-[85%] rounded-lg border bg-card px-3 py-2 text-xs whitespace-pre-line"
                  }
                >
                  {m.content}
                </div>
              ))
            )}
          </div>

          <form
            className="flex gap-2"
            onSubmit={(e) => {
              e.preventDefault();
              sendMessage(input);
            }}
          >
            <input
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Ask 'Why not <creator>?' or 'Cut budget to 6,00,000'..."
              className="flex-1 rounded-md border bg-background px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-primary/40"
            />
            <Button type="submit" disabled={busy || !input.trim()}>
              <Send className="h-4 w-4" />
              Send
            </Button>
          </form>
        </CardContent>
      </Card>

      {/* Usage Log */}
      <Card>
        <CardHeader>
          <CardTitle>LLM token, cost &amp; latency log</CardTitle>
          <CardDescription>
            Calls logged: {usageLogs.length} · Total tokens: {formatNum(totalTokens)} · Mean latency:{" "}
            {meanLatency.toFixed(1)} ms · Guard rejections: {rejectedGuard}
          </CardDescription>
        </CardHeader>
        <CardContent className="overflow-x-auto">
          {usageLogs.length === 0 ? (
            <p className="text-xs text-muted-foreground">No copilot calls logged in this session yet.</p>
          ) : (
            <table className="w-full text-left text-xs">
              <thead className="border-b bg-muted/60 text-muted-foreground">
                <tr>
                  <th className="px-3 py-2">Task</th>
                  <th className="px-3 py-2">Model</th>
                  <th className="px-3 py-2 text-right">Tokens</th>
                  <th className="px-3 py-2 text-right">Cost (USD)</th>
                  <th className="px-3 py-2 text-right">Latency (ms)</th>
                  <th className="px-3 py-2">Guard rejected</th>
                </tr>
              </thead>
              <tbody className="divide-y">
                {usageLogs.map((u, i) => (
                  <tr key={i}>
                    <td className="px-3 py-2 font-medium">{u.task}</td>
                    <td className="px-3 py-2">{u.model_name}</td>
                    <td className="px-3 py-2 text-right font-mono">{u.total_tokens ?? "—"}</td>
                    <td className="px-3 py-2 text-right font-mono">
                      {u.estimated_cost_usd !== null ? `$${u.estimated_cost_usd.toFixed(6)}` : "—"}
                    </td>
                    <td className="px-3 py-2 text-right font-mono">{u.latency_ms.toFixed(1)}</td>
                    <td className="px-3 py-2">
                      {u.guard_rejected ? <Badge variant="destructive">Rejected</Badge> : <Badge variant="success">OK</Badge>}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
