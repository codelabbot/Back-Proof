import type {
  ArtifactsResponse,
  AuthUser,
  CandidateCreator,
  ParsedBrief,
  PlanResponse,
  ReportResponse,
  RiskProfile,
  SavedPlanDetail,
  SavedPlanSummary,
  UsageLogEntry,
} from "@/types/backproof";

const API_BASE = (process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000").replace(/\/$/, "");

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers || {}),
    },
    cache: "no-store",
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const err = (await res.json()) as { detail?: string };
      if (err.detail) detail = err.detail;
    } catch {
      // keep default HTTP status message
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export const api = {
  baseUrl: API_BASE,
  health: () =>
    request<{
      status: string;
      random_seed: number;
      final_test_executed: boolean;
      llm_configured: boolean;
      dependencies: Record<string, boolean>;
      disclaimer: string;
    }>("/health"),
  artifacts: () => request<ArtifactsResponse>("/artifacts"),
  report: (name: string) => request<ReportResponse>(`/reports/${name}`),
  reproduce: (token?: string | null) =>
    request<Record<string, unknown>>("/reproduce", {
      method: "POST",
      headers: token ? { Authorization: `Bearer ${token}` } : undefined,
    }),
  parseBrief: (brief_text: string) =>
    request<{ parsed_brief: ParsedBrief; usage_log: UsageLogEntry }>("/brief/parse", {
      method: "POST",
      body: JSON.stringify({ brief_text }),
    }),
  buildPlan: (candidates: CandidateCreator[], budget_inr: number, profile: RiskProfile) =>
    request<PlanResponse>("/plan", {
      method: "POST",
      body: JSON.stringify({ candidates, budget_inr, profile }),
    }),
  explainDisagreements: (plan: PlanResponse) =>
    request<{ explanation: string; usage_log: UsageLogEntry }>("/plan/disagreements/explain", {
      method: "POST",
      body: JSON.stringify({ plan }),
    }),
  chat: (payload: {
    message: string;
    candidates: CandidateCreator[];
    current_plan: PlanResponse;
    current_budget_inr: number;
    current_profile: RiskProfile;
  }) =>
    request<{
      reply: string;
      plan: PlanResponse;
      budget_inr: number;
      profile: RiskProfile;
      plan_changed: boolean;
      usage_log: UsageLogEntry;
    }>("/chat", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  approvePlan: (plan: PlanResponse, token?: string | null) =>
    request<{ approved: boolean; record: { approved_at_utc: string }; log_path: string }>("/plan/approve", {
      method: "POST",
      headers: token ? { Authorization: `Bearer ${token}` } : undefined,
      body: JSON.stringify({ plan }),
    }),
  usage: () =>
    request<{
      count: number;
      total_tokens: number;
      total_cost_usd: number | null;
      entries: UsageLogEntry[];
    }>("/usage"),
  register: (email: string, password: string, name: string) =>
    request<{ token: string; expires_at_utc: string; user: AuthUser }>("/auth/register", {
      method: "POST",
      body: JSON.stringify({ email, password, name }),
    }),
  login: (email: string, password: string) =>
    request<{ token: string; expires_at_utc: string; user: AuthUser }>("/auth/login", {
      method: "POST",
      body: JSON.stringify({ email, password }),
    }),
  logout: (token: string) =>
    request<{ logged_out: boolean }>("/auth/logout", {
      method: "POST",
      headers: { Authorization: `Bearer ${token}` },
    }),
  me: (token: string) =>
    request<{ user: AuthUser }>("/auth/me", {
      headers: { Authorization: `Bearer ${token}` },
    }),
  listSavedPlans: (token: string) =>
    request<{ plans: SavedPlanSummary[] }>("/workspace/plans", {
      headers: { Authorization: `Bearer ${token}` },
    }),
  savePlan: (
    token: string,
    payload: {
      title: string;
      brief_text: string;
      parsed_brief: ParsedBrief | null;
      budget_inr: number;
      profile: RiskProfile;
      candidates: CandidateCreator[];
      plan: PlanResponse | null;
      approved_at_utc: string | null;
    }
  ) =>
    request<{ saved: SavedPlanDetail }>("/workspace/plans", {
      method: "POST",
      headers: { Authorization: `Bearer ${token}` },
      body: JSON.stringify(payload),
    }),
  getSavedPlan: (token: string, id: number) =>
    request<{ saved: SavedPlanDetail }>(`/workspace/plans/${id}`, {
      headers: { Authorization: `Bearer ${token}` },
    }),
  deleteSavedPlan: (token: string, id: number) =>
    request<{ deleted: boolean; id: number }>(`/workspace/plans/${id}`, {
      method: "DELETE",
      headers: { Authorization: `Bearer ${token}` },
    }),
};
