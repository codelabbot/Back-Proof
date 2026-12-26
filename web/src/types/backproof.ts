export type RiskProfile = "Cautious" | "Balanced" | "Bold";

export interface CandidateCreator {
  channel_id: string;
  followers?: number | null;
  brief_fit_similarity?: number | null;
  posts_prev_28d?: number;
  usual_views?: number;
  quantile_zs?: number[];
  publish_probs_ge?: number[];
  trend_score?: number;
  trust_score?: number;
  avoid_blocked?: boolean;
  avoid_reasons?: string[];
  evidence?: string[];
}

export interface SelectedCreator {
  channel_id: string;
  posts: number;
  price_per_post_inr: number;
  spend_inr: number;
  follower_band: string;
  is_1m_plus: boolean;
  trust_score: number | null;
  brief_fit_similarity: number | null;
  expected_views_weighted: number;
  low_views_weighted: number;
  base_value: number;
  risk_penalty: number;
  trend_boost: number;
  auditor_penalty: number;
  net_value: number;
}

export interface RejectedCandidate {
  channel_id: string;
  stage: string;
  price_per_post_inr?: number | null;
  follower_band?: string | null;
  posts_prev_28d?: number;
  trust_score?: number | null;
  reasons: string[];
}

export interface DisagreementEntry {
  channel_id: string;
  decision: string;
  agent_views: {
    intel_base_value: number;
    risk_penalty: number;
    trend_boost: number;
    auditor_penalty: number;
    net_value: number;
    trust_score?: number | null;
  };
  allocation_before: { posts: number; spend_inr: number };
  allocation_after: { posts: number; spend_inr: number };
  reason: string;
}

export interface SensitivityScenario {
  scenario: string;
  status: string;
  changes: string[];
}

export interface PlanResponse {
  status: "optimal" | "feasible" | "infeasible";
  reason?: string;
  profile: RiskProfile;
  budget_inr: number;
  total_spend_inr: number;
  remaining_budget_inr?: number;
  n_selected_creators?: number;
  n_selected_1m_plus?: number;
  totals?: {
    expected_views_weighted: number;
    low_views_weighted: number;
    base_value: number;
    risk_penalty: number;
    trend_boost: number;
    auditor_penalty: number;
    net_value: number;
  };
  selected: SelectedCreator[];
  rejected: RejectedCandidate[];
  disagreements: DisagreementEntry[];
  what_would_change_plan: SensitivityScenario[];
}

export interface ParsedBrief {
  goals: string[];
  topics: string[];
  limits: Record<string, unknown>;
  avoid: string[];
}

export interface UsageLogEntry {
  timestamp_utc: string;
  task: string;
  model_name: string;
  prompt_tokens: number | null;
  completion_tokens: number | null;
  total_tokens: number | null;
  estimated_cost_usd: number | null;
  latency_ms: number;
  guard_rejected: boolean;
  error: string | null;
}

export interface ArtifactsResponse {
  checked_at_utc: string;
  present_count: number;
  total_count: number;
  artifacts: Record<string, { path: string; present: boolean; size_bytes: number }>;
}

export interface ReportResponse {
  name: string;
  path: string;
  present: boolean;
  content: string | null;
}

export interface ChatMessage {
  role: "user" | "assistant";
  content: string;
}

export interface AuthUser {
  id: number;
  email: string;
  name: string;
  created_at_utc: string;
}

export interface SavedPlanSummary {
  id: number;
  title: string;
  brief_text: string;
  budget_inr: number;
  profile: RiskProfile;
  total_spend_inr: number;
  status: string;
  approved_at_utc: string | null;
  created_at_utc: string;
  updated_at_utc: string;
}

export interface SavedPlanDetail extends SavedPlanSummary {
  parsed_brief: ParsedBrief | null;
  candidates: CandidateCreator[];
  plan: PlanResponse | null;
}
