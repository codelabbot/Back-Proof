"""Placeholder-guarded LLM copilot for BackProof planning and explanations.

Capabilities:
    1. Parse a plain-English campaign brief into structured JSON:
       {"goals": [...], "topics": [...], "limits": {...}, "avoid": [...]}.
    2. Explain disagreements from the planner's ledger.
    3. Answer "Why not <creator>?" and apply changes like "Cut budget to 6,00,000"
       by re-running the planner.

Strict safety guarantees:
    - The LLM must NEVER write numbers itself. Narrative responses must contain
      ONLY `{{placeholder_name}}` tokens filled by code; any literal digit `0-9`
      or unknown placeholder causes immediate rejection (NumberGuardError).
    - Brief JSON parsing verifies any numeric limit exists in the user's brief.
    - All calculations come strictly from src/planner.py.
    - Logs tokens, estimated cost (only if rates are configured in config.yaml),
      and elapsed latency per call.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol

import requests
import yaml

from src.planner import VALID_PROFILES, PlannerConfig, optimize_plan

_PLACEHOLDER_RE = re.compile(r"\{\{\s*([A-Za-z0-9_]+)\s*\}\}")
_ANY_DIGIT_RE = re.compile(r"\d")
_SPELLED_NUMBER_RE = re.compile(
    r"\b(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|"
    r"hundred|thousand|thousands|lakh|lakhs|crore|crores|"
    r"million|millions|billion|billions|percent|percentage)\b",
    re.IGNORECASE,
)
_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)

_BUDGET_CMD_RE = re.compile(
    r"(?:cut|set|change|reduce|raise|increase|update)?\s*budget\s*(?:to|=)?\s*(?:rs\.?|inr|₹)?\s*([\d,]+)",
    re.IGNORECASE,
)
_PROFILE_CMD_RE = re.compile(
    r"\b(cautious|balanced|bold)\b",
    re.IGNORECASE,
)
_WHY_NOT_RE = re.compile(
    r"why\s+not\s+(?:creator\s+)?([A-Za-z0-9_\-]+)",
    re.IGNORECASE,
)


class NumberGuardError(ValueError):
    """Raised when an LLM writes a raw digit or unknown placeholder."""


@dataclass(frozen=True)
class CopilotConfig:
    cost_per_1k_input_tokens_usd: float | None
    cost_per_1k_output_tokens_usd: float | None
    usage_log_jsonl: Path
    approvals_log_jsonl: Path


@dataclass(frozen=True)
class LLMCallResult:
    text: str
    model_name: str
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    latency_ms: float


class CopilotLLMClient(Protocol):
    model_name: str

    def complete(self, system_prompt: str, user_prompt: str) -> LLMCallResult:
        ...


def load_copilot_config(config_path: str | Path = "config.yaml") -> CopilotConfig:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    cc = raw.get("copilot") or {}
    in_cost = cc.get("cost_per_1k_input_tokens_usd")
    out_cost = cc.get("cost_per_1k_output_tokens_usd")
    return CopilotConfig(
        cost_per_1k_input_tokens_usd=float(in_cost) if in_cost is not None else None,
        cost_per_1k_output_tokens_usd=float(out_cost) if out_cost is not None else None,
        usage_log_jsonl=Path(cc.get("usage_log_jsonl", "reports/llm_usage_log.jsonl")),
        approvals_log_jsonl=Path(cc.get("approvals_log_jsonl", "reports/approved_plans.jsonl")),
    )


class OpenAICompatibleCopilotClient:
    """OpenAI-compatible chat client tracking tokens and elapsed latency."""

    def __init__(
        self,
        *,
        model_name: str,
        api_base_url: str,
        api_key: str,
        timeout_seconds: int = 60,
        session: requests.Session | None = None,
    ) -> None:
        if not api_key:
            raise RuntimeError("Missing LLM_API_KEY in .env / environment.")
        self.model_name = model_name
        self._endpoint = f"{api_base_url.rstrip('/')}/chat/completions"
        self._api_key = api_key
        self._timeout = int(timeout_seconds)
        self._session = session or requests.Session()

    def complete(self, system_prompt: str, user_prompt: str) -> LLMCallResult:
        t0 = time.perf_counter()
        resp = self._session.post(
            self._endpoint,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model_name,
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=self._timeout,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code != 200:
            raise RuntimeError(f"LLM API error (HTTP {resp.status_code}).")
        data = resp.json()
        usage = data.get("usage") or {}
        p_tok = usage.get("prompt_tokens")
        c_tok = usage.get("completion_tokens")
        t_tok = usage.get("total_tokens")
        text = str(data["choices"][0]["message"]["content"])
        return LLMCallResult(
            text=text,
            model_name=self.model_name,
            prompt_tokens=int(p_tok) if p_tok is not None else None,
            completion_tokens=int(c_tok) if c_tok is not None else None,
            total_tokens=int(t_tok) if t_tok is not None else None,
            latency_ms=float(latency_ms),
        )


def estimate_call_cost_usd(
    prompt_tokens: int | None,
    completion_tokens: int | None,
    cfg: CopilotConfig,
) -> float | None:
    """Compute USD cost ONLY when explicit token pricing is configured in config.yaml."""
    if (
        cfg.cost_per_1k_input_tokens_usd is None
        or cfg.cost_per_1k_output_tokens_usd is None
        or prompt_tokens is None
        or completion_tokens is None
    ):
        return None
    return float(
        (prompt_tokens / 1000.0) * cfg.cost_per_1k_input_tokens_usd
        + (completion_tokens / 1000.0) * cfg.cost_per_1k_output_tokens_usd
    )


def log_usage_entry(
    task: str,
    call: LLMCallResult | None,
    cfg: CopilotConfig,
    *,
    latency_ms_override: float | None = None,
    guard_rejected: bool = False,
    error: str | None = None,
    persist: bool = True,
) -> dict[str, Any]:
    """Create (and optionally append to JSONL) a usage/cost/latency log record."""
    if call is None:
        entry: dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "task": task,
            "model_name": "none (deterministic code)",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "estimated_cost_usd": 0.0,
            "latency_ms": float(latency_ms_override or 0.0),
            "guard_rejected": bool(guard_rejected),
            "error": error,
        }
    else:
        entry = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "task": task,
            "model_name": call.model_name,
            "prompt_tokens": call.prompt_tokens,
            "completion_tokens": call.completion_tokens,
            "total_tokens": call.total_tokens,
            "estimated_cost_usd": estimate_call_cost_usd(call.prompt_tokens, call.completion_tokens, cfg),
            "latency_ms": float(call.latency_ms),
            "guard_rejected": bool(guard_rejected),
            "error": error,
        }
    if persist:
        cfg.usage_log_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with cfg.usage_log_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
    return entry


def validate_and_fill_placeholders(template: str, values: dict[str, str]) -> str:
    """Reject any raw digit or unknown placeholder, then fill placeholders from code values."""
    if not isinstance(template, str) or not template.strip():
        raise NumberGuardError("Empty LLM narrative template.")

    referenced = _PLACEHOLDER_RE.findall(template)
    unknown = sorted({name for name in referenced if name not in values})
    if unknown:
        raise NumberGuardError(f"Unknown placeholder(s) in LLM response: {unknown}")

    stripped = _PLACEHOLDER_RE.sub("", template)
    digit_match = _ANY_DIGIT_RE.search(stripped)
    if digit_match:
        raise NumberGuardError(
            f"Rejected LLM output: raw digit detected outside placeholders near {stripped[max(0, digit_match.start() - 10):digit_match.end() + 10]!r}."
        )
    word_match = _SPELLED_NUMBER_RE.search(stripped)
    if word_match:
        raise NumberGuardError(
            f"Rejected LLM output: spelled-out quantity '{word_match.group(0)}' detected outside placeholders."
        )

    return _PLACEHOLDER_RE.sub(lambda m: str(values[m.group(1)]), template)


def _extract_json_dict(raw_text: str) -> dict[str, Any]:
    block = _JSON_BLOCK_RE.search(raw_text)
    candidate = block.group(1) if block else (_JSON_OBJ_RE.search(raw_text).group(0) if _JSON_OBJ_RE.search(raw_text) else "")
    if not candidate:
        raise ValueError("No JSON object found in LLM response.")
    data = json.loads(candidate)
    if not isinstance(data, dict):
        raise ValueError("Parsed brief JSON must be an object.")
    return data


def _extract_user_numbers(text: str) -> set[int]:
    """Extract normalized integer numbers explicitly stated by the user."""
    nums: set[int] = set()
    for token in re.findall(r"\d[\d,]*", text):
        cleaned = token.replace(",", "")
        if cleaned.isdigit():
            nums.add(int(cleaned))
    return nums


def _validate_brief_json(data: dict[str, Any], brief_text: str) -> dict[str, Any]:
    required_keys = ("goals", "topics", "limits", "avoid")
    for key in required_keys:
        if key not in data:
            raise ValueError(f"Brief JSON missing required key '{key}'.")

    goals = [str(x).strip() for x in (data["goals"] or []) if str(x).strip()]
    topics = [str(x).strip() for x in (data["topics"] or []) if str(x).strip()]
    avoid = [str(x).strip() for x in (data["avoid"] or []) if str(x).strip()]
    limits = data["limits"] if isinstance(data["limits"], dict) else {}

    # Reject any numeric limit invented by the LLM that did not appear in the user brief.
    user_nums = _extract_user_numbers(brief_text)
    for k, v in limits.items():
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            if int(round(v)) not in user_nums:
                raise NumberGuardError(
                    f"Rejected brief JSON: limit '{k}'={v} was not present in the user's brief."
                )

    return {"goals": goals, "topics": topics, "limits": limits, "avoid": avoid}


def parse_brief_to_json(
    brief_text: str,
    cfg: CopilotConfig,
    *,
    client: CopilotLLMClient | None = None,
    persist_log: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """(1) Turn a plain-English brief into validated JSON: goals, topics, limits, avoid."""
    t0 = time.perf_counter()
    if client is None:
        # Honest deterministic fallback when no LLM client is configured.
        budget_match = _BUDGET_CMD_RE.search(brief_text)
        limits: dict[str, Any] = {}
        if budget_match:
            limits["budget_inr"] = int(budget_match.group(1).replace(",", ""))
        profile_match = _PROFILE_CMD_RE.search(brief_text)
        if profile_match:
            limits["risk_profile"] = profile_match.group(1).capitalize()
        parsed = {
            "goals": [brief_text.strip()] if brief_text.strip() else [],
            "topics": [],
            "limits": limits,
            "avoid": [],
        }
        entry = log_usage_entry(
            "brief_parse",
            None,
            cfg,
            latency_ms_override=(time.perf_counter() - t0) * 1000.0,
            persist=persist_log,
        )
        return parsed, entry

    system_prompt = (
        "Extract a structured campaign brief as JSON with EXACT keys: "
        '{"goals": [str], "topics": [str], "limits": {str: value}, "avoid": [str]}. '
        "Do NOT invent or calculate any numbers; copy numeric limits strictly if stated by the user."
    )
    call = client.complete(system_prompt, brief_text)
    try:
        raw_obj = _extract_json_dict(call.text)
        parsed = _validate_brief_json(raw_obj, brief_text)
    except Exception as exc:
        log_usage_entry(
            "brief_parse",
            call,
            cfg,
            guard_rejected=isinstance(exc, NumberGuardError),
            error=str(exc),
            persist=persist_log,
        )
        raise

    entry = log_usage_entry("brief_parse", call, cfg, persist=persist_log)
    return parsed, entry


def explain_disagreements(
    plan: dict[str, Any],
    cfg: CopilotConfig,
    *,
    client: CopilotLLMClient | None = None,
    persist_log: bool = False,
) -> tuple[str, dict[str, Any]]:
    """(2) Explain disagreements from the planner's ledger using code-filled placeholders only."""
    disagreements = plan.get("disagreements") or []
    if not disagreements:
        entry = log_usage_entry("explain_disagreements", None, cfg, persist=persist_log)
        return "No disagreements between the unadjusted baseline plan and the Trend/Auditor-adjusted plan.", entry

    values: dict[str, str] = {}
    template_lines: list[str] = []
    for i, item in enumerate(disagreements):
        av = item.get("agent_views") or {}
        ab = item.get("allocation_before") or {}
        aa = item.get("allocation_after") or {}
        values[f"d{i}_creator"] = str(item.get("channel_id", ""))
        values[f"d{i}_decision"] = str(item.get("decision", "")).replace("_", " ")
        values[f"d{i}_before_posts"] = str(ab.get("posts", 0))
        values[f"d{i}_after_posts"] = str(aa.get("posts", 0))
        values[f"d{i}_before_spend"] = f"Rs {int(ab.get('spend_inr', 0)):,}"
        values[f"d{i}_after_spend"] = f"Rs {int(aa.get('spend_inr', 0)):,}"
        values[f"d{i}_base_value"] = f"{float(av.get('intel_base_value', 0.0)):.1f}"
        values[f"d{i}_trend_boost"] = f"{float(av.get('trend_boost', 0.0)):.1f}"
        values[f"d{i}_auditor_penalty"] = f"{float(av.get('auditor_penalty', 0.0)):.1f}"
        values[f"d{i}_trust"] = f"{float(av.get('trust_score', 0.0)):.1f}" if av.get("trust_score") is not None else "N/A"
        template_lines.append(
            f"- {{{{d{i}_creator}}}}: {{{{d{i}_decision}}}} "
            f"({{{{d{i}_before_posts}}}} to {{{{d{i}_after_posts}}}} posts, "
            f"{{{{d{i}_before_spend}}}} to {{{{d{i}_after_spend}}}}). "
            f"Intel base={{{{d{i}_base_value}}}}, Trend boost={{{{d{i}_trend_boost}}}}, "
            f"Auditor penalty={{{{d{i}_auditor_penalty}}}}, trust={{{{d{i}_trust}}}}."
        )

    fallback_template = "\n".join(template_lines)
    if client is None:
        rendered = validate_and_fill_placeholders(fallback_template, values)
        entry = log_usage_entry("explain_disagreements", None, cfg, persist=persist_log)
        return rendered, entry

    system_prompt = (
        "Summarize the planner disagreement ledger in concise plain English. "
        "CRITICAL RULE: Write ZERO digits (no 0-9 anywhere). "
        "Whenever you mention a creator, count, or number, use ONLY the exact {{placeholder}} keys provided."
    )
    user_prompt = "Allowed placeholders:\n" + "\n".join(f"- {{{{{k}}}}}" for k in sorted(values))
    call = client.complete(system_prompt, user_prompt)
    try:
        rendered = validate_and_fill_placeholders(call.text, values)
    except NumberGuardError as exc:
        entry = log_usage_entry(
            "explain_disagreements",
            call,
            cfg,
            guard_rejected=True,
            error=str(exc),
            persist=persist_log,
        )
        raise
    entry = log_usage_entry("explain_disagreements", call, cfg, persist=persist_log)
    return rendered, entry


def answer_why_not_creator(
    creator_id: str,
    plan: dict[str, Any],
    cfg: CopilotConfig,
    *,
    client: CopilotLLMClient | None = None,
    persist_log: bool = False,
) -> tuple[str, dict[str, Any]]:
    """(3a) Explain why a creator was not selected (or confirm if selected), zero LLM digits."""
    target = creator_id.strip().lower()
    selected = next(
        (s for s in plan.get("selected", []) if str(s.get("channel_id", "")).lower() == target),
        None,
    )
    rejected = next(
        (r for r in plan.get("rejected", []) if str(r.get("channel_id", "")).lower() == target),
        None,
    )

    if selected is not None:
        values = {
            "creator": str(selected["channel_id"]),
            "posts": str(selected["posts"]),
            "spend": f"Rs {int(selected['spend_inr']):,}",
            "net_value": f"{float(selected['net_value']):.1f}",
        }
        template = "{{creator}} IS selected in the current plan for {{posts}} post(s) at {{spend}} (net value {{net_value}})."
    elif rejected is not None:
        values = {
            "creator": str(rejected["channel_id"]),
            "stage": str(rejected.get("stage", "rejected")).replace("_", " "),
            "price": f"Rs {int(rejected['price_per_post_inr']):,}" if rejected.get("price_per_post_inr") is not None else "unavailable",
            "posts_28d": str(rejected.get("posts_prev_28d", "N/A")),
            "trust": f"{float(rejected['trust_score']):.1f}" if rejected.get("trust_score") is not None else "N/A",
            "reasons": "; ".join(str(x) for x in (rejected.get("reasons") or ["Not selected"])),
        }
        template = (
            "{{creator}} was excluded at stage {{stage}}. Price/post: {{price}}, "
            "prior posts: {{posts_28d}}, trust score: {{trust}}. Reason: {{reasons}}"
        )
    else:
        entry = log_usage_entry("why_not", None, cfg, persist=persist_log)
        return f"Creator '{creator_id}' was not found in the current candidate list.", entry

    if client is None:
        rendered = validate_and_fill_placeholders(template, values)
        entry = log_usage_entry("why_not", None, cfg, persist=persist_log)
        return rendered, entry

    system_prompt = (
        "Explain clearly why the creator was or was not selected. "
        "CRITICAL RULE: Do NOT write any digits (0-9). Use ONLY the provided {{placeholder}} tokens."
    )
    user_prompt = "Allowed placeholders:\n" + "\n".join(f"- {{{{{k}}}}}" for k in sorted(values))
    call = client.complete(system_prompt, user_prompt)
    try:
        rendered = validate_and_fill_placeholders(call.text, values)
    except NumberGuardError as exc:
        log_usage_entry("why_not", call, cfg, guard_rejected=True, error=str(exc), persist=persist_log)
        raise
    entry = log_usage_entry("why_not", call, cfg, persist=persist_log)
    return rendered, entry


def parse_chat_intent(message: str) -> dict[str, Any]:
    """Deterministically extract budget change, profile change, or why-not intent."""
    text = message.strip()
    b_match = _BUDGET_CMD_RE.search(text)
    if b_match:
        raw_num = b_match.group(1).replace(",", "")
        if raw_num.isdigit() and int(raw_num) > 0:
            return {"intent": "set_budget", "budget_inr": int(raw_num)}

    p_match = _PROFILE_CMD_RE.search(text)
    if p_match and any(w in text.lower() for w in ("switch", "set", "change", "use", "mode", "profile", "risk")):
        prof = p_match.group(1).capitalize()
        if prof in VALID_PROFILES:
            return {"intent": "set_profile", "profile": prof}

    w_match = _WHY_NOT_RE.search(text)
    if w_match:
        return {"intent": "why_not", "creator_id": w_match.group(1)}

    if "disagreement" in text.lower() or "explain" in text.lower():
        return {"intent": "explain_disagreements"}

    return {"intent": "unknown"}


def handle_chat_message(
    message: str,
    *,
    candidates: list[dict[str, Any]],
    current_plan: dict[str, Any],
    current_budget_inr: int,
    current_profile: str,
    planner_cfg: PlannerConfig,
    copilot_cfg: CopilotConfig,
    client: CopilotLLMClient | None = None,
    solver_fn: Callable[..., tuple[str, dict[str, int]]] | None = None,
    persist_log: bool = False,
) -> dict[str, Any]:
    """(3) Handle chat queries and re-run the planner for budget/profile changes."""
    intent = parse_chat_intent(message)
    kind = intent["intent"]

    if kind == "set_budget":
        new_budget = int(intent["budget_inr"])
        new_plan = optimize_plan(
            candidates,
            planner_cfg,
            budget_inr=new_budget,
            profile_name=current_profile,
            solver_fn=solver_fn,
        )
        values = {
            "budget": f"Rs {new_budget:,}",
            "status": str(new_plan["status"]),
            "spend": f"Rs {int(new_plan.get('total_spend_inr', 0)):,}",
            "n_creators": str(new_plan.get("n_selected_creators", 0)),
        }
        reply = validate_and_fill_placeholders(
            "Re-ran planner with budget {{budget}}. Status: {{status}}. "
            "Selected {{n_creators}} creator(s) totaling {{spend}}. Approval reset.",
            values,
        )
        log = log_usage_entry("apply_budget_change", None, copilot_cfg, persist=persist_log)
        return {
            "reply": reply,
            "plan": new_plan,
            "budget_inr": new_budget,
            "profile": current_profile,
            "plan_changed": True,
            "usage_log": log,
        }

    if kind == "set_profile":
        new_profile = str(intent["profile"])
        new_plan = optimize_plan(
            candidates,
            planner_cfg,
            budget_inr=current_budget_inr,
            profile_name=new_profile,
            solver_fn=solver_fn,
        )
        values = {
            "profile": new_profile,
            "status": str(new_plan["status"]),
            "spend": f"Rs {int(new_plan.get('total_spend_inr', 0)):,}",
            "n_creators": str(new_plan.get("n_selected_creators", 0)),
        }
        reply = validate_and_fill_placeholders(
            "Switched risk profile to {{profile}} and re-ran planner. Status: {{status}}. "
            "Selected {{n_creators}} creator(s) totaling {{spend}}. Approval reset.",
            values,
        )
        log = log_usage_entry("apply_profile_change", None, copilot_cfg, persist=persist_log)
        return {
            "reply": reply,
            "plan": new_plan,
            "budget_inr": current_budget_inr,
            "profile": new_profile,
            "plan_changed": True,
            "usage_log": log,
        }

    if kind == "why_not":
        reply, log = answer_why_not_creator(
            str(intent["creator_id"]),
            current_plan,
            copilot_cfg,
            client=client,
            persist_log=persist_log,
        )
        return {
            "reply": reply,
            "plan": current_plan,
            "budget_inr": current_budget_inr,
            "profile": current_profile,
            "plan_changed": False,
            "usage_log": log,
        }

    if kind == "explain_disagreements":
        reply, log = explain_disagreements(
            current_plan,
            copilot_cfg,
            client=client,
            persist_log=persist_log,
        )
        return {
            "reply": reply,
            "plan": current_plan,
            "budget_inr": current_budget_inr,
            "profile": current_profile,
            "plan_changed": False,
            "usage_log": log,
        }

    log = log_usage_entry("chat_unknown", None, copilot_cfg, persist=persist_log)
    return {
        "reply": (
            "Supported commands: 'Why not <creator_id>?', 'Explain disagreements', "
            "'Cut budget to 6,00,000', or 'Switch profile to Cautious / Balanced / Bold'."
        ),
        "plan": current_plan,
        "budget_inr": current_budget_inr,
        "profile": current_profile,
        "plan_changed": False,
        "usage_log": log,
    }
