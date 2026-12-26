"""Anonymized LLM baseline for BackProof.

Design & rules enforced:
- Default mode runs strictly on 200 scorable `tuning` posts (seen creators, since
  unseen creators are held out from tuning).
- Explicit final-test switch (`split="final_test"` AND `confirm_final=True` /
  `--confirm-final` / `CONFIRM_FINAL=1`) samples 200 scorable `final_test`
  posts: 100 from training/seen creators + 100 from unseen creators (Rule 6).
- Sends ONLY: caption (title), publish date, and the same 10 eligible prior
  results from `src.split.history()` (>= 7 days before publish date).
- NEVER sends creator name, channel title, channel ID, or subscriber count.
  Enforced by `assert_prompt_anonymized()`.
- Saves model name, exact prompt, raw response, parsed prediction, and metrics
  (MAE, 80% coverage, width, and 95% creator-bootstrap CI vs usual baseline).
- Loads API credentials strictly from environment / `.env` (Rule 4).
"""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd
import requests
import yaml

from src.baselines import (
    bootstrap_creator_improvement,
    compute_metrics,
    load_baselines_config,
    prepare_scored_dataset,
)
from src.collect import _load_dotenv_fallback
from src.split import history, load_split_config

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)


class LLMClient(Protocol):
    """Minimal protocol for an LLM completion client."""

    model_name: str

    def generate(self, prompt: str) -> str:
        ...


@dataclass(frozen=True)
class LLMBaselineConfig:
    random_seed: int
    model_name: str | None
    api_base_url: str | None
    timeout_seconds: int
    temperature: float
    tuning_sample_size: int
    final_test_seen_sample_size: int
    final_test_unseen_sample_size: int
    history_results_count: int
    output_tuning_json: Path
    output_final_json: Path


def load_llm_config(config_path: str | Path = "config.yaml", env_path: str | Path = ".env") -> LLMBaselineConfig:
    """Load LLM baseline settings from config.yaml and non-secret env overrides."""
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(dotenv_path=env_path, override=False)
    except ImportError:
        _load_dotenv_fallback(Path(env_path))

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    if "random_seed" not in raw or raw["random_seed"] is None:
        raise ValueError("config.yaml must define random_seed (Rule 3).")

    lc = raw.get("llm_baseline") or {}
    model_name = os.environ.get("LLM_MODEL") or lc.get("model_name")
    api_base_url = os.environ.get("LLM_API_BASE_URL") or lc.get("api_base_url")

    return LLMBaselineConfig(
        random_seed=int(raw["random_seed"]),
        model_name=str(model_name).strip() if model_name else None,
        api_base_url=str(api_base_url).strip().rstrip("/") if api_base_url else None,
        timeout_seconds=int(lc.get("timeout_seconds", 60)),
        temperature=float(lc.get("temperature", 0.0)),
        tuning_sample_size=int(lc.get("tuning_sample_size", 200)),
        final_test_seen_sample_size=int(lc.get("final_test_seen_sample_size", 100)),
        final_test_unseen_sample_size=int(lc.get("final_test_unseen_sample_size", 100)),
        history_results_count=int(lc.get("history_results_count", 10)),
        output_tuning_json=Path(lc.get("output_tuning_json", "reports/llm_baseline_tuning.json")),
        output_final_json=Path(lc.get("output_final_json", "reports/llm_baseline_final.json")),
    )


class OpenAICompatibleLLMClient:
    """Calls an OpenAI-compatible chat/completions API using LLM_API_KEY from .env."""

    def __init__(
        self,
        *,
        model_name: str,
        api_base_url: str,
        api_key: str,
        temperature: float = 0.0,
        timeout_seconds: int = 60,
        session: requests.Session | None = None,
    ) -> None:
        if not api_key:
            raise RuntimeError("Missing LLM_API_KEY. Set it in .env (see .env.example).")
        self.model_name = model_name
        self._endpoint = f"{api_base_url.rstrip('/')}/chat/completions"
        self._api_key = api_key
        self._temperature = float(temperature)
        self._timeout = int(timeout_seconds)
        self._session = session or requests.Session()

    def generate(self, prompt: str) -> str:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": self.model_name,
            "temperature": self._temperature,
            "messages": [
                {
                    "role": "system",
                    "content": "You predict YouTube log-ratio performance z = log((views+1)/(usual+1)). Reply with JSON only.",
                },
                {"role": "user", "content": prompt},
            ],
        }
        resp = self._session.post(self._endpoint, headers=headers, json=body, timeout=self._timeout)
        if resp.status_code != 200:
            raise RuntimeError(f"LLM API error (HTTP {resp.status_code}).")
        data = resp.json()
        return str(data["choices"][0]["message"]["content"])


def _redact_forbidden_tokens(text: str, forbidden_tokens: list[str]) -> str:
    cleaned = text
    for token in forbidden_tokens:
        tok = str(token).strip()
        if len(tok) >= 3:
            cleaned = re.sub(re.escape(tok), "[REDACTED]", cleaned, flags=re.IGNORECASE)
    return cleaned


def assert_prompt_anonymized(prompt: str, forbidden_tokens: list[str]) -> None:
    """Fail loudly if any creator name, channel ID, or subscriber count appears in prompt."""
    lower_prompt = prompt.lower()
    for term in ("subscriber", "channel_id"):
        if term in lower_prompt:
            raise AssertionError(f"Forbidden metadata term '{term}' leaked into LLM prompt.")
    for token in forbidden_tokens:
        tok = str(token).strip()
        if len(tok) >= 3 and tok.lower() in lower_prompt:
            raise AssertionError(f"Creator identifier '{tok}' leaked into LLM prompt.")


def build_anonymized_prompt(
    row: pd.Series,
    posts_df: pd.DataFrame,
    *,
    min_lag_days: int = 7,
    history_count: int = 10,
) -> tuple[str, list[dict[str, Any]]]:
    """Build an anonymized prompt with caption, date, and the same 10 prior results ONLY."""
    creator_id = str(row["channel_id"])
    pub_raw = row["publish_date"]
    pub_ts = pd.to_datetime(pub_raw, errors="coerce", utc=True)
    pub_date_str = pub_ts.date().isoformat() if pd.notna(pub_ts) else str(pub_raw)

    hist = history(creator_id, pub_raw, posts_df=posts_df, min_lag_days=min_lag_days)
    if "views" in hist.columns:
        hist = hist.dropna(subset=["views"]).copy()
    latest_10 = hist.tail(history_count).reset_index(drop=True)
    if len(latest_10) < history_count:
        raise ValueError(
            f"Post {row.get('video_id', '?')} has only {len(latest_10)} valid prior results (< {history_count})."
        )

    forbidden_tokens: list[str] = [creator_id]
    for name_col in ("channel_title", "creator_name", "handle"):
        if name_col in row.index and pd.notna(row[name_col]):
            forbidden_tokens.append(str(row[name_col]))

    raw_caption = "" if pd.isna(row.get("title")) else str(row.get("title"))
    caption = _redact_forbidden_tokens(raw_caption, forbidden_tokens)

    earlier_results: list[dict[str, Any]] = []
    history_lines: list[str] = []
    for idx, hrow in latest_10.iterrows():
        h_ts = pd.to_datetime(hrow["publish_date"], errors="coerce", utc=True)
        h_date = h_ts.date().isoformat() if pd.notna(h_ts) else str(hrow["publish_date"])
        h_views = int(round(float(hrow["views"])))
        earlier_results.append({"date": h_date, "views": h_views})
        history_lines.append(f"{idx + 1}. date={h_date}, views={h_views}")

    usual_views = float(np.median([r["views"] for r in earlier_results]))
    prompt = (
        "Estimate the performance of an upcoming video from an anonymous creator.\n"
        "Target metric: z = log((views + 1) / (usual + 1)), where usual is the median views "
        "of the 10 earlier results below (natural logarithm).\n\n"
        f"Caption: {caption}\n"
        f"Publish date: {pub_date_str}\n"
        f"Usual views (median of the 10 earlier results): {usual_views:.2f}\n"
        "10 earlier results (oldest to newest, at least 7 days earlier):\n"
        + "\n".join(history_lines)
        + "\n\n"
        "Return ONLY valid JSON with these keys:\n"
        '{"z_pred": <float>, "z_low": <10th percentile float>, '
        '"z_high": <90th percentile float>, "rationale": "<brief reason>"}'
    )
    assert_prompt_anonymized(prompt, forbidden_tokens)
    return prompt, earlier_results


def parse_llm_prediction(raw_text: str) -> dict[str, Any]:
    """Parse JSON prediction containing z_pred, z_low, z_high (validating ordering)."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("Empty LLM response.")

    block = _JSON_BLOCK_RE.search(raw_text)
    if block:
        candidate = block.group(1)
    else:
        obj = _JSON_OBJ_RE.search(raw_text)
        if not obj:
            raise ValueError("No JSON object found in LLM response.")
        candidate = obj.group(0)

    data = json.loads(candidate)
    z_pred = float(data["z_pred"])
    z_low = float(data["z_low"])
    z_high = float(data["z_high"])
    if not all(np.isfinite([z_pred, z_low, z_high])):
        raise ValueError("Non-finite prediction values in LLM response.")
    if z_low > z_high:
        raise ValueError(f"z_low ({z_low}) exceeds z_high ({z_high}).")
    return {
        "z_pred": z_pred,
        "z_low": z_low,
        "z_high": z_high,
        "rationale": str(data.get("rationale", "")),
    }


def sample_posts(
    scored_df: pd.DataFrame,
    *,
    split: str = "tuning",
    seed: int = 42,
    tuning_sample_size: int = 200,
    final_seen_size: int = 100,
    final_unseen_size: int = 100,
    confirm_final: bool = False,
    allow_fewer: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Deterministically sample posts for the LLM baseline.

    - split == "tuning": samples `tuning_sample_size` (200) scorable tuning posts
      (seen creators only, since unseen creators are excluded from tuning).
    - split == "final_test": REQUIRES `confirm_final=True` (Rule 6), and samples
      100 seen/training-creator posts + 100 unseen-creator posts.
    """
    if split not in ("tuning", "final_test"):
        raise ValueError(f"split must be 'tuning' or 'final_test', got {split!r}")
    if split == "final_test" and not confirm_final:
        raise PermissionError(
            "Blocked by Rule 6: running LLM baseline on final_test requires explicit confirmation "
            "(confirm_final=True / --confirm-final / CONFIRM_FINAL=1)."
        )

    rng = np.random.default_rng(seed)
    eligible = scored_df[
        (scored_df["split"] == split)
        & (scored_df["scorable"].astype(bool))
        & np.isfinite(scored_df["z"].to_numpy(dtype=float))
    ].copy()
    if eligible.empty:
        raise ValueError(f"No scorable rows found in split={split!r}.")

    def _draw(frame: pd.DataFrame, n: int, label: str) -> pd.DataFrame:
        frame = frame.sort_values(by=["publish_date", "video_id"] if "video_id" in frame.columns else ["publish_date"])
        if len(frame) < n:
            if not allow_fewer:
                raise ValueError(f"Requested {n} {label} posts, but only {len(frame)} available.")
            n = len(frame)
        chosen = rng.choice(len(frame), size=n, replace=False)
        return frame.iloc[np.sort(chosen)].copy()

    if split == "tuning":
        if "is_unseen_creator" in eligible.columns and eligible["is_unseen_creator"].astype(bool).any():
            raise AssertionError("Unseen creators leaked into tuning split.")
        sampled = _draw(eligible, tuning_sample_size, "tuning (seen)")
        sampled["creator_group"] = "seen"
        return sampled.reset_index(drop=True), {
            "split": "tuning",
            "sample_mode": "tuning_seen_only",
            "n_seen": int(len(sampled)),
            "n_unseen": 0,
            "total": int(len(sampled)),
        }

    if "is_unseen_creator" not in eligible.columns:
        raise ValueError("final_test sampling requires 'is_unseen_creator' column.")
    seen_pool = eligible[~eligible["is_unseen_creator"].astype(bool)]
    unseen_pool = eligible[eligible["is_unseen_creator"].astype(bool)]

    s_seen = _draw(seen_pool, final_seen_size, "final_test seen")
    s_seen["creator_group"] = "seen"
    s_unseen = _draw(unseen_pool, final_unseen_size, "final_test unseen")
    s_unseen["creator_group"] = "unseen"

    combined = pd.concat([s_seen, s_unseen], ignore_index=True)
    return combined, {
        "split": "final_test",
        "sample_mode": "final_test_seen_and_unseen",
        "n_seen": int(len(s_seen)),
        "n_unseen": int(len(s_unseen)),
        "total": int(len(combined)),
    }


def run_llm_baseline(
    scored_df: pd.DataFrame,
    client: LLMClient,
    llm_config: LLMBaselineConfig,
    *,
    split: str = "tuning",
    confirm_final: bool = False,
    min_lag_days: int = 7,
    bootstrap_iterations: int = 1000,
    bootstrap_ci_level: float = 0.95,
    allow_fewer: bool = False,
) -> dict[str, Any]:
    """Sample posts, send anonymized prompts, save full audit record, and compute metrics."""
    sampled, sample_summary = sample_posts(
        scored_df,
        split=split,
        seed=llm_config.random_seed,
        tuning_sample_size=llm_config.tuning_sample_size,
        final_seen_size=llm_config.final_test_seen_sample_size,
        final_unseen_size=llm_config.final_test_unseen_sample_size,
        confirm_final=confirm_final,
        allow_fewer=allow_fewer,
    )

    records: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    parse_failures = 0

    for _, row in sampled.iterrows():
        prompt, earlier_10 = build_anonymized_prompt(
            row,
            scored_df,
            min_lag_days=min_lag_days,
            history_count=llm_config.history_results_count,
        )
        raw_answer = ""
        parsed: dict[str, Any] | None = None
        error_msg: str | None = None
        try:
            raw_answer = client.generate(prompt)
            parsed = parse_llm_prediction(raw_answer)
        except Exception as exc:  # record explicitly without fabricating predictions
            parse_failures += 1
            error_msg = str(exc)

        vid = row["video_id"] if "video_id" in row.index else None
        records.append(
            {
                "video_id": vid,
                "creator_group": str(row["creator_group"]),
                "publish_date": str(row["publish_date"]),
                "prompt": prompt,
                "earlier_10_results": earlier_10,
                "raw_response": raw_answer,
                "parsed_prediction": parsed,
                "parse_ok": parsed is not None,
                "error": error_msg,
                "y_true_z": float(row["z"]),
            }
        )
        if parsed is not None:
            eval_rows.append(
                {
                    "channel_id": str(row["channel_id"]),
                    "creator_group": str(row["creator_group"]),
                    "y_true": float(row["z"]),
                    "z_pred": parsed["z_pred"],
                    "z_low": parsed["z_low"],
                    "z_high": parsed["z_high"],
                }
            )

    metrics: dict[str, Any] | None = None
    mae_vs_usual: dict[str, Any] | None = None
    by_group: dict[str, dict[str, Any]] = {}
    if eval_rows:
        edf = pd.DataFrame(eval_rows)
        metrics = compute_metrics(
            edf["y_true"], edf["z_pred"], edf["z_low"], edf["z_high"], creators=edf["channel_id"]
        )
        mae_vs_usual = bootstrap_creator_improvement(
            edf["channel_id"],
            np.abs(edf["y_true"].to_numpy(dtype=float)),
            np.abs(edf["y_true"].to_numpy(dtype=float) - edf["z_pred"].to_numpy(dtype=float)),
            n_bootstrap=bootstrap_iterations,
            seed=llm_config.random_seed,
            ci_level=bootstrap_ci_level,
            higher_is_better=False,
        )
        for grp, g in edf.groupby("creator_group", sort=True):
            by_group[str(grp)] = compute_metrics(
                g["y_true"], g["z_pred"], g["z_low"], g["z_high"], creators=g["channel_id"]
            )

    return {
        "model_name": client.model_name,
        "random_seed": llm_config.random_seed,
        "evaluation_split": split,
        "sample_summary": sample_summary,
        "parse_failures": int(parse_failures),
        "metrics": metrics,
        "metrics_by_creator_group": by_group,
        "bootstrap_mae_improvement_vs_usual": mae_vs_usual,
        "records": records,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run anonymized LLM baseline on tuning (default) or final_test (explicit switch)."
    )
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--env", default=".env", help="Path to .env file")
    parser.add_argument("--input", default=None, help="Override collected videos CSV path")
    parser.add_argument("--output", default=None, help="Override output JSON path")
    parser.add_argument(
        "--split",
        choices=("tuning", "final_test"),
        default="tuning",
        help="Default is tuning (Rule 6). final_test requires --confirm-final.",
    )
    parser.add_argument(
        "--confirm-final",
        action="store_true",
        help="Explicit switch authorizing final_test evaluation (Rule 6).",
    )
    parser.add_argument(
        "--allow-fewer",
        action="store_true",
        help="Allow fewer than 200 posts if dataset slice is smaller.",
    )
    args = parser.parse_args(argv)

    split_cfg = load_split_config(args.config)
    base_cfg = load_baselines_config(args.config)
    llm_cfg = load_llm_config(args.config, args.env)

    confirm_final = bool(args.confirm_final or os.environ.get("CONFIRM_FINAL") == "1")
    if args.split == "final_test" and not confirm_final:
        print("Blocked by Rule 6: final_test requires --confirm-final or CONFIRM_FINAL=1.")
        return 2

    input_path = Path(args.input) if args.input else split_cfg.input_csv
    if not input_path.exists():
        print(f"Input dataset not found: {input_path}. Run data collection first.")
        return 1

    api_key = os.environ.get("LLM_API_KEY", "").strip()
    if not api_key or not llm_cfg.model_name or not llm_cfg.api_base_url:
        print(
            "Missing LLM configuration. Set LLM_API_KEY, LLM_MODEL, and LLM_API_BASE_URL "
            "in .env (see .env.example) or config.yaml."
        )
        return 1

    df = pd.read_csv(input_path)
    scored_df, _ = prepare_scored_dataset(df, split_cfg)
    client = OpenAICompatibleLLMClient(
        model_name=llm_cfg.model_name,
        api_base_url=llm_cfg.api_base_url,
        api_key=api_key,
        temperature=llm_cfg.temperature,
        timeout_seconds=llm_cfg.timeout_seconds,
    )
    report = run_llm_baseline(
        scored_df,
        client,
        llm_cfg,
        split=args.split,
        confirm_final=confirm_final,
        min_lag_days=split_cfg.history_min_lag_days,
        bootstrap_iterations=base_cfg.bootstrap_iterations,
        bootstrap_ci_level=base_cfg.bootstrap_ci_level,
        allow_fewer=args.allow_fewer,
    )

    default_out = llm_cfg.output_final_json if args.split == "final_test" else llm_cfg.output_tuning_json
    out_path = Path(args.output) if args.output else default_out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved LLM baseline report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
