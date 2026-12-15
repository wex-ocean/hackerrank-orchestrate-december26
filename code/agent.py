"""Multimodal Gemini campaign planning agent, RPM rate limiter, media cache, and usage tracker."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv

from schemas import (
    CasePlan,
    LLMCaseBatch,
    LLMCaseDecision,
    llm_decision_to_case_plan,
)
from tools import DatasetRepository, build_deterministic_case_plan

# Approximate public per-1M token pricing (USD) for cost estimation in usage_report.md
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.1-flash-lite": (0.10, 0.40),
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.5-flash": (0.15, 0.60),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
}

VISUAL_TEST_RE = re.compile(
    r"\b(video|opening|opener|timestamp|image|still|scene|shot|framing|cup|visual|peer|borrow|new ad|new creative|storyboard|hook|segment|watch|frame|audio|creative edit|copy test|experiment|a/b|test)\b",
    re.IGNORECASE,
)

VIDEO_TRIGGER_RE = re.compile(
    r"\b(video|opening|opener|timestamp|segment|hook|scene|shot|watch|frame|audio|cut)\b",
    re.IGNORECASE,
)

CREATIVE_VISUAL_RE = re.compile(
    r"\b(video|opening|opener|timestamp|image|still|scene|shot|framing|cup|visual|creative|storyboard|hook|segment)\b",
    re.IGNORECASE,
)


@dataclass
class ModelUsage:
    """Accumulated calls, tokens, and estimated cost for a single model."""

    provider: str
    model: str
    calls: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0


class UsageTracker:
    """Thread-safe tracker of model calls, token counts, media cache stats, and costs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.by_model: dict[tuple[str, str], ModelUsage] = {}
        self.media_cache_hits: int = 0
        self.media_cache_misses: int = 0

    def record(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        provider: str = "google-genai",
        calls_increment: float = 1.0,
    ) -> None:
        with self._lock:
            key = (provider, model)
            if key not in self.by_model:
                self.by_model[key] = ModelUsage(provider=provider, model=model)
            u = self.by_model[key]
            u.calls += float(calls_increment)
            u.input_tokens += int(input_tokens)
            u.output_tokens += int(output_tokens)

            in_rate, out_rate = MODEL_PRICING_PER_1M.get(model, (0.10, 0.40))
            u.estimated_cost_usd += (input_tokens / 1_000_000.0) * in_rate + (
                output_tokens / 1_000_000.0
            ) * out_rate

    def record_media_cache(self, hit: bool) -> None:
        with self._lock:
            if hit:
                self.media_cache_hits += 1
            else:
                self.media_cache_misses += 1

    def render_markdown(self, total_requests: int, run_mode: str) -> str:
        """Render evaluation/usage_report.md matching problem_statement.md requirements."""
        with self._lock:
            models = sorted(self.by_model.values(), key=lambda x: (x.provider, x.model))
            total_calls = sum(int(round(u.calls)) for u in models)
            total_in = sum(u.input_tokens for u in models)
            total_out = sum(u.output_tokens for u in models)
            total_tokens = total_in + total_out
            total_cost = sum(u.estimated_cost_usd for u in models)
            hits = self.media_cache_hits
            misses = self.media_cache_misses

        denom = max(1, total_requests)
        avg_tokens = total_tokens / denom
        avg_cost = total_cost / denom

        lines = [
            "# Token Usage and Cost Report",
            "",
            f"- **Run mode**: `{run_mode}`",
            f"- **Requests processed**: {total_requests}",
            f"- **Total model calls**: {total_calls}",
            f"- **Total input tokens**: {total_in:,}",
            f"- **Total output tokens**: {total_out:,}",
            f"- **Total tokens**: {total_tokens:,}",
            f"- **Average tokens per request**: {avg_tokens:,.2f}",
            f"- **Estimated total cost (USD)**: ${total_cost:.6f}",
            f"- **Estimated cost per request (USD)**: ${avg_cost:.6f}",
            f"- **Multimodal media inspections**: {misses} fresh VLM calls, {hits} cache hits",
            "",
            "## Per-Model Breakdown",
            "",
        ]
        if not models:
            lines.extend(
                [
                    "No LLM/VLM calls were executed in this run (`dry-run` deterministic mode).",
                    "",
                ]
            )
        else:
            lines.extend(
                [
                    "| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) |",
                    "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for u in models:
                tot = u.input_tokens + u.output_tokens
                lines.append(
                    f"| {u.provider} | `{u.model}` | {int(round(u.calls))} | {u.input_tokens:,} | "
                    f"{u.output_tokens:,} | {tot:,} | ${u.estimated_cost_usd:.6f} |"
                )
            lines.append("")
        return "\n".join(lines)


class RateLimiter:
    """Thread-safe pacing limiter enforcing maximum requests per minute."""

    def __init__(self, rpm: float = 12.0) -> None:
        self.min_interval = 60.0 / rpm if rpm and rpm > 0 else 0.0
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def wait(self) -> None:
        if self.min_interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            if now < self._next_allowed:
                sleep_for = self._next_allowed - now
                self._next_allowed += self.min_interval
            else:
                sleep_for = 0.0
                self._next_allowed = now + self.min_interval
        if sleep_for > 0:
            time.sleep(sleep_for)


class MediaCache:
    """Thread-safe disk-backed cache of multimodal ad media descriptions keyed by media_path."""

    def __init__(self, cache_path: str | Path) -> None:
        self.cache_path = Path(cache_path)
        self._lock = threading.Lock()
        self._inflight: dict[str, threading.Lock] = {}
        self._data: dict[str, dict[str, Any]] = {}
        if self.cache_path.exists():
            try:
                loaded = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._data = loaded
            except json.JSONDecodeError:
                self._data = {}

    def get(self, media_path: str) -> Optional[dict[str, Any]]:
        norm = media_path.replace("\\", "/")
        with self._lock:
            return self._data.get(norm)

    def path_lock(self, media_path: str) -> threading.Lock:
        norm = media_path.replace("\\", "/")
        with self._lock:
            if norm not in self._inflight:
                self._inflight[norm] = threading.Lock()
            return self._inflight[norm]

    def put(self, media_path: str, entry: dict[str, Any]) -> None:
        norm = media_path.replace("\\", "/")
        with self._lock:
            self._data[norm] = entry
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(
                json.dumps(self._data, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
                newline="\n",
            )


def _select_ads_for_media_inspection(evidence: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Surgically select only ads whose image/video asset is needed by the request."""
    q = evidence["request"]["question"]
    has_ab = bool(evidence.get("ab_tests"))
    if not has_ab and not VISUAL_TEST_RE.search(q):
        return {}

    selected: dict[str, dict[str, Any]] = {}

    def _add_candidate(cand: dict[str, Any]) -> None:
        if cand.get("media_path"):
            selected[cand["ad_id"]] = {
                "ad_id": cand["ad_id"],
                "media_path": cand["media_path"],
                "ad_copy": cand.get("ad_copy"),
                "cta": cand.get("cta"),
                "brand": cand.get("brand", ""),
            }

    # 1. Ads participating in completed A/B comparisons
    ab_ad_ids = {aid for ab in evidence.get("ab_tests", []) for arm in ab["arms"] for aid in arm["ad_ids"]}
    for c in evidence["candidates"]:
        if c["ad_id"] in ab_ad_ids:
            _add_candidate(c)

    # 2. Ads with video_segments when the question mentions video/opening/timestamp/segment/hook
    if evidence.get("video_segments") and VIDEO_TRIGGER_RE.search(q):
        seg_dids = {s["delivery_id"] for s in evidence["video_segments"]}
        for c in evidence["candidates"]:
            if seg_dids.intersection(c["delivery_ids"]):
                _add_candidate(c)

    # 3. Peer ads when the question mentions peer or the peer brand
    for peer in evidence.get("peer_benchmarks", []):
        brand = peer.get("brand") or ""
        if peer.get("media_path") and (
            re.search(r"\bpeer\b", q, re.IGNORECASE)
            or (brand and brand.lower() in q.lower())
        ):
            selected[peer["ad_id"]] = peer

    # 4. Funded / winning or explicitly named candidate ads when visual/creative elements are asked
    if CREATIVE_VISUAL_RE.search(q):
        baseline_ads = {a["ad_variant_id"] for a in evidence.get("baseline_allocations", [])}
        for c in evidence["candidates"]:
            if c["ad_id"] in baseline_ads or re.search(rf"\b{re.escape(c['ad_id'])}\b", q):
                _add_candidate(c)

    return selected


def _extract_usage_tokens(response: Any) -> tuple[int, int]:
    meta = getattr(response, "usage_metadata", None)
    if not meta:
        return 0, 0
    in_tok = int(getattr(meta, "prompt_token_count", 0) or 0)
    out_tok = int(getattr(meta, "candidates_token_count", 0) or 0)
    return in_tok, out_tok


def _strip_json_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned


def _parse_retry_delay_seconds(msg: str) -> Optional[float]:
    m = re.search(r"retry\s+in\s+([0-9]+(?:\.[0-9]+)?)s", msg, re.IGNORECASE)
    if m:
        return float(m.group(1))
    m = re.search(r"retrydelay['\":\s]+([0-9]+(?:\.[0-9]+)?)s", msg, re.IGNORECASE)
    if m:
        return float(m.group(1))
    return None


def _compact_evidence_for_llm(
    evidence: dict[str, Any],
    media_descriptions: dict[str, str],
) -> dict[str, Any]:
    """Serialize compact, high-signal evidence payload for single or batched LLM calls."""
    return {
        "request": evidence["request"],
        "campaign_brief": evidence["campaign_brief"]["text"],
        "scopes": evidence["scopes"],
        "candidates": [
            {
                "ad_id": c["ad_id"],
                "scope_id": c["scope_id"],
                "eligible_scope": c["eligible_scope"],
                "scope_region": c["scope_region"],
                "scope_audience": c["scope_audience"],
                "scope_platform": c["scope_platform"],
                "scope_channel": c["scope_channel"],
                "scope_language": c["scope_language"],
                "scope_max_spend_usd": c["scope_max_spend_usd"],
                "ad_limit": c["ad_limit"],
                "effective_cap_usd": c["effective_cap_usd"],
                "delivery_ids": c["delivery_ids"],
                "delivery_dates": c["delivery_dates"],
                "spend_usd": c["spend_usd"],
                "qualifying_outcomes": c["qualifying_outcomes"],
                "outcomes_status": c["outcomes_status"],
                "outcomes_per_dollar": c["outcomes_per_dollar"],
                "net_value_per_dollar": c["net_value_per_dollar"],
                "projected_qualifying_outcomes": c.get("projected_qualifying_outcomes"),
                "contribution_per_order_usd": c.get("contribution_per_order_usd"),
                "reservation_price_usd": c.get("reservation_price_usd"),
                "primary": c["primary"],
                "secondary": c["secondary"],
                "outcome_reports": [
                    {
                        "report_id": r["report_id"],
                        "event": r["event"],
                        "count": r["effective_count"],
                        "status": r["status"],
                        "reported_on": r["reported_on"],
                        "settles_on": r["settles_on"],
                    }
                    for r in c["outcome_reports"]
                ],
                "secondary_reports": [
                    {
                        "report_id": r["report_id"],
                        "metric": r["metric"],
                        "numerator": r["numerator"],
                        "denominator": r["denominator"],
                        "value_pct": r["value_pct"],
                        "status": r["status"],
                        "window_days": r["window_days"],
                        "reported_on": r["reported_on"],
                        "settles_on": r["settles_on"],
                    }
                    for r in c["secondary_reports"]
                ],
                "video_segments": [
                    {
                        "segment_report_id": s["segment_report_id"],
                        "timestamp_range": s["timestamp_range"],
                        "playbacks_at_start": s["playbacks_at_start"],
                        "playbacks_at_end": s["playbacks_at_end"],
                        "cta_clicks": s["cta_clicks"],
                        "cta_clicks_per_100_starts": s["cta_clicks_per_100_starts"],
                    }
                    for s in c["video_segments"]
                ],
                "ad_copy": c["ad_copy"],
                "cta": c["cta"],
                "media_path": c["media_path"],
            }
            for c in evidence["candidates"]
        ],
        "ab_tests": evidence["ab_tests"],
        "upcoming_ad_limits": evidence["upcoming_ad_limits"],
        "peer_benchmarks": evidence["peer_benchmarks"],
        "media_descriptions": media_descriptions,
        "deterministic_baseline_allocations": evidence["baseline_allocations"],
        "deterministic_baseline_unallocated_usd": evidence["baseline_unallocated_budget_usd"],
    }


RULES_PROMPT = (
    "You are a senior performance marketing analyst producing strict, evidence-grounded budget allocation decisions.\n"
    "Follow these exact rules for EACH case:\n"
    "1. Evidence cutoff (`as_of`): Only use records visible at or before `as_of`. Pending reports (where `count` or `value` is null, or `settles_on > as_of`) CANNOT justify funding today.\n"
    "2. Eligibility & limits: Never fund an ineligible scope (`eligible_scope: false`) or a candidate whose secondary metric is pending, unavailable, or fails (`meets_limit: false`). Respect `effective_cap_usd`, `scope_max_spend_usd`, and `budget_usd`.\n"
    "3. Primary metric & allocation:\n"
    "   - Use `deterministic_baseline_allocations` and exact precomputed `candidates[].primary.value` / `projected_qualifying_outcomes` directly when available (never recompute or round differently in `rationale`!). Only use `net_value_overrides` if `primary.status` is `unavailable`.\n"
    "   - `unallocated_budget_usd` MUST equal `budget_usd - sum(allocations)` (NEVER subtract proposed test cost from `unallocated_budget_usd`).\n"
    "4. `creative_recommendations_json` & `comparisons_json`:\n"
    "   - If `ab_tests` is non-empty, ALWAYS include a `status: 'analyzed'` item with exact `comparison_id`, `arms`, ALL `varied` dimensions (call out confounders if multiple things changed, e.g., flavor AND composition/cup count), `held_fixed`, and a concise `finding` with primary & secondary metrics per arm.\n"
    "   - Whenever `question` asks to propose/sketch/design a creative edit, new creative, follow-up/controlled A/B test, opening-shot test, or peer-inspired test, you MUST include BOTH a concrete `creative_recommendations_json` item AND a `status: 'proposed'` item in `comparisons_json` (`comparison_id: null`, `arms`, `varied`, `held_fixed`, and `decision_rule` specifying both primary metric improvement AND secondary limit compliance).\n"
    "   - Otherwise (pure budget allocation questions with no creative/test ask), keep `creative_recommendations_json: []` and proposed comparisons `[]`.\n"
    "   - For video opening edits, compare ALL rows in `video_segments` and pick the segment with the HIGHEST `cta_clicks_per_100_starts`, map its exact `timestamp_range` (e.g., `00:04–00:07.8`) to the specific visual scene/UI/on-screen text in `media_descriptions`, put that exact concrete action in `proposed_change` (never generic wording), put `timestamp_range` in `reference`, and put `segment_report_id` in `source_id`.\n"
    "   - When isolating a confounded A/B test (multiple things varied), base `creative_recommendations_json` on the WINNING `ad_id` and specify the exact single-variable edit grounded in `media_descriptions`.\n"
    "   - For peer ads, inspect `peer_benchmarks` + `media_descriptions` to identify concrete bundled incentives/offers or separate-flight/goal differences and explain why peer metrics cannot benchmark the client's buy.\n"
    "   - ONLY populate `estimated_cost_usd`, `available_for_test_usd`, and `fits_budget` when `question` explicitly states dollar prices/costs for the test or arms (do NOT invent test prices). ONLY populate `fits_deadline` when `question` explicitly gives a deadline/date for using the test result.\n"
    "5. `evidence_refs_json`: Cite ALL key `source_id` values supporting the decision and exclusions — ONLY using exact IDs present in the bundle (`case_*`, `scope_*`, `ad-limit_*`, `delivery_*`, `outcome-report_*`, `secondary-report_*`, `ab-test_*`, `video-segment_*`, `ad_*`). NEVER cite `campaign_*` as a `source_id`.\n"
    "6. `rationale`: Concise 2-4 sentence summary directly answering every question/calculation asked in `question` with exact numbers, dates, and cutoff reasoning.\n"
)


class CampaignAgent:
    """Hybrid deterministic-tool + Gemini LLM/VLM campaign budget decision agent."""

    def __init__(
        self,
        repo: DatasetRepository,
        model: str = "gemini-3.1-flash-lite",
        vision_model: Optional[str] = None,
        dry_run: bool = False,
        media_cache_path: str | Path = "code/.cache/media_cache.json",
        rpm: float = 12.0,
    ) -> None:
        env_file = Path(__file__).resolve().parents[1] / ".env"
        if env_file.exists():
            load_dotenv(dotenv_path=env_file, override=False)
        self.repo = repo
        self.model = model
        self.vision_model = vision_model or model
        self.dry_run = dry_run
        self.usage = UsageTracker()
        self.media_cache = MediaCache(media_cache_path)
        self.rate_limiter = RateLimiter(rpm=rpm)
        self.client: Any = None

        if not self.dry_run:
            api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "Missing GEMINI_API_KEY or GOOGLE_API_KEY environment variable. "
                    "Set one of them or run with --dry-run."
                )
            from google import genai
            from google.genai import types

            self.client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(timeout=90000),
            )

    def _generate_with_retry(self, model: str, contents: Any, config: Any) -> Any:
        last_exc: Optional[Exception] = None
        for attempt in range(6):
            self.rate_limiter.wait()
            try:
                return self.client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                )
            except Exception as exc:
                last_exc = exc
                msg = str(exc)
                low = msg.lower()
                # Abort immediately on daily quota exhaustion instead of sleeping for hours
                if "perday" in low or "requests per day" in low:
                    raise
                delay = _parse_retry_delay_seconds(msg)
                if delay is not None and delay > 180.0:
                    raise
                is_transient = any(
                    tok in low
                    for tok in (
                        "429",
                        "499",
                        "resource_exhausted",
                        "rate limit",
                        "500",
                        "503",
                        "504",
                        "internal",
                        "unavailable",
                        "timeout",
                        "timed out",
                        "connection",
                        "reset by peer",
                        "broken pipe",
                        "deadline",
                    )
                )
                if not is_transient or attempt == 5:
                    raise
                wait_sec = max((delay + 2.0) if delay is not None else 0.0, float(2 ** (attempt + 1)))
                time.sleep(min(wait_sec, 75.0))
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("Unreachable retry state")

    def inspect_ad_media(self, ad: dict[str, Any]) -> tuple[Optional[str], bool]:
        """Describe an ad's image or video asset, using MediaCache keyed by media_path."""
        ad_id = ad["ad_id"]
        rel_path = (ad.get("media_path") or "").replace("\\", "/")
        if not rel_path:
            return None, False

        cached = self.media_cache.get(rel_path)
        if cached and cached.get("description"):
            self.usage.record_media_cache(hit=True)
            return cached.get("description"), True

        if self.dry_run or self.client is None:
            return None, False

        full_path = self.repo.dataset_dir / rel_path
        if not full_path.exists():
            return None, False

        with self.media_cache.path_lock(rel_path):
            cached = self.media_cache.get(rel_path)
            if cached and cached.get("description"):
                self.usage.record_media_cache(hit=True)
                return cached.get("description"), True

            from google.genai import types

            ext = full_path.suffix.lower()
            mime_type = "video/mp4" if ext == ".mp4" else "image/jpeg"
            prompt = (
                f"Analyze this marketing creative asset for {ad.get('brand', '')} "
                f"(ad_id={ad_id}, file={rel_path}). "
                f"Ad copy: {ad.get('ad_copy') or '(none)'} | CTA: {ad.get('cta') or '(none)'}. "
                "Provide a concise, factual visual breakdown: key subjects/objects, count of items/cups/products, "
                "on-screen text/offers/discounts, framing/composition, and if video, a timestamped scene-by-scene "
                "timeline (MM:SS–MM:SS) noting exactly when the product demo, UI/phone shot, offer, or CTA appears."
            )

            file_bytes = full_path.read_bytes()
            uploaded_file = None
            try:
                if len(file_bytes) <= 18 * 1024 * 1024:
                    part = types.Part.from_bytes(data=file_bytes, mime_type=mime_type)
                    contents = [part, prompt]
                else:
                    uploaded_file = self.client.files.upload(file=str(full_path))
                    while getattr(uploaded_file.state, "name", "") == "PROCESSING":
                        time.sleep(1.5)
                        uploaded_file = self.client.files.get(name=uploaded_file.name)
                    contents = [uploaded_file, prompt]

                resp = self._generate_with_retry(
                    model=self.vision_model,
                    contents=contents,
                    config=types.GenerateContentConfig(temperature=0.1),
                )
                in_tok, out_tok = _extract_usage_tokens(resp)
                self.usage.record(self.vision_model, in_tok, out_tok)
                self.usage.record_media_cache(hit=False)
                desc = (resp.text or "").strip()
                if desc:
                    self.media_cache.put(
                        rel_path,
                        {
                            "media_path": rel_path,
                            "sample_ad_id": ad_id,
                            "model": self.vision_model,
                            "description": desc,
                        },
                    )
                return desc, False
            finally:
                if uploaded_file is not None:
                    try:
                        self.client.files.delete(name=uploaded_file.name)
                    except Exception:
                        pass

    def _prepare_case_context(
        self, request: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, str], dict[str, Any]]:
        evidence = self.repo.build_case_evidence_bundle(request)
        trace: dict[str, Any] = {
            "case_id": request["case_id"],
            "campaign_id": request["campaign_id"],
            "as_of": request["as_of"],
            "mode": "dry_run" if self.dry_run else "llm",
            "retrieved_source_ids": sorted(evidence["valid_sources"].keys()),
            "candidate_count": len(evidence["candidates"]),
            "ab_test_count": len(evidence["ab_tests"]),
            "video_segment_count": len(evidence["video_segments"]),
            "media_inspections": [],
            "llm_calls": [],
            "guardrail_warnings": [],
        }

        media_descriptions: dict[str, str] = {}
        if not self.dry_run:
            ads_to_inspect = _select_ads_for_media_inspection(evidence)
            for ad_id, ad_obj in ads_to_inspect.items():
                desc, from_cache = self.inspect_ad_media(ad_obj)
                if desc:
                    media_descriptions[ad_id] = desc
                    trace["media_inspections"].append(
                        {"ad_id": ad_id, "media_path": ad_obj["media_path"], "cached": from_cache}
                    )
        return evidence, media_descriptions, trace

    def solve_case(
        self,
        request: dict[str, Any],
        prepared: Optional[tuple[dict[str, Any], dict[str, str], dict[str, Any]]] = None,
    ) -> tuple[CasePlan, dict[str, Any]]:
        """Retrieve deterministic evidence, run single-case LLM reasoning, and enforce guardrails."""
        evidence, media_descriptions, trace = (
            prepared if prepared is not None else self._prepare_case_context(request)
        )

        if self.dry_run:
            plan = build_deterministic_case_plan(evidence)
            trace["final_plan"] = plan.to_csv_dict()
            return plan, trace

        from google.genai import types

        compact = _compact_evidence_for_llm(evidence, media_descriptions)
        prompt = (
            f"{RULES_PROMPT}\n"
            f"Return a single JSON object matching `LLMCaseDecision` for case_id=`{request['case_id']}`.\n\n"
            f"CASE EVIDENCE BUNDLE:\n{json.dumps(compact, ensure_ascii=False)}"
        )

        raw_decision: Optional[LLMCaseDecision] = None
        last_error: Optional[str] = None
        for attempt in range(2):
            attempt_prompt = prompt
            if attempt == 1 and last_error:
                attempt_prompt += (
                    f"\n\nYour previous JSON failed schema validation: {last_error}. "
                    "Return valid JSON matching LLMCaseDecision."
                )
            resp = self._generate_with_retry(
                model=self.model,
                contents=attempt_prompt,
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                    response_schema=LLMCaseDecision,
                ),
            )
            in_tok, out_tok = _extract_usage_tokens(resp)
            self.usage.record(self.model, in_tok, out_tok)
            trace["llm_calls"].append(
                {
                    "attempt": attempt + 1,
                    "batched": False,
                    "model": self.model,
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                }
            )
            try:
                raw_decision = LLMCaseDecision.model_validate_json(_strip_json_fences(resp.text or ""))
                break
            except Exception as exc:
                last_error = str(exc)

        if raw_decision is None:
            trace["guardrail_warnings"].append(
                f"LLM response failed parsing twice ({last_error}); fell back to deterministic baseline."
            )
            plan = build_deterministic_case_plan(evidence)
        else:
            plan, warnings = llm_decision_to_case_plan(raw_decision, evidence)
            trace["guardrail_warnings"].extend(warnings)

        trace["final_plan"] = plan.to_csv_dict()
        return plan, trace

    def solve_batch(
        self, requests: list[dict[str, Any]]
    ) -> list[tuple[CasePlan, dict[str, Any]]]:
        """Solve a batch of requests in one LLM call (or sequentially in dry-run/single mode)."""
        if self.dry_run or len(requests) <= 1:
            return [self.solve_case(r) for r in requests]

        prepared_items = [self._prepare_case_context(r) for r in requests]
        bundles = [
            _compact_evidence_for_llm(ev, media_descs)
            for ev, media_descs, _ in prepared_items
        ]
        expected_ids = [r["case_id"] for r in requests]

        from google.genai import types

        prompt = (
            f"{RULES_PROMPT}\n"
            f"Solve ALL {len(requests)} independent cases below ({', '.join(expected_ids)}) "
            "and return JSON matching `LLMCaseBatch` (`{\"plans\": [...]}`) with EXACTLY one entry per `case_id`.\n\n"
            f"CASES EVIDENCE ARRAY:\n{json.dumps(bundles, ensure_ascii=False)}"
        )

        batch_decisions: dict[str, LLMCaseDecision] = {}
        in_tok = 0
        out_tok = 0
        batch_error: Optional[str] = None

        try:
            resp = self._generate_with_retry(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                    response_schema=LLMCaseBatch,
                ),
            )
            in_tok, out_tok = _extract_usage_tokens(resp)
            self.usage.record(self.model, in_tok, out_tok)
            parsed = LLMCaseBatch.model_validate_json(_strip_json_fences(resp.text or ""))
            for dec in parsed.plans:
                batch_decisions[dec.case_id] = dec
        except Exception as exc:
            batch_error = str(exc)
            # Re-raise daily quota errors immediately
            if "perday" in batch_error.lower() or "requests per day" in batch_error.lower():
                raise

        n = len(requests)
        per_in = in_tok // n
        rem_in = in_tok % n
        per_out = out_tok // n
        rem_out = out_tok % n

        results: list[tuple[CasePlan, dict[str, Any]]] = []
        for idx, req in enumerate(requests):
            cid = req["case_id"]
            ev, media_descs, trace = prepared_items[idx]
            if in_tok or out_tok:
                trace["llm_calls"].append(
                    {
                        "attempt": 1,
                        "batched": True,
                        "batch_size": n,
                        "model": self.model,
                        "input_tokens": per_in + (1 if idx < rem_in else 0),
                        "output_tokens": per_out + (1 if idx < rem_out else 0),
                    }
                )

            dec = batch_decisions.get(cid)
            if dec is not None:
                plan, warnings = llm_decision_to_case_plan(dec, ev)
                trace["guardrail_warnings"].extend(warnings)
                trace["final_plan"] = plan.to_csv_dict()
                results.append((plan, trace))
            else:
                reason = batch_error or "missing case_id from batch output"
                trace["guardrail_warnings"].append(
                    f"Batch missing/failed for {cid} ({reason}); retrying single case."
                )
                results.append(self.solve_case(req, prepared=(ev, media_descs, trace)))

        return results
