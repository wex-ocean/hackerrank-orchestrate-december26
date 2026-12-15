# HackerRank Orchestrate - December 2026: Are the Campaigns Working?

Hybrid deterministic-tool + multimodal Gemini solution for allocating remaining campaign budgets across 30 client campaigns (`dataset/marketing_requests.csv` -> `output.csv`), complete with cutoff-safe SQLite evidence retrieval, cached multimodal image/video inspection, Pydantic guardrails, and an end-to-end evaluator.

---

## Architecture Overview

| File | Role |
| --- | --- |
| `code/tools.py` | Read-only SQLite/CSV/brief repository (`DatasetRepository`), strict `reported_on <= as_of` and `delivery_date <= as_of` filtering, latest-snapshot deduplication per `(delivery_id, event)` / `(delivery_id, metric)`, active vs. upcoming `ad_limits` (`effective_on`), deterministic metric math (`cost_per_outcome`, `max_confirmed_outcomes`, `net_value` including reservation-alternative projections and question-defined per-ad terms), peer benchmarks, and spillover-capable baseline allocation. |
| `code/schemas.py` | Pydantic v2 output contract (`CasePlan`, `LLMCaseDecision`, `LLMCaseBatch`), compact single-line JSON CSV serialization (`0` for measured zeros, `null` for pending/unavailable), and `validate_and_enforce_guardrails()` (scope eligibility, confirmed secondary-limit enforcement, per-ad/per-scope caps, exact budget reconciliation, deterministic `decision_metrics_json` sync, and `valid_sources` citation filtering). |
| `code/agent.py` | `CampaignAgent` with thread-safe `RateLimiter`, exponential-backoff + `retryDelay`-aware retries, `MediaCache` keyed by `media_path` for `.jpg`/`.mp4` inspection, `UsageTracker`, and batched `LLMCaseBatch` structured JSON generation. |
| `code/main.py` | CLI runner supporting `--input`, `--output`, `--model`, `--batch-size`, `--rpm`, `--workers`, `--resume`, `--dry-run`, `--trace-dir`, `--usage-report`, and `--media-cache`. Writes per-case traces immediately for safe resume. |
| `code/evaluation/main.py` | Independent evaluator verifying CSV schema/format, citation validity & `as_of` cutoff compliance, metric & test-feasibility math, eligibility/cap/budget constraints, and optional `--reference` comparison. |

---

## Setup & Environment Variables

1. **Install Python dependencies** (Python 3.10+ recommended; verified on Python 3.14.5):

```bash
python -m pip install -r requirements.txt
```

2. **Configure your Gemini API key** (never commit or package `.env` or API keys):

Set `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) in your shell environment or in a repo-root `.env` file:

```bash
# Linux / macOS
export GEMINI_API_KEY="your-api-key"

# Windows PowerShell
$env:GEMINI_API_KEY = "your-api-key"
```

---

## Exact Reproduction Commands

### Generate `output.csv` (All 500 Scored Requests)

Run from the repository root:

```bash
python -u code/main.py --input dataset/marketing_requests.csv --output output.csv --model gemini-3.1-flash-lite --batch-size 5 --rpm 12 --workers 1 --trace-dir code/evaluation/traces --usage-report code/evaluation/usage_report.md --media-cache code/.cache/media_cache.json
```

Useful flags:
- `--resume`: Reuse already-completed valid trace files in `--trace-dir` and only query remaining cases.
- `--dry-run`: Run deterministic SQLite retrieval and baseline allocation with zero API calls.
- `--limit N`: Run only the first `N` requests (e.g., against `dataset/sample_marketing_requests.csv`).

### Run the Evaluator (`code/evaluation/evaluation.md`)

```bash
python code/evaluation/main.py --requests dataset/marketing_requests.csv --predictions output.csv --trace-dir code/evaluation/traces --output-report code/evaluation/evaluation.md
```

To evaluate against the 37 worked sample plans:

```bash
python code/evaluation/main.py --requests dataset/sample_marketing_requests.csv --predictions code/evaluation/live_sample_output.csv --reference dataset/sample_output.csv --output-report code/evaluation/evaluation.md
```

---

## How A/B Comparisons & Creative Inspection Work

1. **Completed comparisons (`status: "analyzed"`)**: `DatasetRepository.get_ab_tests` filters `ab_tests.sqlite` by `reported_on <= as_of`, groups deliveries per `(comparison_id, arm_id)` (pooling multi-delivery arms), and computes per-arm spend, qualifying outcomes, cost per outcome, and secondary metric pass/fail status. When multiple elements changed simultaneously (e.g., flavor and cup count), the agent flags the confounder rather than crediting a single element.
2. **Proposed comparisons (`status: "proposed"`)**: When a request asks for an edit, opening-shot test, peer-inspired experiment, or follow-up test, the agent combines `video_segment_metrics` (selecting the segment with peak `cta_clicks_per_100_starts`) and VLM visual descriptions from `MediaCache` to specify concrete creative changes, held-fixed controls, and primary+secondary decision rules. When test pricing or a result deadline is provided, `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline` are populated and reconciled against `unallocated_budget_usd` (without deducting proposed test costs from rollout `unallocated_budget_usd`).

---

## How the Evaluator Works

`code/evaluation/main.py` checks every generated `case_id` independently against `dataset/` and emits one verdict (`PASS`, `WARN`, or `FAIL`) in `code/evaluation/evaluation.md`:
1. **Schema & Format**: Validates exact CSV header (`dataset/output.csv`), single-line compact JSON arrays, and `CasePlan` Pydantic schema.
2. **Evidence & Cutoff**: Verifies every cited `source_id` exists in `valid_sources` for that case and has `reported_on <= as_of`.
3. **Reasoning**: Recomputes all primary and secondary metrics, statuses (`confirmed`, `pending`, `unavailable`, `projected`), `meets_limit` booleans, and proposed test budget feasibility against `DatasetRepository`.
4. **Decision**: Confirms every funded allocation targets an `eligible == 1` scope with a confirmed passing secondary metric, obeys `min(scope.max_spend_usd, ad_limit.max_spend_usd)` and scope totals, and reconciles `sum(allocations) + unallocated_budget_usd == budget_usd`.

---

## Model Costs & Nondeterminism Notes

- **Scored 500-case run (`code/evaluation/usage_report.md`)**:
  - Model: `gemini-3.1-flash-lite` (`google-genai`, `batch_size=5`, `rpm=12`)
  - Evaluation result: `PASS=500, WARN=0, FAIL=0`
  - Model calls: `101` (`2,018,035` input tokens, `176,578` output tokens, `2,194,613` total tokens, `4,389.23` avg tokens/request)
  - Estimated cost: `$0.272435` total (`$0.000545` per request) using `$0.10/1M` input and `$0.40/1M` output rates; `2` fresh VLM calls and `363` media cache hits (`code/.cache/media_cache.json` stores `65` cached media descriptions, `64` of which were populated during an earlier `gemini-3.5-flash-lite` pass prior to hitting its 500 RPD Free Tier quota).
- **Nondeterminism**: LLM phrasing in `rationale`, `creative_recommendations_json`, and `comparisons_json` can vary slightly across runs even at `temperature=0.1`. All numeric metrics (`decision_metrics_json`), cutoff filtering, cap/eligibility enforcement, citation validation, and standard budget allocations are deterministically enforced by `code/tools.py` and `code/schemas.py`.
