"""Pydantic output contracts, CSV serialization, and deterministic guardrails."""

from __future__ import annotations

import json
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

MetricStatus = Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]

OUTPUT_CSV_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def format_number(val: float | int) -> int | float:
    """Format exact integer-valued floats as ints and round others to 2 decimals."""
    rounded = round(float(val), 2)
    if abs(rounded - round(rounded)) < 1e-9:
        return int(round(rounded))
    return rounded


def _compact_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


class ScopeRef(BaseModel):
    """Scope reference wrapper matching output_json.md."""

    scope_id: str


class AllocationItem(BaseModel):
    """Single funded ad placement in allocations_json."""

    ad_variant_id: str
    scope: ScopeRef
    allocation_usd: float


class PrimaryMetric(BaseModel):
    """Primary objective metric for an (ad, scope) candidate."""

    name: str
    value: Optional[float] = None
    unit: str
    status: MetricStatus


class SecondaryMetric(BaseModel):
    """Secondary constraint metric and limit check for an (ad, scope) candidate."""

    name: str
    value: Optional[float] = None
    unit: str
    status: MetricStatus
    operator: Literal["<=", ">="]
    limit: float
    meets_limit: Optional[bool] = None
    numerator: Optional[int] = None
    denominator: Optional[int] = None


class DecisionMetricItem(BaseModel):
    """Supporting primary and secondary metrics for an (ad, scope) candidate."""

    ad_variant_id: str
    scope: ScopeRef
    primary: PrimaryMetric
    secondary: SecondaryMetric
    spend_usd: Optional[float] = None
    qualifying_outcomes: Optional[int] = None


class CreativeRecommendationItem(BaseModel):
    """Recommended creative keep, edit, or new brief."""

    ad_variant_id: Optional[str] = None
    element: str
    proposed_change: str
    reference: Optional[str] = None
    reason: Optional[str] = None
    source_id: Optional[str] = None


class ComparisonItem(BaseModel):
    """Completed A/B test finding or proposed future A/B experiment."""

    status: Literal["analyzed", "proposed"]
    comparison_id: Optional[str] = None
    arms: list[str] = Field(default_factory=list)
    varied: list[str] = Field(default_factory=list)
    held_fixed: list[str] = Field(default_factory=list)
    finding: Optional[str] = None
    decision_rule: Optional[str] = None
    estimated_cost_usd: Optional[float] = None
    available_for_test_usd: Optional[float] = None
    fits_budget: Optional[bool] = None
    fits_deadline: Optional[bool] = None


class EvidenceRefItem(BaseModel):
    """Source citation supporting a claim in the plan."""

    source_id: str
    detail: str


class NetValueOverride(BaseModel):
    """Optional question-defined net_value primary metric override when outcome_value_usd is empty."""

    ad_variant_id: str
    scope_id: str
    value: Optional[float] = None
    status: MetricStatus = "confirmed"


class LLMCaseDecision(BaseModel):
    """Lean LLM output schema omitting deterministic decision_metrics_json to save ~80% output tokens."""

    case_id: str
    allocations_json: list[AllocationItem] = Field(default_factory=list)
    unallocated_budget_usd: float
    net_value_overrides: list[NetValueOverride] = Field(default_factory=list)
    creative_recommendations_json: list[CreativeRecommendationItem] = Field(default_factory=list)
    comparisons_json: list[ComparisonItem] = Field(default_factory=list)
    evidence_refs_json: list[EvidenceRefItem] = Field(default_factory=list)
    rationale: str


class LLMCaseBatch(BaseModel):
    """Batched LLM decisions for multiple cases in a single API request."""

    plans: list[LLMCaseDecision] = Field(default_factory=list)


class CasePlan(BaseModel):
    """Complete output record for a single marketing request."""

    case_id: str
    allocations_json: list[AllocationItem] = Field(default_factory=list)
    unallocated_budget_usd: float
    decision_metrics_json: list[DecisionMetricItem] = Field(default_factory=list)
    creative_recommendations_json: list[CreativeRecommendationItem] = Field(default_factory=list)
    comparisons_json: list[ComparisonItem] = Field(default_factory=list)
    evidence_refs_json: list[EvidenceRefItem] = Field(default_factory=list)
    rationale: str

    def to_csv_dict(self) -> dict[str, Any]:
        """Serialize into clean dicts with explicit nulls on required nullable fields."""
        allocs = [
            {
                "ad_variant_id": a.ad_variant_id,
                "scope": {"scope_id": a.scope.scope_id},
                "allocation_usd": format_number(a.allocation_usd),
            }
            for a in self.allocations_json
        ]

        dms: list[dict[str, Any]] = []
        for d in self.decision_metrics_json:
            item: dict[str, Any] = {
                "ad_variant_id": d.ad_variant_id,
                "scope": {"scope_id": d.scope.scope_id},
            }
            if d.spend_usd is not None:
                item["spend_usd"] = round(float(d.spend_usd), 2)
            if d.qualifying_outcomes is not None:
                item["qualifying_outcomes"] = int(d.qualifying_outcomes)
            item["primary"] = {
                "name": d.primary.name,
                "value": round(float(d.primary.value), 2) if d.primary.value is not None else None,
                "unit": d.primary.unit,
                "status": d.primary.status,
            }
            sec: dict[str, Any] = {
                "name": d.secondary.name,
                "value": round(float(d.secondary.value), 2) if d.secondary.value is not None else None,
                "unit": d.secondary.unit,
                "status": d.secondary.status,
                "operator": d.secondary.operator,
                "limit": format_number(d.secondary.limit),
                "meets_limit": d.secondary.meets_limit,
            }
            if d.secondary.numerator is not None:
                sec["numerator"] = int(d.secondary.numerator)
            if d.secondary.denominator is not None:
                sec["denominator"] = int(d.secondary.denominator)
            item["secondary"] = sec
            dms.append(item)

        crs: list[dict[str, Any]] = []
        for c in self.creative_recommendations_json:
            item = {
                "ad_variant_id": c.ad_variant_id,
                "element": c.element,
                "proposed_change": c.proposed_change,
            }
            if c.reference is not None:
                item["reference"] = c.reference
            if c.reason is not None:
                item["reason"] = c.reason
            if c.source_id is not None:
                item["source_id"] = c.source_id
            crs.append(item)

        comps: list[dict[str, Any]] = []
        for cp in self.comparisons_json:
            item = {
                "status": cp.status,
                "comparison_id": cp.comparison_id,
                "arms": cp.arms,
                "varied": cp.varied,
                "held_fixed": cp.held_fixed,
            }
            if cp.finding is not None:
                item["finding"] = cp.finding
            if cp.decision_rule is not None:
                item["decision_rule"] = cp.decision_rule
            if cp.estimated_cost_usd is not None:
                item["estimated_cost_usd"] = format_number(cp.estimated_cost_usd)
            if cp.available_for_test_usd is not None:
                item["available_for_test_usd"] = format_number(cp.available_for_test_usd)
            if cp.fits_budget is not None:
                item["fits_budget"] = cp.fits_budget
            if cp.fits_deadline is not None:
                item["fits_deadline"] = cp.fits_deadline
            comps.append(item)

        refs = [{"source_id": r.source_id, "detail": r.detail} for r in self.evidence_refs_json]

        return {
            "case_id": self.case_id,
            "allocations_json": allocs,
            "unallocated_budget_usd": format_number(self.unallocated_budget_usd),
            "decision_metrics_json": dms,
            "creative_recommendations_json": crs,
            "comparisons_json": comps,
            "evidence_refs_json": refs,
            "rationale": " ".join(self.rationale.split()),
        }

    def to_csv_row(self) -> dict[str, str]:
        """Serialize into single-line UTF-8 CSV row matching output_json.md."""
        d = self.to_csv_dict()
        return {
            "case_id": d["case_id"],
            "allocations_json": _compact_json(d["allocations_json"]),
            "unallocated_budget_usd": str(d["unallocated_budget_usd"]),
            "decision_metrics_json": _compact_json(d["decision_metrics_json"]),
            "creative_recommendations_json": _compact_json(d["creative_recommendations_json"]),
            "comparisons_json": _compact_json(d["comparisons_json"]),
            "evidence_refs_json": _compact_json(d["evidence_refs_json"]),
            "rationale": d["rationale"],
        }


def validate_and_enforce_guardrails(plan: CasePlan, evidence: dict[str, Any]) -> tuple[CasePlan, list[str]]:
    """Enforce eligibility, secondary limits, per-ad/scope caps, and budget reconciliation."""
    warnings: list[str] = []
    req = evidence["request"]
    budget_usd = float(req["budget_usd"])
    objective = req["objective"]

    scopes_by_id: dict[str, dict[str, Any]] = {s["scope_id"]: s for s in evidence.get("scopes", [])}
    candidates_by_key: dict[tuple[str, str], dict[str, Any]] = {
        (c["ad_id"], c["scope_id"]): c for c in evidence.get("candidates", [])
    }

    # Index LLM-provided decision metrics by (ad_id, scope_id) to allow net_value question-based terms
    dm_by_key: dict[tuple[str, str], DecisionMetricItem] = {
        (d.ad_variant_id, d.scope.scope_id): d for d in plan.decision_metrics_json
    }

    sanitized_allocs: list[AllocationItem] = []
    seen_alloc_keys: set[tuple[str, str]] = set()
    scope_spend_used: dict[str, float] = {}
    total_allocated = 0.0

    for alloc in plan.allocations_json:
        ad_id = alloc.ad_variant_id
        scope_id = alloc.scope.scope_id
        amount = round(float(alloc.allocation_usd), 2)

        if amount <= 0:
            warnings.append(f"Dropped non-positive allocation {amount} for ({ad_id}, {scope_id}).")
            continue

        if (ad_id, scope_id) in seen_alloc_keys:
            warnings.append(f"Dropped duplicate allocation for ({ad_id}, {scope_id}).")
            continue

        scope = scopes_by_id.get(scope_id)
        if not scope or scope.get("eligible") != 1:
            warnings.append(f"Rejected ineligible/unknown scope {scope_id} for {ad_id}.")
            continue

        cand = candidates_by_key.get((ad_id, scope_id))
        if not cand:
            warnings.append(f"Rejected ({ad_id}, {scope_id}) with no delivery evidence by as_of.")
            continue

        sec = cand["secondary"]
        if sec.get("status") != "confirmed" or sec.get("meets_limit") is not True:
            warnings.append(
                f"Rejected ({ad_id}, {scope_id}) because secondary metric status={sec.get('status')}, "
                f"meets_limit={sec.get('meets_limit')}."
            )
            continue

        pri = cand["primary"]
        dm = dm_by_key.get((ad_id, scope_id))
        pri_confirmed = pri.get("status") == "confirmed" or (
            objective == "net_value" and pri.get("status") == "projected"
        )
        if not pri_confirmed and objective == "net_value":
            # Allow net_value when question defines per-ad contribution/projection and outcomes are confirmed
            if cand.get("outcomes_status") == "confirmed" and dm and dm.primary.status in ("confirmed", "projected"):
                pri_confirmed = True
        if not pri_confirmed:
            warnings.append(
                f"Rejected ({ad_id}, {scope_id}) because primary metric is not confirmed (status={pri.get('status')})."
            )
            continue

        # Enforce effective per-ad cap, remaining scope cap, and remaining total budget
        eff_cap = cand.get("effective_cap_usd")
        scope_cap = scope.get("max_spend_usd")
        allowed = amount

        if eff_cap is not None and allowed > float(eff_cap) + 1e-9:
            warnings.append(f"Capped ({ad_id}, {scope_id}) from {allowed} to effective cap {eff_cap}.")
            allowed = float(eff_cap)

        if scope_cap is not None:
            scope_rem = max(0.0, round(float(scope_cap) - scope_spend_used.get(scope_id, 0.0), 2))
            if allowed > scope_rem + 1e-9:
                warnings.append(f"Capped ({ad_id}, {scope_id}) from {allowed} to remaining scope cap {scope_rem}.")
                allowed = scope_rem

        budget_rem = max(0.0, round(budget_usd - total_allocated, 2))
        if allowed > budget_rem + 1e-9:
            warnings.append(f"Capped ({ad_id}, {scope_id}) from {allowed} to remaining budget {budget_rem}.")
            allowed = budget_rem

        allowed = round(allowed, 2)
        if allowed <= 0:
            warnings.append(f"Dropped ({ad_id}, {scope_id}) after cap/budget reduction left 0.")
            continue

        seen_alloc_keys.add((ad_id, scope_id))
        scope_spend_used[scope_id] = round(scope_spend_used.get(scope_id, 0.0) + allowed, 2)
        total_allocated = round(total_allocated + allowed, 2)
        sanitized_allocs.append(
            AllocationItem(ad_variant_id=ad_id, scope=ScopeRef(scope_id=scope_id), allocation_usd=allowed)
        )

    unallocated = round(max(0.0, budget_usd - total_allocated), 2)

    # Reconcile proposed test budget feasibility if estimated_cost_usd is reported
    updated_comparisons: list[ComparisonItem] = []
    for comp in plan.comparisons_json:
        if comp.status == "proposed" and comp.estimated_cost_usd is not None:
            est = float(comp.estimated_cost_usd)
            fits = unallocated + 1e-9 >= est
            if comp.available_for_test_usd != unallocated or comp.fits_budget != fits:
                warnings.append(
                    f"Reconciled proposed comparison test feasibility: available={unallocated}, fits_budget={fits}."
                )
            comp = comp.model_copy(update={"available_for_test_usd": unallocated, "fits_budget": fits})
        updated_comparisons.append(comp)

    # Deterministically synchronize decision_metrics_json from evidence["candidates"]
    # to eliminate LLM transcription/arithmetic drift while preserving question-defined net_value.
    sync_dms: list[DecisionMetricItem] = []
    allow_llm_net_value = objective == "net_value" and req.get("outcome_value_usd") is None
    for cand in evidence.get("candidates", []):
        pri = cand["primary"]
        sec = cand["secondary"]
        llm_dm = dm_by_key.get((cand["ad_id"], cand["scope_id"]))
        if (
            allow_llm_net_value
            and pri["status"] == "unavailable"
            and cand.get("outcomes_status") == "confirmed"
            and llm_dm is not None
            and llm_dm.primary.status in ("confirmed", "projected")
        ):
            pri_obj = llm_dm.primary
        else:
            pri_obj = PrimaryMetric(
                name=pri["name"],
                value=pri["value"],
                unit=pri["unit"],
                status=pri["status"],
            )
        sync_dms.append(
            DecisionMetricItem(
                ad_variant_id=cand["ad_id"],
                scope=ScopeRef(scope_id=cand["scope_id"]),
                spend_usd=cand["spend_usd"],
                qualifying_outcomes=cand["qualifying_outcomes"],
                primary=pri_obj,
                secondary=SecondaryMetric(
                    name=sec["name"],
                    value=sec["value"],
                    unit=sec["unit"],
                    status=sec["status"],
                    operator=sec["operator"],
                    limit=sec["limit"],
                    meets_limit=sec["meets_limit"],
                    numerator=sec.get("numerator"),
                    denominator=sec.get("denominator"),
                ),
            )
        )

    # Deduplicate evidence refs and drop any source_id not present in valid_sources (cutoff <= as_of)
    valid_sources = evidence.get("valid_sources", {})
    dedup_refs: list[EvidenceRefItem] = []
    seen_refs: set[tuple[str, str]] = set()
    for ref in plan.evidence_refs_json:
        sid = ref.source_id.strip()
        detail = ref.detail.strip()
        if not sid or (valid_sources and sid not in valid_sources):
            if sid:
                warnings.append(f"Dropped invalid/post-cutoff citation source_id={sid}.")
            continue
        key = (sid, detail)
        if key not in seen_refs:
            seen_refs.add(key)
            dedup_refs.append(EvidenceRefItem(source_id=sid, detail=detail))

    if not dedup_refs:
        dedup_refs.append(
            EvidenceRefItem(
                source_id=req["case_id"],
                detail=f"Request {req['case_id']} as of {req['as_of']} with budget ${budget_usd:g}.",
            )
        )

    # Validate creative recommendation source_ids against valid_sources
    sanitized_crs: list[CreativeRecommendationItem] = []
    for cr in plan.creative_recommendations_json:
        if cr.source_id and valid_sources and cr.source_id not in valid_sources:
            warnings.append(f"Cleared invalid creative source_id={cr.source_id}.")
            cr = cr.model_copy(update={"source_id": None})
        sanitized_crs.append(cr)

    sanitized_plan = plan.model_copy(
        update={
            "case_id": req["case_id"],
            "allocations_json": sanitized_allocs,
            "unallocated_budget_usd": unallocated,
            "decision_metrics_json": sync_dms,
            "creative_recommendations_json": sanitized_crs,
            "comparisons_json": updated_comparisons,
            "evidence_refs_json": dedup_refs,
        }
    )
    return sanitized_plan, warnings


def llm_decision_to_case_plan(
    decision: LLMCaseDecision,
    evidence: dict[str, Any],
) -> tuple[CasePlan, list[str]]:
    """Expand a lean LLMCaseDecision into a full, guardrail-validated CasePlan."""
    req = evidence["request"]
    sec_op: Literal["<=", ">="] = "<=" if req["secondary_operator"] == "<=" else ">="
    stub_dms: list[DecisionMetricItem] = [
        DecisionMetricItem(
            ad_variant_id=ov.ad_variant_id,
            scope=ScopeRef(scope_id=ov.scope_id),
            primary=PrimaryMetric(
                name="net_value",
                value=ov.value,
                unit="USD",
                status=ov.status,
            ),
            secondary=SecondaryMetric(
                name=req["secondary_metric"],
                value=None,
                unit="percent",
                status="pending",
                operator=sec_op,
                limit=float(req["secondary_limit_pct"]),
                meets_limit=None,
            ),
        )
        for ov in decision.net_value_overrides
    ]

    raw_plan = CasePlan(
        case_id=decision.case_id,
        allocations_json=decision.allocations_json,
        unallocated_budget_usd=decision.unallocated_budget_usd,
        decision_metrics_json=stub_dms,
        creative_recommendations_json=decision.creative_recommendations_json,
        comparisons_json=decision.comparisons_json,
        evidence_refs_json=decision.evidence_refs_json,
        rationale=decision.rationale,
    )
    return validate_and_enforce_guardrails(raw_plan, evidence)
