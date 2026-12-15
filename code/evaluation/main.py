"""End-to-end evaluator for generated campaign allocation CSVs and traces."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Optional

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from schemas import CasePlan, OUTPUT_CSV_COLUMNS
from tools import DatasetRepository


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate campaign budget allocation predictions against schemas, SQLite evidence, and optional reference CSV."
    )
    parser.add_argument(
        "--requests",
        default="dataset/marketing_requests.csv",
        help="Path to requests CSV.",
    )
    parser.add_argument(
        "--predictions",
        default="output.csv",
        help="Path to generated output CSV.",
    )
    parser.add_argument(
        "--dataset-dir",
        default="dataset",
        help="Path to dataset directory.",
    )
    parser.add_argument(
        "--reference",
        default=None,
        help="Optional reference CSV (e.g., dataset/sample_output.csv) for accuracy comparison.",
    )
    parser.add_argument(
        "--trace-dir",
        default="code/evaluation/traces",
        help="Directory containing per-case trace JSON files.",
    )
    parser.add_argument(
        "--output-report",
        default="code/evaluation/evaluation.md",
        help="Path to write evaluation markdown report.",
    )
    return parser.parse_args()


def _norm_alloc_set(alloc_list: list[dict[str, Any]]) -> set[tuple[str, str, float]]:
    return {
        (a["ad_variant_id"], a["scope"]["scope_id"], round(float(a["allocation_usd"]), 2))
        for a in alloc_list
    }


def evaluate_case(
    req: dict[str, Any],
    pred_row: Optional[dict[str, str]],
    repo: DatasetRepository,
    ref_row: Optional[dict[str, str]] = None,
    trace_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Evaluate a single case across schema, evidence cutoff, reasoning, decision, and optional reference."""
    case_id = req["case_id"]
    if pred_row is None:
        return {
            "case_id": case_id,
            "verdict": "FAIL",
            "reason": "Missing row in predictions CSV.",
            "checks": ["schema: FAIL (missing row)"],
            "ref_alloc_match": False if ref_row else None,
        }

    evidence = repo.build_case_evidence_bundle(req)
    as_of = req["as_of"]
    budget_usd = float(req["budget_usd"])
    failures: list[str] = []
    warnings: list[str] = []
    checks: list[str] = []

    # 1. Schema & JSON format check
    try:
        parsed_payload: dict[str, Any] = {
            "case_id": pred_row["case_id"],
            "unallocated_budget_usd": float(pred_row["unallocated_budget_usd"]),
            "rationale": pred_row["rationale"],
        }
        for col in [
            "allocations_json",
            "decision_metrics_json",
            "creative_recommendations_json",
            "comparisons_json",
            "evidence_refs_json",
        ]:
            raw_cell = pred_row[col]
            if "\n" in raw_cell or "\r" in raw_cell:
                warnings.append(f"{col} contains raw newlines")
            arr = json.loads(raw_cell)
            if not isinstance(arr, list):
                raise ValueError(f"{col} must be a JSON array")
            parsed_payload[col] = arr
        plan = CasePlan.model_validate(parsed_payload)
        checks.append("schema: PASS")
    except Exception as exc:
        return {
            "case_id": case_id,
            "verdict": "FAIL",
            "reason": f"Schema/JSON validation failed: {exc}",
            "checks": [f"schema: FAIL ({exc})"],
            "ref_alloc_match": False if ref_row else None,
        }

    # 2. Evidence retrieval & cutoff check
    valid_sources = evidence["valid_sources"]
    bad_sources: list[str] = []
    for ref in plan.evidence_refs_json:
        src = valid_sources.get(ref.source_id)
        if src is None:
            bad_sources.append(f"{ref.source_id}(unknown_or_post_cutoff)")
        elif src["reported_on"] > as_of:
            bad_sources.append(f"{ref.source_id}(reported {src['reported_on']} > {as_of})")
    if not plan.evidence_refs_json:
        warnings.append("evidence_refs_json is empty")
    if bad_sources:
        failures.append(f"Invalid/post-cutoff citations: {', '.join(bad_sources[:5])}")
        checks.append(f"evidence: FAIL ({len(bad_sources)} invalid citations)")
    else:
        checks.append(f"evidence: PASS ({len(plan.evidence_refs_json)} valid citations <= {as_of})")

    # 3. Reasoning check (metric math + proposed comparison math)
    cand_map = {(c["ad_id"], c["scope_id"]): c for c in evidence["candidates"]}
    metric_mismatches: list[str] = []
    for dm in plan.decision_metrics_json:
        cand = cand_map.get((dm.ad_variant_id, dm.scope.scope_id))
        if not cand:
            metric_mismatches.append(f"({dm.ad_variant_id},{dm.scope.scope_id}) not in scope deliveries")
            continue
        exp_pri = cand["primary"]
        exp_sec = cand["secondary"]
        if exp_pri["status"] in ("confirmed", "projected") and dm.primary.status == exp_pri["status"]:
            if exp_pri["value"] is not None and dm.primary.value is not None:
                if abs(float(dm.primary.value) - float(exp_pri["value"])) > 0.05:
                    metric_mismatches.append(
                        f"({dm.ad_variant_id},{dm.scope.scope_id}) primary {dm.primary.value} != {exp_pri['value']}"
                    )
        elif dm.primary.status != exp_pri["status"] and not (
            req["objective"] == "net_value" and req["outcome_value_usd"] is None
        ):
            metric_mismatches.append(
                f"({dm.ad_variant_id},{dm.scope.scope_id}) primary status {dm.primary.status} != {exp_pri['status']}"
            )

        if dm.secondary.status != exp_sec["status"]:
            metric_mismatches.append(
                f"({dm.ad_variant_id},{dm.scope.scope_id}) secondary status {dm.secondary.status} != {exp_sec['status']}"
            )
        elif exp_sec["status"] == "confirmed":
            if dm.secondary.meets_limit != exp_sec["meets_limit"]:
                metric_mismatches.append(
                    f"({dm.ad_variant_id},{dm.scope.scope_id}) meets_limit {dm.secondary.meets_limit} != {exp_sec['meets_limit']}"
                )
            if exp_sec["value"] is not None and dm.secondary.value is not None:
                if abs(float(dm.secondary.value) - float(exp_sec["value"])) > 0.05:
                    metric_mismatches.append(
                        f"({dm.ad_variant_id},{dm.scope.scope_id}) secondary {dm.secondary.value} != {exp_sec['value']}"
                    )

    for comp in plan.comparisons_json:
        if comp.status == "proposed" and comp.estimated_cost_usd is not None:
            if comp.available_for_test_usd is not None and abs(
                float(comp.available_for_test_usd) - float(plan.unallocated_budget_usd)
            ) > 0.01:
                metric_mismatches.append("proposed test available_for_test_usd != unallocated_budget_usd")
            if comp.fits_budget is not None:
                expected_fit = float(plan.unallocated_budget_usd) + 1e-9 >= float(comp.estimated_cost_usd)
                if comp.fits_budget != expected_fit:
                    metric_mismatches.append("proposed test fits_budget mismatch")

    if metric_mismatches:
        failures.append("Reasoning mismatch: " + "; ".join(metric_mismatches[:4]))
        checks.append(f"reasoning: FAIL ({len(metric_mismatches)} mismatches)")
    else:
        checks.append(f"reasoning: PASS ({len(plan.decision_metrics_json)} metrics verified)")

    # 4. Decision check (eligibility, secondary limit, caps, budget reconciliation)
    scope_map = {s["scope_id"]: s for s in evidence["scopes"]}
    decision_errors: list[str] = []
    scope_totals: dict[str, float] = {}
    total_alloc = 0.0

    for alloc in plan.allocations_json:
        aid = alloc.ad_variant_id
        sid = alloc.scope.scope_id
        amt = float(alloc.allocation_usd)
        total_alloc += amt
        scope_totals[sid] = scope_totals.get(sid, 0.0) + amt

        sc = scope_map.get(sid)
        if not sc or sc.get("eligible") != 1:
            decision_errors.append(f"ineligible scope {sid}")
            continue
        cand = cand_map.get((aid, sid))
        if not cand:
            decision_errors.append(f"no delivery for ({aid},{sid})")
            continue
        if cand["secondary"]["status"] != "confirmed" or cand["secondary"]["meets_limit"] is not True:
            decision_errors.append(f"({aid},{sid}) fails or has pending secondary limit")
        eff_cap = cand.get("effective_cap_usd")
        if eff_cap is not None and amt > float(eff_cap) + 1e-6:
            decision_errors.append(f"({aid},{sid}) alloc {amt} > effective cap {eff_cap}")

    for sid, samt in scope_totals.items():
        sc = scope_map.get(sid)
        if sc and sc.get("max_spend_usd") is not None and samt > float(sc["max_spend_usd"]) + 1e-6:
            decision_errors.append(f"scope {sid} total {samt} > scope cap {sc['max_spend_usd']}")

    if abs((total_alloc + float(plan.unallocated_budget_usd)) - budget_usd) > 0.01:
        decision_errors.append(
            f"budget mismatch: alloc {total_alloc} + unalloc {plan.unallocated_budget_usd} != {budget_usd}"
        )

    if decision_errors:
        failures.append("Decision constraint error: " + "; ".join(decision_errors))
        checks.append("decision: FAIL")
    else:
        checks.append(f"decision: PASS (allocated=${total_alloc:g}, unallocated=${plan.unallocated_budget_usd:g})")

    # 5. Optional trace & reference comparison
    if trace_path is not None and not trace_path.exists():
        warnings.append("missing trace JSON")

    ref_alloc_match: Optional[bool] = None
    if ref_row is not None:
        ref_allocs = _norm_alloc_set(json.loads(ref_row["allocations_json"]))
        pred_allocs = _norm_alloc_set([a.model_dump() for a in plan.allocations_json])
        ref_unalloc = round(float(ref_row["unallocated_budget_usd"]), 2)
        pred_unalloc = round(float(plan.unallocated_budget_usd), 2)
        ref_alloc_match = (ref_allocs == pred_allocs) and (abs(ref_unalloc - pred_unalloc) <= 0.01)

        ref_cr = json.loads(ref_row["creative_recommendations_json"])
        ref_cp = json.loads(ref_row["comparisons_json"])
        if ref_alloc_match:
            checks.append("reference_alloc: EXACT MATCH")
        else:
            warnings.append(f"reference_alloc differs (pred={sorted(pred_allocs)} vs ref={sorted(ref_allocs)})")
            checks.append("reference_alloc: DIFF")
        if ref_cr and not plan.creative_recommendations_json:
            warnings.append(f"reference has {len(ref_cr)} creative_recommendations_json")
        if len(ref_cp) > len(plan.comparisons_json):
            warnings.append(f"reference has {len(ref_cp)} comparisons vs {len(plan.comparisons_json)}")

    if failures:
        verdict = "FAIL"
        reason = " | ".join(failures)
    elif warnings:
        verdict = "WARN"
        reason = "; ".join(warnings)
    else:
        verdict = "PASS"
        reason = "All schema, cutoff, metric, cap, and budget checks passed."

    return {
        "case_id": case_id,
        "verdict": verdict,
        "reason": reason,
        "checks": checks,
        "ref_alloc_match": ref_alloc_match,
    }


def main() -> int:
    args = parse_args()
    repo = DatasetRepository(args.dataset_dir)
    requests = repo.load_requests(args.requests)

    with open(args.predictions, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != OUTPUT_CSV_COLUMNS:
            raise ValueError(
                f"Header mismatch in {args.predictions}: {reader.fieldnames} != {OUTPUT_CSV_COLUMNS}"
            )
        preds = {r["case_id"]: r for r in reader}

    refs: dict[str, dict[str, str]] = {}
    if args.reference:
        with open(args.reference, encoding="utf-8", newline="") as f:
            refs = {r["case_id"]: r for r in csv.DictReader(f)}

    trace_dir = Path(args.trace_dir) if args.trace_dir else None

    # Only evaluate requests present in predictions when evaluating a subset (--limit),
    # or all requests if full run.
    target_requests = [r for r in requests if r["case_id"] in preds]
    if len(target_requests) == 0:
        target_requests = requests

    results = [
        evaluate_case(
            req=r,
            pred_row=preds.get(r["case_id"]),
            repo=repo,
            ref_row=refs.get(r["case_id"]),
            trace_path=(trace_dir / f"{r['case_id']}.json") if trace_dir else None,
        )
        for r in target_requests
    ]

    pass_cnt = sum(1 for x in results if x["verdict"] == "PASS")
    warn_cnt = sum(1 for x in results if x["verdict"] == "WARN")
    fail_cnt = sum(1 for x in results if x["verdict"] == "FAIL")

    lines = [
        "# Evaluation Report",
        "",
        f"- **Predictions file**: `{args.predictions}`",
        f"- **Requests evaluated**: {len(results)} (of {len(requests)} in `{args.requests}`)",
        f"- **PASS**: {pass_cnt}",
        f"- **WARN**: {warn_cnt}",
        f"- **FAIL**: {fail_cnt}",
    ]
    if refs:
        ref_checked = [x for x in results if x["ref_alloc_match"] is not None]
        ref_exact = sum(1 for x in ref_checked if x["ref_alloc_match"])
        lines.append(
            f"- **Reference allocation exact match**: {ref_exact}/{len(ref_checked)}"
        )

    lines.extend(
        [
            "",
            "## Case Verdicts",
            "",
            "| case_id | Verdict | Checks | Reason |",
            "| --- | --- | --- | --- |",
        ]
    )
    for res in results:
        checks_str = "; ".join(res["checks"]).replace("|", "/")
        reason_str = res["reason"].replace("|", "/")
        lines.append(f"| `{res['case_id']}` | **{res['verdict']}** | {checks_str} | {reason_str} |")
    lines.append("")

    out_path = Path(args.output_report)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"Evaluated {len(results)} cases -> PASS={pass_cnt}, WARN={warn_cnt}, FAIL={fail_cnt}. Report: {out_path}")
    return 1 if fail_cnt > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
