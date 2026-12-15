"""Deterministic SQLite retrieval, cutoff filtering, metric calculations, and baseline planning."""

from __future__ import annotations

import csv
import glob
import math
import os
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

from schemas import (
    AllocationItem,
    CasePlan,
    ComparisonItem,
    DecisionMetricItem,
    EvidenceRefItem,
    PrimaryMetric,
    ScopeRef,
    SecondaryMetric,
    validate_and_enforce_guardrails,
)


def _parse_float(val: str | None) -> Optional[float]:
    if val is None or str(val).strip() == "":
        return None
    return float(str(val).strip())


def format_timestamp_ms(ms: int) -> str:
    """Format milliseconds into MM:SS or MM:SS.s matching output_json.md."""
    total_sec = ms / 1000.0
    minutes = int(total_sec // 60)
    seconds = total_sec - (minutes * 60)
    if abs(seconds - round(seconds)) < 1e-6:
        return f"{minutes:02d}:{int(round(seconds)):02d}"
    return f"{minutes:02d}:{seconds:04.1f}"


def check_secondary_limit(exact_pct: float, operator: str, limit_pct: float) -> bool:
    """Evaluate secondary metric limit with floating-point tolerance."""
    if operator == "<=":
        return exact_pct <= limit_pct + 1e-9
    if operator == ">=":
        return exact_pct >= limit_pct - 1e-9
    raise ValueError(f"Unsupported secondary_operator: {operator}")


def _parse_question_ad_contributions(question: str) -> dict[str, float]:
    """Parse per-ad contribution amounts stated directly in the request question."""
    pairs = re.findall(
        r"\$([0-9]+(?:\.[0-9]+)?)\s+(?:per\s+qualifying\s+\w+\s+)?for\s+(ad_\d+)",
        question,
        re.IGNORECASE,
    )
    return {ad_id: float(amt) for amt, ad_id in pairs}


def _parse_limit_contribution(reason: str | None) -> Optional[float]:
    """Parse per-order contribution from signed finance terms in ad_limits.reason."""
    if not reason:
        return None
    m = re.search(
        r"Contribution\s+is\s+\$([0-9]+(?:\.[0-9]+)?)\s+per\s+qualifying",
        reason,
        re.IGNORECASE,
    )
    return float(m.group(1)) if m else None


class DatasetRepository:
    """Read-only deterministic access to dataset/ briefs, CSVs, and SQLite databases."""

    def __init__(self, dataset_dir: str | Path = "dataset") -> None:
        self.dataset_dir = Path(dataset_dir)
        self._brief_index: dict[str, dict[str, str]] | None = None

    def _connect(self, db_name: str) -> sqlite3.Connection:
        db_path = (self.dataset_dir / db_name).resolve()
        conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    def load_requests(self, csv_path: str | Path) -> list[dict[str, Any]]:
        """Load marketing requests CSV and parse numeric fields."""
        rows: list[dict[str, Any]] = []
        with open(csv_path, encoding="utf-8", newline="") as f:
            for raw in csv.DictReader(f):
                rows.append(
                    {
                        "case_id": raw["case_id"].strip(),
                        "campaign_id": raw["campaign_id"].strip(),
                        "question": raw["question"].strip(),
                        "as_of": raw["as_of"].strip(),
                        "decision_deadline": raw["decision_deadline"].strip(),
                        "budget_usd": float(raw["budget_usd"]),
                        "objective": raw["objective"].strip(),
                        "success_event": raw["success_event"].strip(),
                        "outcome_value_usd": _parse_float(raw.get("outcome_value_usd")),
                        "incentive_cost_usd": _parse_float(raw.get("incentive_cost_usd")),
                        "secondary_metric": raw["secondary_metric"].strip(),
                        "secondary_operator": raw["secondary_operator"].strip(),
                        "secondary_limit_pct": float(raw["secondary_limit_pct"]),
                    }
                )
        return rows

    def load_campaign_brief(self, campaign_id: str) -> dict[str, str]:
        """Load markdown campaign brief matching campaign_id."""
        if self._brief_index is None:
            self._brief_index = {}
            for path_str in sorted(glob.glob(str(self.dataset_dir / "campaign_briefs" / "*.md"))):
                p = Path(path_str)
                text = p.read_text(encoding="utf-8")
                m = re.search(r"`(campaign_\d+)`", text)
                if m:
                    self._brief_index[m.group(1)] = {
                        "campaign_id": m.group(1),
                        "filename": p.name,
                        "text": text,
                    }
        return self._brief_index.get(
            campaign_id,
            {"campaign_id": campaign_id, "filename": "", "text": ""},
        )

    def get_case_scopes(self, case_id: str) -> list[dict[str, Any]]:
        """Fetch all scopes associated with case_id from case_scopes.sqlite."""
        with self._connect("case_scopes.sqlite") as conn:
            cur = conn.execute(
                "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
                (case_id,),
            )
            return [dict(r) for r in cur.fetchall()]

    def get_ads_for_campaign(self, campaign_id: str) -> list[dict[str, Any]]:
        """Fetch all campaign and peer ads for campaign_id from ads.sqlite."""
        with self._connect("ads.sqlite") as conn:
            cur = conn.execute(
                "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_id",
                (campaign_id,),
            )
            return [dict(r) for r in cur.fetchall()]

    def get_deliveries(self, scope_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        """Fetch delivery records in scope_ids with delivery_date <= as_of, enriched with ad metadata."""
        if not scope_ids:
            return []
        placeholders = ",".join("?" for _ in scope_ids)
        with self._connect("delivery_report.sqlite") as conn_del:
            rows = [
                dict(r)
                for r in conn_del.execute(
                    f"""
                    SELECT * FROM delivery_report
                    WHERE scope_id IN ({placeholders}) AND delivery_date <= ?
                    ORDER BY delivery_date, delivery_id
                    """,
                    (*scope_ids, as_of),
                ).fetchall()
            ]
        if not rows:
            return []
        ad_ids = sorted({r["ad_id"] for r in rows})
        ad_ph = ",".join("?" for _ in ad_ids)
        with self._connect("ads.sqlite") as conn_ads:
            ads_map = {
                r["ad_id"]: dict(r)
                for r in conn_ads.execute(
                    f"SELECT * FROM ads WHERE ad_id IN ({ad_ph})",
                    ad_ids,
                ).fetchall()
            }
        for row in rows:
            ad = ads_map.get(row["ad_id"], {})
            row["campaign_id"] = ad.get("campaign_id")
            row["ad_copy"] = ad.get("ad_copy")
            row["cta"] = ad.get("cta")
            row["media_path"] = ad.get("media_path", "")
            row["ad_source"] = ad.get("ad_source")
            row["brand"] = ad.get("brand")
        return rows

    def get_latest_outcome_reports(
        self, delivery_ids: list[str], as_of: str
    ) -> dict[tuple[str, str], dict[str, Any]]:
        """Fetch latest outcome/funnel report per (delivery_id, event) with reported_on <= as_of."""
        if not delivery_ids:
            return {}
        placeholders = ",".join("?" for _ in delivery_ids)
        with self._connect("outcome_reports.sqlite") as conn:
            rows = [
                dict(r)
                for r in conn.execute(
                    f"""
                    SELECT * FROM outcome_reports
                    WHERE delivery_id IN ({placeholders}) AND reported_on <= ?
                    ORDER BY delivery_id, event, reported_on ASC, report_id ASC
                    """,
                    (*delivery_ids, as_of),
                ).fetchall()
            ]

        latest: dict[tuple[str, str], dict[str, Any]] = {}
        for r in rows:
            key = (r["delivery_id"], r["event"])
            is_pending = r["count"] is None or (r["settles_on"] is not None and r["settles_on"] > as_of)
            latest[key] = {
                **r,
                "status": "pending" if is_pending else "confirmed",
                "effective_count": None if is_pending else int(r["count"]),
            }
        return latest

    def get_latest_secondary_reports(
        self,
        delivery_ids: list[str],
        as_of: str,
        operator: str,
        limit_pct: float,
    ) -> dict[tuple[str, str], dict[str, Any]]:
        """Fetch latest secondary report per (delivery_id, metric) with reported_on <= as_of."""
        if not delivery_ids:
            return {}
        placeholders = ",".join("?" for _ in delivery_ids)
        with self._connect("secondary_reports.sqlite") as conn:
            rows = [
                dict(r)
                for r in conn.execute(
                    f"""
                    SELECT * FROM secondary_reports
                    WHERE delivery_id IN ({placeholders}) AND reported_on <= ?
                    ORDER BY delivery_id, metric, reported_on ASC, report_id ASC
                    """,
                    (*delivery_ids, as_of),
                ).fetchall()
            ]

        latest: dict[tuple[str, str], dict[str, Any]] = {}
        for r in rows:
            key = (r["delivery_id"], r["metric"])
            is_pending = r["numerator"] is None or (r["settles_on"] is not None and r["settles_on"] > as_of)
            if is_pending:
                status = "pending"
                value = None
                meets_limit = None
            elif r["denominator"] is None or int(r["denominator"]) == 0:
                status = "unavailable"
                value = None
                meets_limit = None
            else:
                status = "confirmed"
                exact_pct = (float(r["numerator"]) / float(r["denominator"])) * 100.0
                value = round(exact_pct, 2)
                meets_limit = check_secondary_limit(exact_pct, operator, limit_pct)

            latest[key] = {
                **r,
                "status": status,
                "value_pct": value,
                "meets_limit": meets_limit,
            }
        return latest

    def get_ad_limits(
        self, scope_ids: list[str], as_of: str
    ) -> tuple[dict[tuple[str, str], dict[str, Any]], list[dict[str, Any]]]:
        """Fetch latest active (effective_on <= as_of) and upcoming (effective_on > as_of) ad limits."""
        if not scope_ids:
            return {}, []
        placeholders = ",".join("?" for _ in scope_ids)
        with self._connect("ad_limits.sqlite") as conn:
            rows = [
                dict(r)
                for r in conn.execute(
                    f"""
                    SELECT * FROM ad_limits
                    WHERE scope_id IN ({placeholders}) AND reported_on <= ?
                    ORDER BY effective_on ASC, reported_on ASC, limit_id ASC
                    """,
                    (*scope_ids, as_of),
                ).fetchall()
            ]

        active: dict[tuple[str, str], dict[str, Any]] = {}
        upcoming: list[dict[str, Any]] = []
        for r in rows:
            if r["effective_on"] <= as_of:
                active[(r["scope_id"], r["ad_id"])] = r
            else:
                upcoming.append(r)
        return active, upcoming

    def get_ab_tests(
        self,
        delivery_ids: list[str],
        as_of: str,
        success_event: str,
        secondary_metric: str,
        operator: str,
        limit_pct: float,
    ) -> list[dict[str, Any]]:
        """Fetch completed A/B tests involving delivery_ids with reported_on <= as_of."""
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        with self._connect("ab_tests.sqlite") as conn:
            comp_ids = [
                r[0]
                for r in conn.execute(
                    f"""
                    SELECT DISTINCT comparison_id FROM ab_tests
                    WHERE delivery_id IN ({placeholders}) AND reported_on <= ?
                    ORDER BY comparison_id
                    """,
                    (*delivery_ids, as_of),
                ).fetchall()
            ]
            if not comp_ids:
                return []
            c_ph = ",".join("?" for _ in comp_ids)
            ab_rows = [
                dict(r)
                for r in conn.execute(
                    f"""
                    SELECT * FROM ab_tests
                    WHERE comparison_id IN ({c_ph}) AND reported_on <= ?
                    ORDER BY comparison_id, arm_id, delivery_id
                    """,
                    (*comp_ids, as_of),
                ).fetchall()
            ]

        all_dids = sorted({r["delivery_id"] for r in ab_rows})
        d_ph = ",".join("?" for _ in all_dids)
        with self._connect("delivery_report.sqlite") as conn_del:
            del_map = {
                r["delivery_id"]: dict(r)
                for r in conn_del.execute(
                    f"SELECT * FROM delivery_report WHERE delivery_id IN ({d_ph})",
                    all_dids,
                ).fetchall()
            }
        outcomes = self.get_latest_outcome_reports(all_dids, as_of)
        secondaries = self.get_latest_secondary_reports(all_dids, as_of, operator, limit_pct)

        by_comp: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in ab_rows:
            by_comp[r["comparison_id"]].append(r)

        results: list[dict[str, Any]] = []
        for comp_id, rows in by_comp.items():
            arms_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in rows:
                arms_map[r["arm_id"]].append(r)

            arms_summary: list[dict[str, Any]] = []
            for arm_id, arm_rows in sorted(arms_map.items()):
                arm_dids = [ar["delivery_id"] for ar in arm_rows]
                total_spend = 0.0
                total_outcomes = 0
                outcomes_pending = False
                sec_num = 0
                sec_den = 0
                sec_pending = False
                sec_missing = False
                ad_ids = []

                for did in arm_dids:
                    d_info = del_map.get(did, {})
                    if d_info:
                        total_spend += float(d_info["spend_usd"])
                        ad_ids.append(d_info["ad_id"])
                    out_r = outcomes.get((did, success_event))
                    if not out_r or out_r["status"] == "pending":
                        outcomes_pending = True
                    elif out_r["effective_count"] is not None:
                        total_outcomes += int(out_r["effective_count"])

                    sec_r = secondaries.get((did, secondary_metric))
                    if not sec_r:
                        sec_missing = True
                    elif sec_r["status"] == "pending":
                        sec_pending = True
                    elif sec_r["status"] == "confirmed":
                        sec_num += int(sec_r["numerator"])
                        sec_den += int(sec_r["denominator"])

                cpo = (
                    round(total_spend / total_outcomes, 2)
                    if (not outcomes_pending and total_outcomes > 0)
                    else None
                )
                sec_pct = None
                sec_meets = None
                sec_status = "confirmed"
                if sec_pending:
                    sec_status = "pending"
                elif sec_missing or sec_den == 0:
                    sec_status = "unavailable"
                else:
                    exact_pct = (sec_num / sec_den) * 100.0
                    sec_pct = round(exact_pct, 2)
                    sec_meets = check_secondary_limit(exact_pct, operator, limit_pct)

                arms_summary.append(
                    {
                        "arm_id": arm_id,
                        "delivery_ids": arm_dids,
                        "ad_ids": sorted(set(ad_ids)),
                        "assignment_method": arm_rows[0]["assignment_method"],
                        "changed_element": arm_rows[0]["changed_element"],
                        "held_fixed": arm_rows[0]["held_fixed"],
                        "spend_usd": round(total_spend, 2),
                        "qualifying_outcomes": None if outcomes_pending else total_outcomes,
                        "cost_per_outcome_usd": cpo,
                        "secondary_status": sec_status,
                        "secondary_numerator": None if sec_status != "confirmed" else sec_num,
                        "secondary_denominator": None if sec_status != "confirmed" else sec_den,
                        "secondary_value_pct": sec_pct,
                        "secondary_meets_limit": sec_meets,
                    }
                )

            results.append(
                {
                    "comparison_id": comp_id,
                    "reported_on": rows[0]["reported_on"],
                    "arms": arms_summary,
                }
            )
        return results

    def get_video_segments(self, delivery_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        """Fetch video segment engagement metrics with reported_on <= as_of."""
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        with self._connect("video_segment_metrics.sqlite") as conn:
            rows = [
                dict(r)
                for r in conn.execute(
                    f"""
                    SELECT * FROM video_segment_metrics
                    WHERE delivery_id IN ({placeholders}) AND reported_on <= ?
                    ORDER BY delivery_id, segment_start_ms ASC
                    """,
                    (*delivery_ids, as_of),
                ).fetchall()
            ]
        for r in rows:
            starts = int(r["playbacks_at_start"])
            ends = int(r["playbacks_at_end"])
            clicks = r["cta_clicks"]
            r["timestamp_range"] = (
                f"{format_timestamp_ms(int(r['segment_start_ms']))}–"
                f"{format_timestamp_ms(int(r['segment_end_ms']))}"
            )
            r["retention_pct"] = round((ends / starts) * 100.0, 2) if starts > 0 else None
            r["cta_clicks_per_100_starts"] = (
                round((float(clicks) / starts) * 100.0, 2) if (clicks is not None and starts > 0) else None
            )
        return rows

    def get_peer_benchmarks(
        self, campaign_id: str, as_of: str, operator: str, limit_pct: float
    ) -> list[dict[str, Any]]:
        """Fetch peer ads for campaign_id along with their peer-scope delivery and report summaries."""
        with self._connect("ads.sqlite") as conn:
            peer_ads = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM ads WHERE campaign_id = ? AND ad_source = 'peer' ORDER BY ad_id",
                    (campaign_id,),
                ).fetchall()
            ]
        if not peer_ads:
            return []

        ad_ids = [a["ad_id"] for a in peer_ads]
        ad_ph = ",".join("?" for _ in ad_ids)
        with self._connect("delivery_report.sqlite") as conn_del:
            deliveries = [
                dict(r)
                for r in conn_del.execute(
                    f"SELECT * FROM delivery_report WHERE ad_id IN ({ad_ph}) AND delivery_date <= ? ORDER BY delivery_id",
                    (*ad_ids, as_of),
                ).fetchall()
            ]
        scope_ids = sorted({d["scope_id"] for d in deliveries})
        scopes_map: dict[str, dict[str, Any]] = {}
        if scope_ids:
            s_ph = ",".join("?" for _ in scope_ids)
            with self._connect("case_scopes.sqlite") as conn_sc:
                scopes_map = {
                    r["scope_id"]: dict(r)
                    for r in conn_sc.execute(
                        f"SELECT * FROM case_scopes WHERE scope_id IN ({s_ph})",
                        scope_ids,
                    ).fetchall()
                }
        dids = [d["delivery_id"] for d in deliveries]
        outcomes = self.get_latest_outcome_reports(dids, as_of)
        secondaries = self.get_latest_secondary_reports(dids, as_of, operator, limit_pct)
        segments = self.get_video_segments(dids, as_of)

        seg_by_del: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for s in segments:
            seg_by_del[s["delivery_id"]].append(s)
        out_by_del: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for (did, _), val in outcomes.items():
            out_by_del[did].append(val)
        sec_by_del: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for (did, _), val in secondaries.items():
            sec_by_del[did].append(val)

        del_by_ad: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for d in deliveries:
            d_copy = dict(d)
            d_copy["scope"] = scopes_map.get(d["scope_id"], {})
            d_copy["outcome_reports"] = out_by_del.get(d["delivery_id"], [])
            d_copy["secondary_reports"] = sec_by_del.get(d["delivery_id"], [])
            d_copy["video_segments"] = seg_by_del.get(d["delivery_id"], [])
            del_by_ad[d["ad_id"]].append(d_copy)

        for a in peer_ads:
            a["deliveries"] = del_by_ad.get(a["ad_id"], [])
        return peer_ads

    def build_case_evidence_bundle(self, request: dict[str, Any]) -> dict[str, Any]:
        """Assemble complete cutoff-compliant evidence and deterministic metric/cap calculations."""
        case_id = request["case_id"]
        campaign_id = request["campaign_id"]
        as_of = request["as_of"]
        objective = request["objective"]
        success_event = request["success_event"]
        sec_metric = request["secondary_metric"]
        sec_op = request["secondary_operator"]
        sec_limit = float(request["secondary_limit_pct"])
        outcome_val = request.get("outcome_value_usd")
        incentive_cost = request.get("incentive_cost_usd") or 0.0

        brief = self.load_campaign_brief(campaign_id)
        scopes = self.get_case_scopes(case_id)
        scope_map = {s["scope_id"]: s for s in scopes}
        scope_ids = [s["scope_id"] for s in scopes]

        deliveries = self.get_deliveries(scope_ids, as_of)
        delivery_ids = [d["delivery_id"] for d in deliveries]

        outcome_reports = self.get_latest_outcome_reports(delivery_ids, as_of)
        secondary_reports = self.get_latest_secondary_reports(delivery_ids, as_of, sec_op, sec_limit)
        active_limits, upcoming_limits = self.get_ad_limits(scope_ids, as_of)
        ab_tests = self.get_ab_tests(delivery_ids, as_of, success_event, sec_metric, sec_op, sec_limit)
        video_segments = self.get_video_segments(delivery_ids, as_of)
        peer_benchmarks = self.get_peer_benchmarks(campaign_id, as_of, sec_op, sec_limit)
        campaign_ads = self.get_ads_for_campaign(campaign_id)

        # Group deliveries by (ad_id, scope_id)
        del_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for d in deliveries:
            del_groups[(d["ad_id"], d["scope_id"])].append(d)

        # Group funnel reports and segments by delivery_id for quick reference
        all_outcomes_by_did: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for (did, _), rep in outcome_reports.items():
            all_outcomes_by_did[did].append(rep)

        segments_by_did: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for seg in video_segments:
            segments_by_did[seg["delivery_id"]].append(seg)

        q_lower = request["question"].lower()
        is_reservation_alt = (
            "full-budget alternatives" in q_lower
            or "project whole qualifying outcomes" in q_lower
        )
        q_ad_contribs = _parse_question_ad_contributions(request["question"])

        candidates: list[dict[str, Any]] = []
        for (ad_id, scope_id), dlist in sorted(del_groups.items(), key=lambda x: (x[0][1], x[0][0])):
            scope = scope_map[scope_id]
            total_spend = round(sum(float(d["spend_usd"]) for d in dlist), 2)
            total_impressions = sum(int(d["impressions"]) for d in dlist)
            total_clicks = sum(int(d["clicks"]) for d in dlist)
            dids = [d["delivery_id"] for d in dlist]

            # Aggregate qualifying outcome for success_event
            matched_outcomes: list[dict[str, Any]] = []
            out_pending = False
            out_missing = False
            total_outcomes = 0
            for did in dids:
                rep = outcome_reports.get((did, success_event))
                if not rep:
                    out_missing = True
                elif rep["status"] == "pending":
                    out_pending = True
                    matched_outcomes.append(rep)
                else:
                    total_outcomes += int(rep["effective_count"])
                    matched_outcomes.append(rep)

            if out_pending:
                outcomes_status = "pending"
                qualifying_outcomes: Optional[int] = None
            elif out_missing or not matched_outcomes:
                outcomes_status = "unavailable"
                qualifying_outcomes = None
            else:
                outcomes_status = "confirmed"
                qualifying_outcomes = total_outcomes

            # Aggregate secondary metric
            matched_secs: list[dict[str, Any]] = []
            sec_pending = False
            sec_missing = False
            sec_num = 0
            sec_den = 0
            for did in dids:
                rep = secondary_reports.get((did, sec_metric))
                if not rep:
                    sec_missing = True
                elif rep["status"] == "pending":
                    sec_pending = True
                    matched_secs.append(rep)
                elif rep["status"] == "unavailable":
                    sec_missing = True
                    matched_secs.append(rep)
                else:
                    sec_num += int(rep["numerator"])
                    sec_den += int(rep["denominator"])
                    matched_secs.append(rep)

            if sec_pending:
                sec_status = "pending"
                sec_val = None
                sec_meets = None
            elif sec_missing or not matched_secs or sec_den == 0:
                sec_status = "unavailable"
                sec_val = None
                sec_meets = None
            else:
                sec_status = "confirmed"
                exact_pct = (sec_num / sec_den) * 100.0
                sec_val = round(exact_pct, 2)
                sec_meets = check_secondary_limit(exact_pct, sec_op, sec_limit)

            # Lookup active ad_limit before primary metric calc (needed for signed finance terms)
            limit_rec = active_limits.get((scope_id, ad_id))

            # Compute primary metric deterministically
            net_value_per_dollar: Optional[float] = None
            projected_qualifying_outcomes: Optional[int] = None
            contribution_per_order_usd: Optional[float] = None
            reservation_price_usd: Optional[float] = None
            outcomes_per_dollar: Optional[float] = (
                round(qualifying_outcomes / total_spend, 6)
                if (qualifying_outcomes is not None and total_spend > 0)
                else None
            )
            if objective == "cost_per_outcome":
                unit = "USD"
                if outcomes_status == "pending":
                    pri_status, pri_val = "pending", None
                elif outcomes_status != "confirmed" or qualifying_outcomes is None or qualifying_outcomes <= 0:
                    pri_status, pri_val = "unavailable", None
                else:
                    pri_status = "confirmed"
                    pri_val = round(total_spend / qualifying_outcomes, 2)
            elif objective == "max_confirmed_outcomes":
                unit = "count"
                if outcomes_status == "pending":
                    pri_status, pri_val = "pending", None
                elif outcomes_status != "confirmed" or qualifying_outcomes is None:
                    pri_status, pri_val = "unavailable", None
                else:
                    pri_status = "confirmed"
                    pri_val = float(qualifying_outcomes)
            elif objective == "net_value":
                unit = "USD"
                limit_contrib = _parse_limit_contribution(
                    limit_rec.get("reason") if limit_rec else None
                )
                if outcomes_status == "pending":
                    pri_status, pri_val = "pending", None
                elif outcomes_status != "confirmed" or qualifying_outcomes is None:
                    pri_status, pri_val = "unavailable", None
                elif outcome_val is not None:
                    pri_status = "confirmed"
                    unit_margin = float(outcome_val) - float(incentive_cost)
                    pri_val = round(qualifying_outcomes * unit_margin - total_spend, 2)
                    if total_spend > 0:
                        net_value_per_dollar = round(pri_val / total_spend, 4)
                elif is_reservation_alt and limit_contrib is not None:
                    res_price = (
                        float(limit_rec["max_spend_usd"])
                        if (limit_rec and limit_rec.get("max_spend_usd") is not None)
                        else float(request["budget_usd"])
                    )
                    proj_outcomes = (
                        math.floor(res_price * (qualifying_outcomes / total_spend))
                        if total_spend > 0
                        else 0
                    )
                    pri_status = "projected"
                    pri_val = round(
                        proj_outcomes * (limit_contrib - float(incentive_cost)) - res_price,
                        2,
                    )
                    projected_qualifying_outcomes = proj_outcomes
                    contribution_per_order_usd = limit_contrib
                    reservation_price_usd = res_price
                    if res_price > 0:
                        net_value_per_dollar = round(pri_val / res_price, 4)
                elif ad_id in q_ad_contribs:
                    pri_status = "confirmed"
                    unit_margin = q_ad_contribs[ad_id] - float(incentive_cost)
                    pri_val = round(qualifying_outcomes * unit_margin - total_spend, 2)
                    if total_spend > 0:
                        net_value_per_dollar = round(pri_val / total_spend, 4)
                else:
                    pri_status, pri_val = "unavailable", None
            else:
                unit = "USD"
                pri_status, pri_val = "unavailable", None

            # Effective spend cap: min of eligible scope cap and active ad limit cap
            if scope.get("eligible") != 1:
                effective_cap: Optional[float] = 0.0
            else:
                caps = [
                    float(c)
                    for c in (
                        scope.get("max_spend_usd"),
                        limit_rec.get("max_spend_usd") if limit_rec else None,
                    )
                    if c is not None
                ]
                effective_cap = round(min(caps), 2) if caps else None

            cand_segments: list[dict[str, Any]] = []
            for did in dids:
                cand_segments.extend(segments_by_did.get(did, []))

            cand_funnel: list[dict[str, Any]] = []
            for did in dids:
                for rep in all_outcomes_by_did.get(did, []):
                    if rep["stage"] == "funnel":
                        cand_funnel.append(rep)

            candidates.append(
                {
                    "ad_id": ad_id,
                    "scope_id": scope_id,
                    "eligible_scope": scope.get("eligible") == 1,
                    "scope_region": scope.get("region"),
                    "scope_country": scope.get("country"),
                    "scope_audience": scope.get("audience"),
                    "scope_platform": scope.get("platform"),
                    "scope_channel": scope.get("channel"),
                    "scope_language": scope.get("language"),
                    "scope_max_spend_usd": scope.get("max_spend_usd"),
                    "ad_limit": limit_rec,
                    "effective_cap_usd": effective_cap,
                    "delivery_ids": dids,
                    "delivery_dates": [d["delivery_date"] for d in dlist],
                    "spend_usd": total_spend,
                    "impressions": total_impressions,
                    "clicks": total_clicks,
                    "qualifying_outcomes": qualifying_outcomes,
                    "outcomes_status": outcomes_status,
                    "outcomes_per_dollar": outcomes_per_dollar,
                    "net_value_per_dollar": net_value_per_dollar,
                    "projected_qualifying_outcomes": projected_qualifying_outcomes,
                    "contribution_per_order_usd": contribution_per_order_usd,
                    "reservation_price_usd": reservation_price_usd,
                    "outcome_reports": matched_outcomes,
                    "funnel_reports": cand_funnel,
                    "secondary_reports": matched_secs,
                    "video_segments": cand_segments,
                    "ad_copy": dlist[0].get("ad_copy"),
                    "cta": dlist[0].get("cta"),
                    "media_path": dlist[0].get("media_path", ""),
                    "primary": {
                        "name": objective,
                        "value": pri_val,
                        "unit": unit,
                        "status": pri_status,
                    },
                    "secondary": {
                        "name": sec_metric,
                        "value": sec_val,
                        "unit": "percent",
                        "status": sec_status,
                        "operator": sec_op,
                        "limit": sec_limit,
                        "meets_limit": sec_meets,
                        "numerator": sec_num if sec_status == "confirmed" else None,
                        "denominator": sec_den if sec_status == "confirmed" else None,
                    },
                }
            )

        baseline_allocs, baseline_unalloc = self._compute_baseline_allocations(
            request=request,
            scopes=scopes,
            candidates=candidates,
            is_reservation_alt=is_reservation_alt,
        )

        # Build set of all valid source_ids retrieved by as_of for traceability & validation
        valid_sources: dict[str, dict[str, Any]] = {
            case_id: {"type": "request", "reported_on": as_of},
        }
        for s in scopes:
            valid_sources[s["scope_id"]] = {"type": "scope", "reported_on": as_of}
        for d in deliveries:
            valid_sources[d["delivery_id"]] = {"type": "delivery", "reported_on": d["delivery_date"]}
        for rep in outcome_reports.values():
            valid_sources[rep["report_id"]] = {"type": "outcome_report", "reported_on": rep["reported_on"]}
        for rep in secondary_reports.values():
            valid_sources[rep["report_id"]] = {"type": "secondary_report", "reported_on": rep["reported_on"]}
        for lim in active_limits.values():
            valid_sources[lim["limit_id"]] = {"type": "ad_limit", "reported_on": lim["reported_on"]}
        for lim in upcoming_limits:
            valid_sources[lim["limit_id"]] = {"type": "ad_limit_upcoming", "reported_on": lim["reported_on"]}
        for ab in ab_tests:
            valid_sources[ab["comparison_id"]] = {"type": "ab_test", "reported_on": ab["reported_on"]}
        for seg in video_segments:
            valid_sources[seg["segment_report_id"]] = {"type": "video_segment", "reported_on": seg["reported_on"]}
        for ad in campaign_ads:
            valid_sources[ad["ad_id"]] = {"type": "ad", "reported_on": as_of}
        for peer in peer_benchmarks:
            for d in peer.get("deliveries", []):
                valid_sources[d["delivery_id"]] = {"type": "peer_delivery", "reported_on": d["delivery_date"]}
                for rep in d.get("outcome_reports", []):
                    valid_sources[rep["report_id"]] = {"type": "peer_outcome_report", "reported_on": rep["reported_on"]}
                for rep in d.get("secondary_reports", []):
                    valid_sources[rep["report_id"]] = {"type": "peer_secondary_report", "reported_on": rep["reported_on"]}
                for seg in d.get("video_segments", []):
                    valid_sources[seg["segment_report_id"]] = {"type": "peer_video_segment", "reported_on": seg["reported_on"]}

        return {
            "request": request,
            "campaign_brief": brief,
            "scopes": scopes,
            "campaign_ads": campaign_ads,
            "candidates": candidates,
            "ab_tests": ab_tests,
            "video_segments": video_segments,
            "upcoming_ad_limits": upcoming_limits,
            "peer_benchmarks": peer_benchmarks,
            "baseline_allocations": baseline_allocs,
            "baseline_unallocated_budget_usd": baseline_unalloc,
            "valid_sources": valid_sources,
        }

    def _compute_baseline_allocations(
        self,
        request: dict[str, Any],
        scopes: list[dict[str, Any]],
        candidates: list[dict[str, Any]],
        is_reservation_alt: bool = False,
    ) -> tuple[list[dict[str, Any]], float]:
        """Greedy baseline allocator respecting eligibility, secondary limit, and caps."""
        budget_usd = float(request["budget_usd"])
        objective = request["objective"]
        scope_map = {s["scope_id"]: s for s in scopes}

        # Filter to actionable candidates: eligible scope, positive cap, confirmed passing secondary & primary
        eligible_cands: list[dict[str, Any]] = []
        for c in candidates:
            if not c["eligible_scope"]:
                continue
            cap = c["effective_cap_usd"]
            if cap is not None and cap <= 0:
                continue
            if c["secondary"]["status"] != "confirmed" or c["secondary"]["meets_limit"] is not True:
                continue
            pri_ok = c["primary"]["status"] == "confirmed" or (
                objective == "net_value" and c["primary"]["status"] == "projected"
            )
            if not pri_ok or c["primary"]["value"] is None:
                continue
            if objective == "net_value" and float(c["primary"]["value"]) <= 0:
                continue
            eligible_cands.append(c)

        if is_reservation_alt and objective == "net_value":
            if not eligible_cands:
                return [], round(budget_usd, 2)
            best = max(
                eligible_cands,
                key=lambda c: (float(c["primary"]["value"]), -float(c["spend_usd"]), c["scope_id"], c["ad_id"]),
            )
            res_price = best.get("reservation_price_usd") or budget_usd
            cap = best["effective_cap_usd"] if best["effective_cap_usd"] is not None else budget_usd
            alloc_amt = round(min(budget_usd, float(cap), float(res_price)), 2)
            if alloc_amt <= 0:
                return [], round(budget_usd, 2)
            return (
                [{"ad_variant_id": best["ad_id"], "scope": {"scope_id": best["scope_id"]}, "allocation_usd": alloc_amt}],
                round(max(0.0, budget_usd - alloc_amt), 2),
            )

        # Rank all actionable (ad_id, scope_id) candidates globally so remaining scope cap
        # automatically spills over to the next-best passing variant when an ad_limit caps the top ad.
        scored_cands: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        for c in eligible_cands:
            if objective == "cost_per_outcome":
                score = (float(c["primary"]["value"]), -float(c["qualifying_outcomes"] or 0), c["scope_id"], c["ad_id"])
            elif objective == "net_value":
                score = (-float(c["net_value_per_dollar"] or 0.0), -float(c["primary"]["value"]), c["scope_id"], c["ad_id"])
            else:  # max_confirmed_outcomes
                score = (-float(c["primary"]["value"]), -float(c["outcomes_per_dollar"] or 0.0), c["scope_id"], c["ad_id"])
            scored_cands.append((score, c))

        ranked_cands = [pair[1] for pair in sorted(scored_cands, key=lambda x: x[0])]

        remaining_budget = budget_usd
        scope_remaining = {
            sid: (float(s["max_spend_usd"]) if s.get("max_spend_usd") is not None else budget_usd)
            for sid, s in scope_map.items()
        }
        allocs: list[dict[str, Any]] = []

        for c in ranked_cands:
            if remaining_budget <= 1e-9:
                break
            sid = c["scope_id"]
            cap = c["effective_cap_usd"]
            if cap is None:
                cap = scope_remaining.get(sid, remaining_budget)
            alloc_amt = round(min(remaining_budget, float(cap), scope_remaining.get(sid, remaining_budget)), 2)
            if alloc_amt <= 0:
                continue
            allocs.append(
                {
                    "ad_variant_id": c["ad_id"],
                    "scope": {"scope_id": sid},
                    "allocation_usd": alloc_amt,
                }
            )
            remaining_budget = round(remaining_budget - alloc_amt, 2)
            scope_remaining[sid] = round(scope_remaining[sid] - alloc_amt, 2)

        return allocs, round(max(0.0, remaining_budget), 2)


def build_deterministic_case_plan(evidence: dict[str, Any]) -> CasePlan:
    """Build a guardrail-verified deterministic CasePlan without LLM calls (for dry-run/fallback)."""
    req = evidence["request"]
    case_id = req["case_id"]
    budget_usd = float(req["budget_usd"])

    allocations = [
        AllocationItem(
            ad_variant_id=a["ad_variant_id"],
            scope=ScopeRef(scope_id=a["scope"]["scope_id"]),
            allocation_usd=a["allocation_usd"],
        )
        for a in evidence["baseline_allocations"]
    ]

    decision_metrics: list[DecisionMetricItem] = []
    evidence_refs: list[EvidenceRefItem] = [
        EvidenceRefItem(
            source_id=case_id,
            detail=(
                f"Objective {req['objective']} for {req['success_event']}; "
                f"budget ${budget_usd:g}, cutoff {req['as_of']}, "
                f"secondary {req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']}%."
            ),
        )
    ]

    seen_scopes: set[str] = set()
    for c in evidence["candidates"]:
        pri = c["primary"]
        sec = c["secondary"]
        decision_metrics.append(
            DecisionMetricItem(
                ad_variant_id=c["ad_id"],
                scope=ScopeRef(scope_id=c["scope_id"]),
                spend_usd=c["spend_usd"],
                qualifying_outcomes=c["qualifying_outcomes"],
                primary=PrimaryMetric(
                    name=pri["name"],
                    value=pri["value"],
                    unit=pri["unit"],
                    status=pri["status"],
                ),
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

        sid = c["scope_id"]
        if sid not in seen_scopes:
            seen_scopes.add(sid)
            cap_txt = f"${c['scope_max_spend_usd']:g}" if c["scope_max_spend_usd"] is not None else "no scope cap"
            elig_txt = "Eligible" if c["eligible_scope"] else "Ineligible"
            evidence_refs.append(
                EvidenceRefItem(
                    source_id=sid,
                    detail=f"{elig_txt} placement in {c['scope_region'] or c['scope_country']} ({cap_txt}).",
                )
            )
        for did, dt in zip(c["delivery_ids"], c["delivery_dates"]):
            evidence_refs.append(
                EvidenceRefItem(
                    source_id=did,
                    detail=f"{c['ad_id']} ran in {c['scope_region'] or c['scope_country']} on {dt}, spend ${c['spend_usd']:g}.",
                )
            )
        for rep in c["outcome_reports"]:
            if rep["status"] == "pending":
                detail = f"Qualifying outcome {rep['event']} pending (settles {rep['settles_on']})."
            else:
                detail = f"{c['ad_id']} produced {rep['effective_count']} {rep['event']}."
            evidence_refs.append(EvidenceRefItem(source_id=rep["report_id"], detail=detail))
        for rep in c["secondary_reports"]:
            if rep["status"] == "pending":
                detail = f"{rep['metric']} pending (settles {rep['settles_on']})."
            else:
                detail = (
                    f"{rep['metric']} was {rep['numerator']} of {rep['denominator']} "
                    f"({rep['value_pct']}%) over {rep['window_days']} days."
                )
            evidence_refs.append(EvidenceRefItem(source_id=rep["report_id"], detail=detail))
        if c["ad_limit"] is not None:
            lim = c["ad_limit"]
            evidence_refs.append(
                EvidenceRefItem(
                    source_id=lim["limit_id"],
                    detail=f"{c['ad_id']} cap ${lim['max_spend_usd']:g} in {sid}: {lim['reason']}",
                )
            )

    comparisons: list[ComparisonItem] = []
    for ab in evidence.get("ab_tests", []):
        arm_ids = [a["arm_id"] for a in ab["arms"]]
        summaries = []
        for a in ab["arms"]:
            cpo_txt = f"${a['cost_per_outcome_usd']:g}/outcome" if a["cost_per_outcome_usd"] is not None else "pending/N/A"
            sec_txt = (
                f"{a['secondary_value_pct']}% ({'pass' if a['secondary_meets_limit'] else 'fail'})"
                if a["secondary_value_pct"] is not None
                else a["secondary_status"]
            )
            summaries.append(f"{a['arm_id']} ({','.join(a['ad_ids'])}): {cpo_txt}, secondary {sec_txt}")
        comparisons.append(
            ComparisonItem(
                status="analyzed",
                comparison_id=ab["comparison_id"],
                arms=arm_ids,
                varied=[ab["arms"][0]["changed_element"]],
                held_fixed=[ab["arms"][0]["held_fixed"]],
                finding="; ".join(summaries),
            )
        )
        evidence_refs.append(
            EvidenceRefItem(
                source_id=ab["comparison_id"],
                detail=f"Completed A/B test across arms {', '.join(arm_ids)} reported {ab['reported_on']}.",
            )
        )

    if allocations:
        alloc_desc = ", ".join(
            f"{a.ad_variant_id} in {a.scope.scope_id} (${a.allocation_usd:g})" for a in allocations
        )
        rationale = (
            f"Allocated ${sum(a.allocation_usd for a in allocations):g} to {alloc_desc} "
            f"based on confirmed metrics meeting {req['secondary_metric']} {req['secondary_operator']} "
            f"{req['secondary_limit_pct']}% by {req['as_of']}, leaving "
            f"${evidence['baseline_unallocated_budget_usd']:g} unallocated."
        )
    else:
        rationale = (
            f"Leave all ${budget_usd:g} unallocated: no eligible placement has confirmed results "
            f"satisfying {req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']}% "
            f"with positive spend cap as of {req['as_of']}."
        )

    raw_plan = CasePlan(
        case_id=case_id,
        allocations_json=allocations,
        unallocated_budget_usd=evidence["baseline_unallocated_budget_usd"],
        decision_metrics_json=decision_metrics,
        creative_recommendations_json=[],
        comparisons_json=comparisons,
        evidence_refs_json=evidence_refs,
        rationale=rationale,
    )
    sanitized, _ = validate_and_enforce_guardrails(raw_plan, evidence)
    return sanitized
