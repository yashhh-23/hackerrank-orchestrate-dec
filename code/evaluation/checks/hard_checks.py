"""Independent raw-DB loader and deterministic hard checks (zero imports from agent/)."""

from __future__ import annotations

import contextlib
import json
import math
import sqlite3
from datetime import date, timedelta
from pathlib import Path
from typing import Any

_ALLOWED_TABLES = frozenset(
    {
        "ads",
        "case_scopes",
        "ad_limits",
        "delivery_report",
        "outcome_reports",
        "secondary_reports",
        "ab_tests",
        "video_segment_metrics",
    }
)

EXPECTED_HEADER = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

_PROVISIONAL_MARKERS = (
    "partial",
    "provisional",
    "only the first",
    "preliminary",
    "placeholder",
    "operational dashboard",
    "rolling 14-day",
    "pending model checks",
    "may appear more than once",
)


def _is_provisional_def(defn: str | None) -> bool:
    low = (defn or "").lower()
    if "signed review" in low or "final unique qualifying" in low or "reconciled unique qualifying" in low:
        return False
    return any(m in low for m in _PROVISIONAL_MARKERS)


def _group_by(rows: list[dict[str, Any]], key: str) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row[key], []).append(row)
    return grouped


def _parse_finite_float(raw: Any) -> float:
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError("non-finite")
    return val


def _extract_scope_id(obj: dict[str, Any]) -> str | None:
    scope = obj.get("scope")
    return scope.get("scope_id") if isinstance(scope, dict) else None


def _pool_gt_primary(
    obj: str,
    out_statuses: set[str],
    c_spend: float,
    c_outcomes: int,
    ov: float | None,
    ic: float | None,
) -> dict[str, Any]:
    if "pending" in out_statuses:
        return {"value": None, "status": "pending"}
    if "partial_window" in out_statuses:
        return {"value": None, "status": "partial_window"}
    if "confirmed" not in out_statuses:
        return {"value": None, "status": "unavailable"}
    if obj == "cost_per_outcome":
        return (
            {"value": round(c_spend / c_outcomes, 2), "status": "confirmed"}
            if c_outcomes > 0
            else {"value": None, "status": "unavailable"}
        )
    if obj == "max_confirmed_outcomes":
        return {"value": c_outcomes, "status": "confirmed"}
    return {"value": round(c_outcomes * ((ov or 0.0) - (ic or 0.0)) - c_spend, 2), "status": "confirmed"}


def _pool_gt_secondary(
    sec_statuses: set[str],
    s_num: int,
    s_den: int,
    sec_op: str,
    sec_lim: float,
) -> dict[str, Any]:
    if "pending" in sec_statuses:
        return {"value": None, "status": "pending", "meets_limit": None}
    if "confirmed" not in sec_statuses or s_den <= 0:
        return {"value": None, "status": "unavailable", "meets_limit": None}
    s_val = round(100.0 * s_num / s_den, 2)
    meets = (s_val <= sec_lim + 1e-9) if sec_op == "<=" else (s_val >= sec_lim - 1e-9)
    return {"value": s_val, "status": "confirmed", "meets_limit": meets}


class RawGroundTruth:
    """Independent ground-truth evidence builder directly from dataset/ SQLite & CSVs."""

    def __init__(self, dataset_dir: str | Path) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.ads = {r["ad_id"]: r for r in self._q("ads.sqlite", "ads")}
        self.scopes = {r["scope_id"]: r for r in self._q("case_scopes.sqlite", "case_scopes")}
        self.scopes_by_case = _group_by([s for s in self.scopes.values() if s["case_id"]], "case_id")

        self.ad_limits = self._q("ad_limits.sqlite", "ad_limits")
        self.deliveries = {r["delivery_id"]: r for r in self._q("delivery_report.sqlite", "delivery_report")}
        self.deliveries_by_scope = _group_by(list(self.deliveries.values()), "scope_id")

        self.outcome_reports = self._q("outcome_reports.sqlite", "outcome_reports")
        self.outcomes_by_id = {r["report_id"]: r for r in self.outcome_reports}
        self.outcomes_by_del = _group_by(self.outcome_reports, "delivery_id")

        self.secondary_reports = self._q("secondary_reports.sqlite", "secondary_reports")
        self.secondaries_by_id = {r["report_id"]: r for r in self.secondary_reports}
        self.secondaries_by_del = _group_by(self.secondary_reports, "delivery_id")

        self.ab_tests = self._q("ab_tests.sqlite", "ab_tests")
        self.ab_by_id = _group_by(self.ab_tests, "comparison_id")

        self.video_segments = self._q("video_segment_metrics.sqlite", "video_segment_metrics")
        self.vid_by_id = {r["segment_report_id"]: r for r in self.video_segments}
        self.limits_by_id = {r["limit_id"]: r for r in self.ad_limits}

    def _q(self, db_name: str, table: str) -> list[dict[str, Any]]:
        if table not in _ALLOWED_TABLES:
            raise ValueError(f"Disallowed SQLite table: {table!r}")
        db_path = (self.dataset_dir / db_name).resolve()
        uri = f"{db_path.as_uri()}?mode=ro"
        with contextlib.closing(sqlite3.connect(uri, uri=True)) as con:
            con.row_factory = sqlite3.Row
            return [dict(r) for r in con.execute(f"SELECT * FROM {table}")]

    def active_ad_limits(self, case_id: str, as_of: str) -> dict[tuple[str, str], dict[str, Any]]:
        scope_ids = {s["scope_id"] for s in self.scopes_by_case.get(case_id, [])}
        best: dict[tuple[str, str], dict[str, Any]] = {}
        for row in self.ad_limits:
            if row["scope_id"] not in scope_ids:
                continue
            if row["reported_on"] <= as_of and row["effective_on"] <= as_of:
                key = (row["scope_id"], row["ad_id"])
                prev = best.get(key)
                if prev is None or (row["reported_on"], row["effective_on"], row["limit_id"]) > (
                    prev["reported_on"],
                    prev["effective_on"],
                    prev["limit_id"],
                ):
                    best[key] = row
        return best

    def placement_metrics(self, req: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
        as_of = req["as_of"]
        case_id = req["case_id"]
        obj = req["objective"]
        event = req["success_event"]
        sec_metric = req["secondary_metric"]
        sec_op = req["secondary_operator"]
        sec_lim = float(req["secondary_limit_pct"])
        ov = float(req["outcome_value_usd"]) if req.get("outcome_value_usd") else None
        ic = float(req["incentive_cost_usd"]) if req.get("incentive_cost_usd") else None

        grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for s in self.scopes_by_case.get(case_id, []):
            for d in self.deliveries_by_scope.get(s["scope_id"], []):
                if d["delivery_date"] <= as_of:
                    grouped.setdefault((d["ad_id"], s["scope_id"]), []).append(d)

        out: dict[tuple[str, str], dict[str, Any]] = {}
        for (ad_id, sid), dels in grouped.items():
            c_spend = 0.0
            c_outcomes = 0
            out_statuses = set()
            s_num = 0
            s_den = 0
            sec_statuses = set()

            for d in dels:
                # Latest authoritative outcome snapshot for success_event
                cand_out = [
                    r
                    for r in self.outcomes_by_del.get(d["delivery_id"], [])
                    if r["reported_on"] <= as_of and r["event"] == event
                ]
                latest_out = (
                    max(
                        cand_out,
                        key=lambda r: (
                            0 if _is_provisional_def(r.get("measurement_definition")) else 1,
                            str(r.get("reported_on") or ""),
                            str(r.get("report_id") or ""),
                        ),
                    )
                    if cand_out
                    else None
                )
                if latest_out is None:
                    out_statuses.add("unavailable")
                elif latest_out["count"] is None or (latest_out["settles_on"] and latest_out["settles_on"] > as_of):
                    out_statuses.add("pending")
                elif _is_provisional_def(latest_out.get("measurement_definition")):
                    out_statuses.add("partial_window")
                else:
                    out_statuses.add("confirmed")
                    c_spend += float(d["spend_usd"])
                    c_outcomes += int(latest_out["count"])

                # Latest secondary snapshot
                cand_sec = [
                    r
                    for r in self.secondaries_by_del.get(d["delivery_id"], [])
                    if r["reported_on"] <= as_of and r["metric"] == sec_metric
                ]
                latest_sec = max(cand_sec, key=lambda r: (r["reported_on"], r["report_id"])) if cand_sec else None
                if latest_sec is None or latest_sec["denominator"] is None or latest_sec["denominator"] == 0:
                    sec_statuses.add("unavailable")
                elif latest_sec["numerator"] is None or (latest_sec["settles_on"] and latest_sec["settles_on"] > as_of):
                    sec_statuses.add("pending")
                else:
                    sec_statuses.add("confirmed")
                    s_num += int(latest_sec["numerator"])
                    s_den += int(latest_sec["denominator"])

            out[(ad_id, sid)] = {
                "primary": _pool_gt_primary(obj, out_statuses, c_spend, c_outcomes, ov, ic),
                "secondary": _pool_gt_secondary(sec_statuses, s_num, s_den, sec_op, sec_lim),
            }
        return out

    def source_exists_at_as_of(self, source_id: str, case_id: str, as_of: str) -> tuple[bool, str]:
        if source_id == case_id:
            return True, "ok"
        if source_id in self.scopes:
            return True, "ok"
        if source_id in self.ads:
            return True, "ok"
        if source_id in self.deliveries:
            d = self.deliveries[source_id]
            return (d["delivery_date"] <= as_of, f"delivery_date {d['delivery_date']} > as_of {as_of}")
        if source_id in self.outcomes_by_id:
            r = self.outcomes_by_id[source_id]
            return (r["reported_on"] <= as_of, f"outcome reported_on {r['reported_on']} > as_of {as_of}")
        if source_id in self.secondaries_by_id:
            r = self.secondaries_by_id[source_id]
            return (r["reported_on"] <= as_of, f"secondary reported_on {r['reported_on']} > as_of {as_of}")
        if source_id in self.ab_by_id:
            rows = self.ab_by_id[source_id]
            ok = all(r["reported_on"] <= as_of for r in rows)
            return (ok, f"ab_test reported_on > as_of {as_of}")
        if source_id in self.vid_by_id:
            r = self.vid_by_id[source_id]
            return (r["reported_on"] <= as_of, f"video_segment reported_on {r['reported_on']} > as_of {as_of}")
        if source_id in self.limits_by_id:
            r = self.limits_by_id[source_id]
            ok = r["reported_on"] <= as_of and r["effective_on"] <= as_of
            return (ok, f"ad_limit reported_on/effective_on > as_of {as_of}")
        return False, f"unknown source_id {source_id!r}"


def _parse_output_row(row: dict[str, Any], errors: list[str]) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    for col in EXPECTED_HEADER[1:]:
        raw_val = row.get(col)
        if col.endswith("_json"):
            try:
                val = json.loads(raw_val or "")
                if not isinstance(val, list):
                    errors.append(f"{col} is not a JSON array")
                    val = []
                parsed[col] = val
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                errors.append(f"{col} invalid JSON: {exc}")
                parsed[col] = []
        elif col == "unallocated_budget_usd":
            try:
                parsed[col] = _parse_finite_float(raw_val)
            except (TypeError, ValueError):
                errors.append(f"unallocated_budget_usd invalid float: {raw_val!r}")
                parsed[col] = -1.0
        else:
            parsed[col] = raw_val or ""
            if not str(parsed[col]).strip():
                errors.append("rationale is empty")
    return parsed


def _check_allocations_and_budget(
    gt: RawGroundTruth,
    req: dict[str, Any],
    parsed: dict[str, Any],
    gt_metrics: dict[tuple[str, str], dict[str, Any]],
    errors: list[str],
) -> None:
    cid = req["case_id"]
    as_of = req["as_of"]
    budget = float(req["budget_usd"])
    scopes_map = {s["scope_id"]: s for s in gt.scopes_by_case.get(cid, [])}
    limits_map = gt.active_ad_limits(cid, as_of)
    scope_totals: dict[str, float] = {}
    alloc_sum = 0.0

    for idx, a in enumerate(parsed["allocations_json"]):
        if not isinstance(a, dict):
            errors.append(f"allocations_json[{idx}] not object")
            continue
        aid = a.get("ad_variant_id")
        sid = _extract_scope_id(a)
        raw_amt = a.get("allocation_usd")
        try:
            amt = _parse_finite_float(raw_amt)
        except (TypeError, ValueError):
            errors.append(f"allocations_json[{idx}] invalid allocation_usd: {raw_amt!r}")
            continue
        if amt < 0:
            errors.append(f"negative allocation {amt}")
        ad = gt.ads.get(aid)
        if not ad or ad["campaign_id"] != req["campaign_id"] or ad["ad_source"] != "campaign":
            errors.append(f"ineligible or peer ad {aid}")
        sc = scopes_map.get(sid) if sid else None
        if not sc or sc["eligible"] != 1:
            errors.append(f"ineligible scope {sid}")
        lim = limits_map.get((sid, aid)) if sid and aid else None
        if lim:
            if lim["max_spend_usd"] is not None and amt > float(lim["max_spend_usd"]) + 1e-6:
                errors.append(f"ad_limit exceeded ({aid},{sid}): {amt} > {lim['max_spend_usd']}")
            if lim["remaining_capacity"] == 0 and amt > 1e-6:
                errors.append(f"remaining_capacity=0 violated ({aid},{sid})")
        # Enforce secondary limit check on ALL funded placements even if omitted from decision_metrics_json
        if amt > 0 and (aid, sid) in gt_metrics and gt_metrics[(aid, sid)]["secondary"]["meets_limit"] is False:
            errors.append(f"funded ({aid},{sid}) despite secondary limit failure")
        if sid:
            scope_totals[sid] = scope_totals.get(sid, 0.0) + amt
        alloc_sum += amt

    for sid, stot in scope_totals.items():
        sc = scopes_map.get(sid)
        if sc and sc["max_spend_usd"] is not None and stot > float(sc["max_spend_usd"]) + 1e-6:
            errors.append(f"scope cap exceeded {sid}: {stot} > {sc['max_spend_usd']}")

    if (
        not math.isfinite(parsed["unallocated_budget_usd"])
        or parsed["unallocated_budget_usd"] < -1e-6
        or abs((alloc_sum + parsed["unallocated_budget_usd"]) - budget) > 0.02
    ):
        errors.append(f"budget mismatch: {alloc_sum} + {parsed['unallocated_budget_usd']} != {budget}")


def _check_gt_metric_side(
    aid: Any,
    sid: Any,
    label: str,
    got: dict[str, Any],
    expected: dict[str, Any],
    *,
    check_value: bool,
    errors: list[str],
) -> None:
    if got.get("status") != expected["status"]:
        errors.append(f"metric {label} status mismatch ({aid},{sid}): {got.get('status')} != {expected['status']}")
    if check_value and expected["value"] is not None:
        if got.get("value") is None:
            errors.append(f"metric {label} value missing ({aid},{sid}): None != {expected['value']}")
            return
        try:
            val = _parse_finite_float(got["value"])
            if abs(val - float(expected["value"])) > 0.05:
                errors.append(f"metric {label} value mismatch ({aid},{sid}): {got['value']} != {expected['value']}")
        except (TypeError, ValueError):
            errors.append(f"metric {label} non-numeric ({aid},{sid}): {got['value']!r}")


def _check_decision_metrics(
    dm_list: list[Any],
    gt_metrics: dict[tuple[str, str], dict[str, Any]],
    objective: str,
    errors: list[str],
) -> None:
    for dm in dm_list:
        if not isinstance(dm, dict):
            continue
        aid = dm.get("ad_variant_id")
        sid = _extract_scope_id(dm)
        if not isinstance(aid, str) or not isinstance(sid, str) or (aid, sid) not in gt_metrics:
            continue
        exp = gt_metrics[(aid, sid)]
        p = dm.get("primary") if isinstance(dm.get("primary"), dict) else {}
        s = dm.get("secondary") if isinstance(dm.get("secondary"), dict) else {}
        _check_gt_metric_side(aid, sid, "primary", p, exp["primary"], check_value=objective != "net_value", errors=errors)
        _check_gt_metric_side(aid, sid, "secondary", s, exp["secondary"], check_value=True, errors=errors)
        if s.get("meets_limit") != exp["secondary"]["meets_limit"]:
            errors.append(f"meets_limit mismatch ({aid},{sid}): {s.get('meets_limit')} != {exp['secondary']['meets_limit']}")


def _check_proposed_comparisons(
    comparisons: list[Any],
    unallocated: float,
    as_of: str,
    errors: list[str],
) -> None:
    for comp in comparisons:
        if not (isinstance(comp, dict) and comp.get("status") == "proposed"):
            continue
        if "estimated_cost_usd" in comp and "available_for_test_usd" in comp:
            try:
                est = _parse_finite_float(comp["estimated_cost_usd"])
                avail = _parse_finite_float(comp["available_for_test_usd"])
                if abs(avail - unallocated) > 0.02:
                    errors.append("proposed test available_for_test_usd != unallocated_budget_usd")
                if "fits_budget" in comp and bool(comp["fits_budget"]) != (est <= avail + 1e-6):
                    errors.append("proposed test fits_budget arithmetic error")
            except (TypeError, ValueError):
                errors.append("proposed test non-numeric cost/availability")
        if "total_days_required" in comp and "fits_deadline" in comp and comp.get("test_deadline"):
            try:
                settled = date.fromisoformat(as_of) + timedelta(days=int(comp["total_days_required"]))
                deadline_dt = date.fromisoformat(str(comp["test_deadline"]))
                if bool(comp["fits_deadline"]) != (settled <= deadline_dt):
                    errors.append("proposed test fits_deadline arithmetic error")
            except (TypeError, ValueError):
                errors.append("proposed test invalid total_days_required or test_deadline")


def run_hard_checks_on_case(
    gt: RawGroundTruth,
    req: dict[str, Any],
    row: dict[str, Any],
) -> dict[str, Any]:
    """Run all deterministic hard checks on one output.csv row."""
    errors: list[str] = []
    cid = req["case_id"]
    as_of = req["as_of"]

    parsed = _parse_output_row(row, errors)
    gt_metrics = gt.placement_metrics(req)
    _check_allocations_and_budget(gt, req, parsed, gt_metrics, errors)
    _check_decision_metrics(parsed["decision_metrics_json"], gt_metrics, req["objective"], errors)

    for ref in parsed["evidence_refs_json"]:
        if isinstance(ref, dict) and isinstance(ref.get("source_id"), str) and ref["source_id"]:
            ok, msg = gt.source_exists_at_as_of(ref["source_id"], cid, as_of)
            if not ok:
                errors.append(f"invalid/future citation {ref['source_id']}: {msg}")

    for comp in parsed["comparisons_json"]:
        if isinstance(comp, dict) and comp.get("status") == "analyzed":
            comp_id = comp.get("comparison_id")
            if not isinstance(comp_id, str) or comp_id not in gt.ab_by_id:
                errors.append(f"analyzed comparison_id {comp_id!r} not found in raw ab_tests")
            else:
                ok, msg = gt.source_exists_at_as_of(comp_id, cid, as_of)
                if not ok:
                    errors.append(f"analyzed comparison_id {comp_id!r} violates as_of: {msg}")

    _check_proposed_comparisons(parsed["comparisons_json"], parsed["unallocated_budget_usd"], as_of, errors)
    return {"passed": len(errors) == 0, "errors": errors}
