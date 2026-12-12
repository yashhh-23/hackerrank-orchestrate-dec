"""Deterministic guardrail validator for campaign plans."""

from __future__ import annotations

import math
from typing import Any

from .ledger import EvidenceLedger

REQUIRED_FIELDS = (
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
)


def validate_plan(
    plan: dict[str, Any],
    bundle: dict[str, Any],
    ledger: EvidenceLedger | None = None,
) -> dict[str, Any]:
    """Verify eligibility, caps, budget reconciliation, schema, and ledger consistency."""
    errors: list[str] = []
    warnings: list[str] = []

    for field in REQUIRED_FIELDS:
        if field not in plan:
            errors.append(f"Missing required field: {field}")
    if errors:
        return {"valid": False, "errors": errors, "warnings": warnings}

    req = bundle["request"]
    budget = float(req["budget_usd"])
    campaign_id = req["campaign_id"]

    scopes_by_id = {s["scope_id"]: s for s in bundle["scopes"]["case_scopes"]}
    ads_by_id = {a["ad_id"]: a for a in bundle["campaign_ads"]}
    limits_by_pair = {
        (l["scope_id"], l["ad_id"]): l for l in bundle["ad_limits"]
    }

    allocs = plan["allocations_json"]
    if not isinstance(allocs, list):
        errors.append("allocations_json must be a list")
        allocs = []

    try:
        unallocated = float(plan["unallocated_budget_usd"])
        if not math.isfinite(unallocated):
            raise ValueError("non-finite")
    except (TypeError, ValueError):
        errors.append("unallocated_budget_usd must be a finite number")
        unallocated = -1.0

    if unallocated < -1e-6:
        errors.append(f"unallocated_budget_usd cannot be negative ({unallocated})")

    scope_totals: dict[str, float] = {}
    total_allocated = 0.0

    for idx, a in enumerate(allocs):
        if not isinstance(a, dict):
            errors.append(f"allocations_json[{idx}] must be an object")
            continue
        ad_id = a.get("ad_variant_id")
        scope_obj = a.get("scope") or {}
        sid = scope_obj.get("scope_id") if isinstance(scope_obj, dict) else None
        amt_raw = a.get("allocation_usd")

        if not ad_id or not sid or amt_raw is None:
            errors.append(f"allocations_json[{idx}] missing ad_variant_id, scope.scope_id, or allocation_usd")
            continue
        try:
            amt = float(amt_raw)
            if not math.isfinite(amt):
                raise ValueError("non-finite")
        except (TypeError, ValueError):
            errors.append(f"allocations_json[{idx}] allocation_usd is not a finite number: {amt_raw!r}")
            continue
        if amt < 0:
            errors.append(f"allocations_json[{idx}] negative allocation {amt}")

        ad = ads_by_id.get(ad_id)
        if not ad:
            errors.append(f"Ad {ad_id} does not belong to campaign {campaign_id}")
        elif ad["ad_source"] != "campaign":
            errors.append(f"Ad {ad_id} is a peer ad (ad_source={ad['ad_source']}), cannot receive budget")

        sc = scopes_by_id.get(sid)
        if not sc:
            errors.append(f"Scope {sid} does not belong to case {req['case_id']}")
        elif sc["eligible"] != 1:
            errors.append(f"Scope {sid} is not eligible (eligible={sc['eligible']})")

        lim = limits_by_pair.get((sid, ad_id))
        if lim:
            if lim["max_spend_usd"] is not None and amt > float(lim["max_spend_usd"]) + 1e-6:
                errors.append(
                    f"Allocation ({ad_id}, {sid})=${amt} exceeds ad_limit max_spend_usd=${lim['max_spend_usd']} ({lim['limit_id']})"
                )
            if lim.get("remaining_capacity") == 0 and amt > 1e-6:
                errors.append(
                    f"Allocation ({ad_id}, {sid})=${amt} violates remaining_capacity=0 ({lim['limit_id']})"
                )

        if ledger and amt > 0 and (ad_id, sid) in ledger.placements:
            led_p = ledger.placements[(ad_id, sid)]
            if led_p["secondary"]["meets_limit"] is False:
                errors.append(f"Funded ({ad_id}, {sid}) even though secondary limit failed (meets_limit=False)")
            elif led_p["secondary"]["meets_limit"] is None:
                warnings.append(f"Funded ({ad_id}, {sid}) while secondary meets_limit is None/pending")
            if led_p["primary"]["status"] in ("pending", "partial_window", "unavailable"):
                warnings.append(f"Funded ({ad_id}, {sid}) with primary status={led_p['primary']['status']}")

        scope_totals[sid] = scope_totals.get(sid, 0.0) + amt
        total_allocated += amt

    for sid, stot in scope_totals.items():
        sc = scopes_by_id.get(sid)
        if sc and sc.get("max_spend_usd") is not None and stot > float(sc["max_spend_usd"]) + 1e-6:
            errors.append(f"Scope {sid} total allocation ${stot} exceeds scope cap ${sc['max_spend_usd']}")

    if abs((total_allocated + unallocated) - budget) > 0.02:
        errors.append(
            f"Budget reconciliation failed: allocated(${total_allocated}) + unallocated(${unallocated}) != budget(${budget})"
        )

    # List type checks for remaining _json fields
    for list_field in ("decision_metrics_json", "creative_recommendations_json", "comparisons_json", "evidence_refs_json"):
        if not isinstance(plan.get(list_field), list):
            errors.append(f"{list_field} must be a list")

    # Verify decision_metrics_json against ledger
    if ledger and isinstance(plan.get("decision_metrics_json"), list):
        for dm in plan["decision_metrics_json"]:
            if not isinstance(dm, dict):
                continue
            aid = dm.get("ad_variant_id")
            sid = (dm.get("scope") or {}).get("scope_id") if isinstance(dm.get("scope"), dict) else None
            if (aid, sid) in ledger.placements:
                expected = ledger.placements[(aid, sid)]
                p_got = dm.get("primary") or {}
                s_got = dm.get("secondary") or {}
                p_exp = expected["primary"]
                s_exp = expected["secondary"]
                if p_got.get("status") != p_exp["status"]:
                    errors.append(
                        f"decision_metrics ({aid},{sid}) primary status {p_got.get('status')} != ledger {p_exp['status']}"
                    )
                if p_exp["value"] is not None and p_got.get("value") is not None and req["objective"] != "net_value":
                    try:
                        pv = float(p_got["value"])
                        if not math.isfinite(pv) or abs(pv - float(p_exp["value"])) > 0.05:
                            errors.append(
                                f"decision_metrics ({aid},{sid}) primary value {p_got.get('value')} != ledger {p_exp['value']}"
                            )
                    except (TypeError, ValueError):
                        errors.append(f"decision_metrics ({aid},{sid}) primary value non-numeric: {p_got.get('value')!r}")
                if s_got.get("status") != s_exp["status"]:
                    errors.append(
                        f"decision_metrics ({aid},{sid}) secondary status {s_got.get('status')} != ledger {s_exp['status']}"
                    )
                if s_exp["value"] is not None and s_got.get("value") is not None:
                    try:
                        sv = float(s_got["value"])
                        if not math.isfinite(sv) or abs(sv - float(s_exp["value"])) > 0.05:
                            errors.append(
                                f"decision_metrics ({aid},{sid}) secondary value {s_got.get('value')} != ledger {s_exp['value']}"
                            )
                    except (TypeError, ValueError):
                        errors.append(f"decision_metrics ({aid},{sid}) secondary value non-numeric: {s_got.get('value')!r}")
                if s_got.get("meets_limit") != s_exp["meets_limit"]:
                    errors.append(
                        f"decision_metrics ({aid},{sid}) meets_limit {s_got.get('meets_limit')} != ledger {s_exp['meets_limit']}"
                    )

                # Secondary/primary funding checks already enforced on all allocations above

    # Verify evidence_refs_json source IDs exist in ledger
    if ledger and isinstance(plan.get("evidence_refs_json"), list):
        if not plan["evidence_refs_json"]:
            warnings.append("evidence_refs_json is empty")
        for ref in plan["evidence_refs_json"]:
            if isinstance(ref, dict):
                src = ref.get("source_id")
                if src and src not in ledger.valid_sources:
                    errors.append(f"Cited source_id {src!r} is missing from as_of-gated ledger")

    # Verify comparisons_json schema & test budget arithmetic
    if isinstance(plan.get("comparisons_json"), list):
        for comp in plan["comparisons_json"]:
            if not isinstance(comp, dict):
                continue
            status = comp.get("status")
            if status == "analyzed":
                cid = comp.get("comparison_id")
                if ledger and cid not in ledger.ab_tests:
                    errors.append(f"Analyzed comparison_id {cid!r} not found in as_of-gated ledger")
            elif status == "proposed":
                if comp.get("comparison_id") is not None:
                    errors.append("Proposed comparison must have comparison_id: null")
                if not comp.get("decision_rule"):
                    errors.append("Proposed comparison must include a non-empty decision_rule")
                if "estimated_cost_usd" in comp and "available_for_test_usd" in comp:
                    try:
                        est = float(comp["estimated_cost_usd"])
                        avail = float(comp["available_for_test_usd"])
                        if not (math.isfinite(est) and math.isfinite(avail)):
                            raise ValueError("non-finite")
                        if abs(avail - unallocated) > 0.02:
                            errors.append(
                                f"Proposed test available_for_test_usd={avail} != unallocated_budget_usd={unallocated}"
                            )
                        if "fits_budget" in comp and bool(comp["fits_budget"]) != (est <= avail + 1e-6):
                            errors.append("Proposed test fits_budget disagrees with estimated_cost_usd <= available_for_test_usd")
                    except (TypeError, ValueError):
                        errors.append("Proposed test non-numeric cost/availability")

    if not str(plan.get("rationale") or "").strip():
        errors.append("rationale must be non-empty")

    return {"valid": len(errors) == 0, "errors": errors, "warnings": warnings}
