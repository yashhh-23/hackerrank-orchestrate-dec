"""as_of-gated performance, A/B test, video segment, and peer benchmark tools."""

from __future__ import annotations

from typing import Any

from .calc import calc_metrics, evaluate_secondary_limit
from .data_layer import DataStore, is_provisional_outcome_def


def _classify_outcome_status(report: dict[str, Any] | None, as_of: str) -> str:
    if report is None:
        return "unavailable"
    if report["count"] is None:
        return "pending"
    if report.get("settles_on") and report["settles_on"] > as_of:
        return "pending"
    if is_provisional_outcome_def(report.get("measurement_definition")):
        return "partial_window"
    return "confirmed"


def _classify_secondary_status(report: dict[str, Any] | None, as_of: str) -> str:
    if report is None:
        return "unavailable"
    if report["numerator"] is None or report["denominator"] is None:
        return "pending"
    if report.get("settles_on") and report["settles_on"] > as_of:
        return "pending"
    if report["denominator"] == 0:
        return "unavailable"
    return "confirmed"


def _ms_to_mmss(ms: int) -> str:
    secs = max(0, int(round(ms / 1000.0)))
    return f"{secs // 60:02d}:{secs % 60:02d}"


def _summarize_delivery_group(
    deliveries: list[dict[str, Any]],
    store: DataStore,
    as_of: str,
    objective: str,
    success_event: str,
    secondary_metric: str,
    secondary_operator: str,
    secondary_limit_pct: float,
    outcome_value_usd: float | None = None,
    incentive_cost_usd: float | None = None,
) -> dict[str, Any]:
    delivery_rows: list[dict[str, Any]] = []
    confirmed_spend = 0.0
    confirmed_outcomes = 0
    has_confirmed_outcome = False
    outcome_statuses: set[str] = set()

    sec_num = 0
    sec_den = 0
    has_confirmed_sec = False
    sec_statuses: set[str] = set()

    for d in sorted(deliveries, key=lambda x: x["delivery_id"]):
        did = d["delivery_id"]
        outcomes = store.get_latest_outcome_reports(did, as_of)
        secondaries = store.get_latest_secondary_reports(did, as_of)

        matched_out = next((o for o in outcomes if o["event"] == success_event), None)
        out_status = _classify_outcome_status(matched_out, as_of)
        outcome_statuses.add(out_status)
        if out_status == "confirmed" and matched_out is not None:
            has_confirmed_outcome = True
            confirmed_spend += float(d["spend_usd"])
            confirmed_outcomes += int(matched_out["count"])

        matched_sec = next((s for s in secondaries if s["metric"] == secondary_metric), None)
        sec_status = _classify_secondary_status(matched_sec, as_of)
        sec_statuses.add(sec_status)
        if sec_status == "confirmed" and matched_sec is not None:
            has_confirmed_sec = True
            sec_num += int(matched_sec["numerator"])
            sec_den += int(matched_sec["denominator"])

        delivery_rows.append(
            {
                "delivery_id": did,
                "delivery_date": d["delivery_date"],
                "impressions": d["impressions"],
                "clicks": d["clicks"],
                "interactions": d["interactions"],
                "video_starts": d["video_starts"],
                "spend_usd": d["spend_usd"],
                "matched_outcome_report": matched_out,
                "outcome_status": out_status,
                "other_outcome_reports": [o for o in outcomes if o["event"] != success_event],
                "matched_secondary_report": matched_sec,
                "secondary_status": sec_status,
                "other_secondary_reports": [s for s in secondaries if s["metric"] != secondary_metric],
            }
        )

    # Pooled primary metric
    if has_confirmed_outcome and len(outcome_statuses) == 1:
        primary = calc_metrics(
            objective=objective,
            spend_usd=confirmed_spend,
            outcomes=confirmed_outcomes,
            outcome_value_usd=outcome_value_usd,
            incentive_cost_usd=incentive_cost_usd,
        )
    elif "pending" in outcome_statuses:
        primary = calc_metrics(objective, sum(float(d["spend_usd"]) for d in deliveries), None)
    elif "partial_window" in outcome_statuses:
        unit = "USD" if objective in ("cost_per_outcome", "net_value") else "outcomes"
        primary = {"name": objective, "value": None, "unit": unit, "status": "partial_window"}
    elif has_confirmed_outcome:
        # Mixed confirmed + pending/unavailable deliveries: report confirmed subset clearly
        primary = calc_metrics(
            objective=objective,
            spend_usd=confirmed_spend,
            outcomes=confirmed_outcomes,
            outcome_value_usd=outcome_value_usd,
            incentive_cost_usd=incentive_cost_usd,
        )
        primary["note"] = f"Pooled only confirmed deliveries; mixed statuses={sorted(outcome_statuses)}"
    else:
        unit = "USD" if objective in ("cost_per_outcome", "net_value") else "outcomes"
        primary = {"name": objective, "value": None, "unit": unit, "status": "unavailable"}

    # Pooled secondary metric
    if has_confirmed_sec and sec_den > 0 and len(sec_statuses) == 1:
        sec_val = round(100.0 * sec_num / sec_den, 2)
        secondary = {
            "name": secondary_metric,
            "value": sec_val,
            "unit": "percent",
            "status": "confirmed",
            "operator": secondary_operator,
            "limit": secondary_limit_pct,
            "meets_limit": evaluate_secondary_limit(sec_val, secondary_operator, secondary_limit_pct),
            "numerator": sec_num,
            "denominator": sec_den,
        }
    elif "pending" in sec_statuses:
        secondary = {
            "name": secondary_metric,
            "value": None,
            "unit": "percent",
            "status": "pending",
            "operator": secondary_operator,
            "limit": secondary_limit_pct,
            "meets_limit": None,
        }
    elif has_confirmed_sec and sec_den > 0:
        sec_val = round(100.0 * sec_num / sec_den, 2)
        secondary = {
            "name": secondary_metric,
            "value": sec_val,
            "unit": "percent",
            "status": "confirmed",
            "operator": secondary_operator,
            "limit": secondary_limit_pct,
            "meets_limit": evaluate_secondary_limit(sec_val, secondary_operator, secondary_limit_pct),
            "numerator": sec_num,
            "denominator": sec_den,
            "note": f"Pooled only confirmed deliveries; mixed statuses={sorted(sec_statuses)}",
        }
    else:
        secondary = {
            "name": secondary_metric,
            "value": None,
            "unit": "percent",
            "status": "unavailable",
            "operator": secondary_operator,
            "limit": secondary_limit_pct,
            "meets_limit": None,
        }

    return {
        "spend_usd_total": round(sum(float(d["spend_usd"]) for d in deliveries), 2),
        "confirmed_spend_usd": round(confirmed_spend, 2),
        "confirmed_outcomes": confirmed_outcomes if has_confirmed_outcome else None,
        "primary": primary,
        "secondary": secondary,
        "deliveries": delivery_rows,
    }


def query_performance(
    store: DataStore,
    request: dict[str, Any],
    scope_id: str | None = None,
    ad_id: str | None = None,
) -> dict[str, Any]:
    """Query as_of-gated delivery, funnel, outcome, and secondary performance for case scopes."""
    as_of = request["as_of"]
    case_scopes = store.scopes_by_case.get(request["case_id"], [])
    target_scope_ids = {s["scope_id"] for s in case_scopes}
    if scope_id:
        target_scope_ids = {scope_id} & target_scope_ids

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for sid in sorted(target_scope_ids):
        for d in store.deliveries_by_scope.get(sid, []):
            if d["delivery_date"] > as_of:
                continue
            if ad_id and d["ad_id"] != ad_id:
                continue
            grouped.setdefault((d["ad_id"], sid), []).append(d)

    placements: list[dict[str, Any]] = []
    for (aid, sid), dels in sorted(grouped.items()):
        summary = _summarize_delivery_group(
            deliveries=dels,
            store=store,
            as_of=as_of,
            objective=request["objective"],
            success_event=request["success_event"],
            secondary_metric=request["secondary_metric"],
            secondary_operator=request["secondary_operator"],
            secondary_limit_pct=request["secondary_limit_pct"],
            outcome_value_usd=request.get("outcome_value_usd"),
            incentive_cost_usd=request.get("incentive_cost_usd"),
        )
        scope_info = store.scopes_by_id.get(sid, {})
        ad_info = store.ads_by_id.get(aid, {})
        placements.append(
            {
                "ad_id": aid,
                "scope_id": sid,
                "eligible": bool(scope_info.get("eligible")),
                "scope_language": scope_info.get("language"),
                "ad_brand": ad_info.get("brand"),
                "ad_source": ad_info.get("ad_source"),
                **summary,
            }
        )

    return {
        "case_id": request["case_id"],
        "as_of": as_of,
        "placements": placements,
    }


def get_ab_test(
    store: DataStore,
    request: dict[str, Any],
) -> dict[str, Any]:
    """Return as_of-gated A/B comparisons relevant to the case's scopes or campaign ads."""
    as_of = request["as_of"]
    case_scope_ids = {s["scope_id"] for s in store.scopes_by_case.get(request["case_id"], [])}
    campaign_ad_ids = {a["ad_id"] for a in store.ads_by_campaign.get(request["campaign_id"], [])}

    tests_by_id: dict[str, list[dict[str, Any]]] = {}
    for row in store.ab_tests_all:
        tests_by_id.setdefault(row["comparison_id"], []).append(row)

    results: list[dict[str, Any]] = []
    for comp_id, rows in sorted(tests_by_id.items()):
        # Exclude entire comparison unless ALL rows & deliveries are settled by as_of
        if not all(
            r["reported_on"] <= as_of
            and (d := store.deliveries_by_id.get(r["delivery_id"])) is not None
            and d["delivery_date"] <= as_of
            for r in rows
        ):
            continue
        # Only include tests that touch at least one delivery in this case's scopes
        in_case = any(
            store.deliveries_by_id[r["delivery_id"]]["scope_id"] in case_scope_ids
            for r in rows
        )
        if not in_case:
            continue

        arms_map: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            arms_map.setdefault(r["arm_id"], []).append(r)

        arm_summaries: list[dict[str, Any]] = []
        for arm_id, arm_rows in sorted(arms_map.items()):
            dels = [store.deliveries_by_id[r["delivery_id"]] for r in arm_rows]
            summary = _summarize_delivery_group(
                deliveries=dels,
                store=store,
                as_of=as_of,
                objective=request["objective"],
                success_event=request["success_event"],
                secondary_metric=request["secondary_metric"],
                secondary_operator=request["secondary_operator"],
                secondary_limit_pct=request["secondary_limit_pct"],
                outcome_value_usd=request.get("outcome_value_usd"),
                incentive_cost_usd=request.get("incentive_cost_usd"),
            )
            arm_summaries.append(
                {
                    "arm_id": arm_id,
                    "ad_ids": sorted({d["ad_id"] for d in dels}),
                    "scope_ids": sorted({d["scope_id"] for d in dels}),
                    "delivery_ids": sorted(d["delivery_id"] for d in dels),
                    "assignment_method": arm_rows[0]["assignment_method"],
                    "changed_element": arm_rows[0]["changed_element"],
                    "held_fixed": arm_rows[0]["held_fixed"],
                    **summary,
                }
            )

        changed_texts = [a["changed_element"] for a in arm_summaries]
        fixed_texts = [a["held_fixed"] for a in arm_summaries]
        combined_changed = " ".join(changed_texts).lower()
        combined_fixed = " ".join(fixed_texts).lower()
        multi_markers = (
            "several",
            "multiple",
            "differ in more than one",
            "different audience",
            "different placement",
            "different offer",
            "both ",
            "also reports",
            "different advertised",
        )
        isolates_single = (
            bool(combined_fixed.strip())
            and not any(m in combined_changed for m in multi_markers)
            and " and " not in combined_changed.split("changed from")[0]
        )

        results.append(
            {
                "comparison_id": comp_id,
                "reported_on": max(r["reported_on"] for r in rows),
                "isolates_single_element": isolates_single,
                "arms": arm_summaries,
            }
        )

    return {"case_id": request["case_id"], "as_of": as_of, "ab_tests": results}


def get_video_segments(
    store: DataStore,
    ad_id: str,
    as_of: str,
    scope_id: str | None = None,
    case_scope_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Return video segment retention and CTA clicks formatted as mm:ss from video start."""
    deliveries = store.deliveries_by_ad.get(ad_id, [])
    segments_out: list[dict[str, Any]] = []
    for d in sorted(deliveries, key=lambda x: x["delivery_id"]):
        if d["delivery_date"] > as_of:
            continue
        if case_scope_ids is not None and d["scope_id"] not in case_scope_ids:
            continue
        if scope_id and d["scope_id"] != scope_id:
            continue
        segs = [
            s
            for s in store.video_segments_by_delivery.get(d["delivery_id"], [])
            if s["reported_on"] <= as_of
        ]
        if not segs:
            continue
        segs.sort(key=lambda s: (s["segment_start_ms"], s["segment_end_ms"], s["segment_report_id"]))
        formatted = []
        for s in segs:
            start_s = _ms_to_mmss(s["segment_start_ms"])
            end_s = _ms_to_mmss(s["segment_end_ms"])
            p_start = s["playbacks_at_start"]
            p_end = s["playbacks_at_end"]
            ret_pct = round(100.0 * p_end / p_start, 2) if p_start > 0 else None
            ctr_pct = round(100.0 * s["cta_clicks"] / p_start, 2) if (s["cta_clicks"] is not None and p_start > 0) else None
            formatted.append(
                {
                    "segment_report_id": s["segment_report_id"],
                    "time_range": f"{start_s}–{end_s}",
                    "segment_start_ms": s["segment_start_ms"],
                    "segment_end_ms": s["segment_end_ms"],
                    "playbacks_at_start": p_start,
                    "playbacks_at_end": p_end,
                    "retention_pct": ret_pct,
                    "cta_clicks": s["cta_clicks"],
                    "cta_click_rate_pct": ctr_pct,
                    "reported_on": s["reported_on"],
                }
            )
        segments_out.append(
            {
                "delivery_id": d["delivery_id"],
                "scope_id": d["scope_id"],
                "delivery_date": d["delivery_date"],
                "segments": formatted,
            }
        )
    return {"ad_id": ad_id, "as_of": as_of, "deliveries": segments_out}


def peer_benchmark(
    store: DataStore,
    request: dict[str, Any],
) -> dict[str, Any]:
    """Return peer ad performance plus structured comparability checks vs client scopes."""
    as_of = request["as_of"]
    campaign_id = request["campaign_id"]
    case_scopes = store.scopes_by_case.get(request["case_id"], [])
    client_countries = {s["country"] for s in case_scopes if s.get("eligible")}
    client_languages = {s["language"] for s in case_scopes if s.get("eligible") and s.get("language")}
    client_audiences = {s["audience"] for s in case_scopes if s.get("eligible")}

    peer_ads = [
        a for a in store.ads_by_campaign.get(campaign_id, []) if a["ad_source"] == "peer"
    ]
    benchmarks: list[dict[str, Any]] = []
    for ad in sorted(peer_ads, key=lambda x: x["ad_id"]):
        for d in sorted(store.deliveries_by_ad.get(ad["ad_id"], []), key=lambda x: x["delivery_id"]):
            if d["delivery_date"] > as_of:
                continue
            sid = d["scope_id"]
            if sid not in store.peer_scopes_by_id:
                continue
            pscope = store.peer_scopes_by_id[sid]
            outcomes = store.get_latest_outcome_reports(d["delivery_id"], as_of)
            secondaries = store.get_latest_secondary_reports(d["delivery_id"], as_of)
            matched_out = next((o for o in outcomes if o["event"] == request["success_event"]), None)
            matched_sec = next((s for s in secondaries if s["metric"] == request["secondary_metric"]), None)

            comparability = {
                "same_goal_event": matched_out is not None,
                "same_country": pscope["country"] in client_countries if client_countries else None,
                "same_language": pscope.get("language") in client_languages if client_languages else None,
                "same_audience": pscope["audience"] in client_audiences if client_audiences else None,
                "same_secondary_metric": matched_sec is not None,
                "peer_delivery_date": d["delivery_date"],
                "peer_outcome_events": [
                    {
                        "report_id": o["report_id"],
                        "event": o["event"],
                        "stage": o["stage"],
                        "count": o["count"],
                        "measurement_definition": o["measurement_definition"],
                    }
                    for o in outcomes
                ],
                "peer_secondary_reports": secondaries,
            }
            benchmarks.append(
                {
                    "ad_id": ad["ad_id"],
                    "brand": ad["brand"],
                    "ad_copy": ad["ad_copy"],
                    "cta": ad["cta"],
                    "media_path": ad["media_path"],
                    "peer_scope": pscope,
                    "delivery": d,
                    "comparability": comparability,
                }
            )
    return {"case_id": request["case_id"], "as_of": as_of, "peer_benchmarks": benchmarks}
