"""Independent 2nd-family LLM Judge and Scoped VLM Re-Check."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from agent.llm import parse_json_response
from evaluation.checks.hard_checks import RawGroundTruth

JUDGE_SYSTEM = """You are an independent marketing analytics auditor (2nd model family).
You receive:
1) An independently constructed Ground-Truth Evidence Packet from the raw databases at `as_of`.
2) A candidate campaign plan row from `output.csv`.

Grade Reasoning and Decision strictly against the ground truth. Do NOT trust claims unsupported by the packet.
Return ONLY valid JSON:
{
  "evidence_score": 1-5,
  "reasoning_score": 1-5,
  "decision_score": 1-5,
  "causal_isolation_ok": true or false,
  "pooling_validity_ok": true or false,
  "peer_comparability_ok": true or false,
  "test_design_ok": true or false,
  "objective_alignment_ok": true or false,
  "secondary_limit_ok": true or false,
  "verdict": "PASS" | "WARN" | "FAIL",
  "notes": "1-2 sentence justification citing specific discrepancies if any"
}"""


def build_independent_evidence_packet(gt: RawGroundTruth, req: dict[str, Any]) -> dict[str, Any]:
    """Build a compact ground-truth packet directly from RawGroundTruth."""
    cid = req["case_id"]
    as_of = req["as_of"]
    scopes = gt.scopes_by_case.get(cid, [])
    limits = gt.active_ad_limits(cid, as_of)
    metrics = gt.placement_metrics(req)

    scope_ids = {s["scope_id"] for s in scopes}
    ab_tests = {}
    for comp_id, rows in gt.ab_by_id.items():
        if all(r["reported_on"] <= as_of for r in rows):
            if any(
                gt.deliveries[r["delivery_id"]]["scope_id"] in scope_ids
                for r in rows
                if r["delivery_id"] in gt.deliveries
            ):
                ab_tests[comp_id] = [
                    {
                        "arm_id": r["arm_id"],
                        "delivery_id": r["delivery_id"],
                        "changed_element": r["changed_element"],
                        "held_fixed": r["held_fixed"],
                    }
                    for r in rows
                ]

    return {
        "request": req,
        "scopes": [
            {
                "scope_id": s["scope_id"],
                "country": s["country"],
                "region": s["region"],
                "language": s["language"],
                "eligible": s["eligible"],
                "max_spend_usd": s["max_spend_usd"],
            }
            for s in scopes
        ],
        "active_ad_limits": [
            {
                "limit_id": l["limit_id"],
                "scope_id": l["scope_id"],
                "ad_id": l["ad_id"],
                "max_spend_usd": l["max_spend_usd"],
                "remaining_capacity": l["remaining_capacity"],
            }
            for l in limits.values()
        ],
        "placement_metrics": [
            {"ad_id": aid, "scope_id": sid, **val}
            for (aid, sid), val in sorted(metrics.items())
        ],
        "campaign_ads": [
            {
                "ad_id": a["ad_id"],
                "ad_source": a["ad_source"],
                "brand": a["brand"],
                "ad_copy": a["ad_copy"],
                "cta": a["cta"],
                "media_path": a["media_path"],
            }
            for a in sorted(gt.ads.values(), key=lambda x: x["ad_id"])
            if a["campaign_id"] == req["campaign_id"]
        ],
        "ab_tests": ab_tests,
    }


def run_llm_judge(
    llm: Any,
    gt: RawGroundTruth,
    req: dict[str, Any],
    row: dict[str, Any],
    stage: str = "judge",
) -> dict[str, Any]:
    """Score Reasoning & Decision on a second model family using independent ground truth."""
    packet = build_independent_evidence_packet(gt, req)
    candidate = {
        "case_id": row["case_id"],
        "allocations": json.loads(row["allocations_json"]),
        "unallocated_budget_usd": row["unallocated_budget_usd"],
        "decision_metrics": json.loads(row["decision_metrics_json"]),
        "creative_recommendations": json.loads(row["creative_recommendations_json"]),
        "comparisons": json.loads(row["comparisons_json"]),
        "evidence_refs": json.loads(row["evidence_refs_json"]),
        "rationale": row["rationale"],
    }
    resp = llm.chat(
        stage=stage,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM},
            {
                "role": "user",
                "content": json.dumps(
                    {"ground_truth_packet": packet, "candidate_plan": candidate},
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
            },
        ],
        json_mode=True,
        case_id=req["case_id"],
    )
    try:
        parsed = parse_json_response(resp["content"])
    except (json.JSONDecodeError, ValueError):
        parsed = {
            "verdict": "FAIL",
            "evidence_score": 1,
            "reasoning_score": 1,
            "decision_score": 1,
            "notes": f"Unparseable judge output: {resp['content'][:200]}",
        }
    parsed["provider"] = resp["provider"]
    parsed["model"] = resp["model"]
    return parsed


def run_scoped_vlm_recheck(
    llm: Any,
    gt: RawGroundTruth,
    row: dict[str, Any],
    cache_dir: Path,
) -> list[dict[str, Any]]:
    """Verify explicit visual/timestamp/audio creative claims using a 2nd vision model."""
    recs = json.loads(row["creative_recommendations_json"])
    if not recs:
        return []

    cache_dir.mkdir(parents=True, exist_ok=True)
    verdicts: list[dict[str, Any]] = []
    for rec in recs:
        ad_id = rec.get("ad_variant_id")
        if not ad_id or ad_id not in gt.ads:
            continue
        ad = gt.ads[ad_id]
        media_rel = ad.get("media_path") or ""
        if not media_rel:
            continue
        first_rel = media_rel.splitlines()[0].strip()
        media_abs = gt.dataset_dir / first_rel
        if not media_abs.exists():
            continue

        ts_range = str(rec.get("reference") or "full")
        claim_text = f"{rec.get('element')}: {rec.get('proposed_change')} | {rec.get('reason')}"
        claim_hash = hashlib.sha256(claim_text.encode("utf-8")).hexdigest()[:16]
        safe_ts = re.sub(r"[^A-Za-z0-9_.-]+", "_", ts_range).strip("_")[:48] or "ref"
        cache_file = (cache_dir / f"{ad_id}__{safe_ts}__{claim_hash}.json").resolve()
        if not cache_file.is_relative_to(cache_dir.resolve()):
            continue

        if cache_file.exists():
            verdicts.append(json.loads(cache_file.read_text(encoding="utf-8")))
            continue

        prompt = (
            f"Ad {ad_id} ({ad['brand']}). Copy: {ad.get('ad_copy')}\n"
            f"Verify this creative claim/reference ({ts_range}): {claim_text}\n"
            'Return ONLY valid JSON: {"supported": true or false, "detail": "brief explanation"}'
        )
        resp = llm.analyze_media(
            stage="vlm_recheck",
            media_path=media_abs,
            prompt=prompt,
            json_mode=True,
            case_id=row["case_id"],
        )
        try:
            v = parse_json_response(resp["content"])
            cache_write = True
        except (json.JSONDecodeError, ValueError):
            v = {"supported": False, "detail": f"Unparseable VLM recheck output: {resp['content'][:200]}"}
            cache_write = False
        v["ad_id"] = ad_id
        v["reference"] = ts_range
        v["provider"] = resp["provider"]
        v["model"] = resp["model"]
        if cache_write:
            cache_file.write_text(json.dumps(v, ensure_ascii=False), encoding="utf-8")
        verdicts.append(v)

    return verdicts
