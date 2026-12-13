"""Conditional Critic (2nd model family) triggered only on risk flags."""

from __future__ import annotations

import json
from typing import Any

from .llm import LLMClient, parse_json_response
from .prompts.critic_prompt import CRITIC_SYSTEM


def detect_risk_flags(
    plan: dict[str, Any],
    bundle: dict[str, Any],
    tool_outputs: dict[str, Any],
    validator_res: dict[str, Any],
    repaired: bool,
) -> list[str]:
    """Identify whether any conditional critic trigger fires."""
    flags: list[str] = []

    ab = tool_outputs.get("get_ab_test") or {}
    if ab.get("ab_tests"):
        flags.append("ab_test_present")
    pb = tool_outputs.get("peer_benchmark") or {}
    if pb.get("peer_benchmarks"):
        flags.append("peer_benchmark_present")

    perf = tool_outputs.get("query_performance") or {}
    for p in perf.get("placements") or []:
        if p["primary"]["status"] in ("pending", "partial_window") or p["secondary"]["status"] in ("pending", "partial_window"):
            flags.append("pending_or_partial_outcomes")
            break

    if float(plan.get("unallocated_budget_usd") or 0) > 0:
        flags.append("unallocated_budget_gt_0")

    for c in plan.get("comparisons_json") or []:
        if isinstance(c, dict) and c.get("status") == "proposed":
            flags.append("new_test_proposed")
            break

    if plan.get("creative_recommendations_json"):
        flags.append("creative_claim_present")

    for s in bundle["scopes"]["case_scopes"]:
        lang = (s.get("language") or "").lower()
        if lang and not lang.startswith("en"):
            flags.append("non_english_scope")
            break

    if validator_res.get("warnings") or validator_res.get("errors") or repaired:
        flags.append("validator_warning_or_repair")

    return sorted(set(flags))


def _compact_critic_evidence(tool_outputs: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    qp = tool_outputs.get("query_performance")
    if isinstance(qp, dict):
        out["query_performance"] = [
            {
                "ad_id": p["ad_id"],
                "scope_id": p["scope_id"],
                "eligible": p["eligible"],
                "lang": p.get("scope_language"),
                "primary": p["primary"],
                "secondary": p["secondary"],
            }
            for p in qp.get("placements") or []
        ]
    ab = tool_outputs.get("get_ab_test")
    if isinstance(ab, dict):
        out["ab_tests"] = [
            {
                "comparison_id": t["comparison_id"],
                "isolates_single_element": t.get("isolates_single_element"),
                "arms": [
                    {
                        "arm_id": a["arm_id"],
                        "changed_element": a["changed_element"],
                        "held_fixed": a["held_fixed"],
                        "primary": a["primary"],
                        "secondary": a["secondary"],
                    }
                    for a in t.get("arms") or []
                ],
            }
            for t in ab.get("ab_tests") or []
        ]
    if "peer_benchmark" in tool_outputs:
        out["peer_benchmark"] = tool_outputs["peer_benchmark"]
    return out


def run_critic(
    llm: LLMClient,
    bundle: dict[str, Any],
    tool_outputs: dict[str, Any],
    plan: dict[str, Any],
    risk_flags: list[str],
) -> dict[str, Any]:
    """Run second-family LLM critic on flagged plans."""
    payload = {
        "risk_flags": risk_flags,
        "request": bundle["request"],
        "scopes": [
            {k: s.get(k) for k in ("scope_id", "country", "region", "language", "eligible", "max_spend_usd")}
            for s in bundle["scopes"]["case_scopes"]
        ],
        "ad_limits": bundle["ad_limits"],
        "tool_evidence": _compact_critic_evidence(tool_outputs),
        "proposed_plan": plan,
    }
    resp = llm.chat(
        stage="critic",
        messages=[
            {"role": "system", "content": CRITIC_SYSTEM},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))},
        ],
        json_mode=True,
        case_id=bundle["request"]["case_id"],
    )
    try:
        parsed = parse_json_response(resp["content"])
    except (json.JSONDecodeError, ValueError):
        parsed = {
            "approved": False,
            "error": True,
            "issues": ["Critic response was unparseable JSON; re-verify plan compliance."],
            "raw": resp["content"],
        }
    parsed["provider"] = resp["provider"]
    parsed["model"] = resp["model"]
    return parsed
