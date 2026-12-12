"""Negative-evidence audit and trace-based retrieval audit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .hard_checks import RawGroundTruth


_LANG_ALIASES = {
    "english": "en",
    "spanish": "es",
    "korean": "ko",
    "french": "fr",
    "hindi": "hi",
    "vietnamese": "vi",
    "portuguese": "pt",
    "german": "de",
    "japanese": "ja",
    "chinese": "zh",
    "mandarin": "zh",
    "marathi": "mr",
    "tamil": "ta",
    "telugu": "te",
    "bengali": "bn",
    "arabic": "ar",
}


def _lang_prefix(lang: str | None) -> str:
    if not lang:
        return ""
    norm = lang.strip().lower()
    if norm in _LANG_ALIASES:
        return _LANG_ALIASES[norm]
    return norm.split("-")[0].split("_")[0]


def audit_negative_evidence_and_retrieval(
    gt: RawGroundTruth,
    req: dict[str, Any],
    row: dict[str, Any],
    trace: dict[str, Any] | None,
    cards_dir: Path,
) -> dict[str, Any]:
    """Flag ignored disqualifiers at as_of and missing required tool retrievals."""
    flags: list[str] = []
    retrieval_gaps: list[str] = []

    cid = req["case_id"]
    as_of = req["as_of"]
    try:
        allocs = json.loads(row.get("allocations_json") or "[]")
        comps = json.loads(row.get("comparisons_json") or "[]")
    except (json.JSONDecodeError, TypeError):
        return {"negative_evidence_flags": ["malformed_json"], "retrieval_gaps": [], "passed": False}

    gt_metrics = gt.placement_metrics(req)

    # 1. Funded placement with pending/partial_window outcome or secondary
    for a in allocs:
        if not isinstance(a, dict):
            continue
        aid = a.get("ad_variant_id")
        sid = (a.get("scope") or {}).get("scope_id") if isinstance(a.get("scope"), dict) else None
        try:
            amt = float(a.get("allocation_usd") or 0)
        except (TypeError, ValueError):
            continue
        if amt <= 0 or not aid or not sid or aid not in gt.ads:
            continue
        m = gt_metrics.get((aid, sid))
        if m:
            if m["primary"]["status"] in ("pending", "partial_window"):
                flags.append(f"funded_non_confirmed_primary:{aid}/{sid}:{m['primary']['status']}")
            if m["secondary"]["status"] in ("pending", "partial_window"):
                flags.append(f"funded_non_confirmed_secondary:{aid}/{sid}:{m['secondary']['status']}")

        # Language mismatch check using Creative Card
        sc = gt.scopes.get(sid, {})
        scope_lang = _lang_prefix(sc.get("language"))
        card_path = (cards_dir / f"{aid}.json").resolve()
        if scope_lang and card_path.is_relative_to(cards_dir.resolve()) and card_path.exists():
            card = json.loads(card_path.read_text(encoding="utf-8"))
            spoken = _lang_prefix(card.get("spoken_language"))
            text_l = _lang_prefix(card.get("text_language"))
            if spoken and spoken not in ("none", "unknown", scope_lang):
                flags.append(f"ignored_spoken_language_mismatch:{aid}/{sid}:spoken={spoken}!=scope={scope_lang}")
            if text_l and text_l not in ("none", "unknown", scope_lang):
                flags.append(f"ignored_text_language_mismatch:{aid}/{sid}:text={text_l}!=scope={scope_lang}")

    # 2. Existing AB test at as_of not analyzed in comparisons_json
    case_scope_ids = {s["scope_id"] for s in gt.scopes_by_case.get(cid, [])}
    relevant_ab_ids = set()
    for comp_id, rows in gt.ab_by_id.items():
        if all(r["reported_on"] <= as_of for r in rows):
            if any(gt.deliveries[r["delivery_id"]]["scope_id"] in case_scope_ids for r in rows if r["delivery_id"] in gt.deliveries):
                relevant_ab_ids.add(comp_id)
    cited_ab_ids = {c.get("comparison_id") for c in comps if isinstance(c, dict) and c.get("comparison_id")}
    for missing_ab in sorted(relevant_ab_ids - cited_ab_ids):
        flags.append(f"ignored_available_ab_test:{missing_ab}")

    # 3. Trace-based Evidence Retrieval Audit
    if trace is not None:
        tools = [t["tool"] for t in trace.get("tools_invoked") or []]
        if "query_performance" not in tools:
            retrieval_gaps.append("missing_tool:query_performance")
        if relevant_ab_ids and "get_ab_test" not in tools:
            retrieval_gaps.append("missing_tool:get_ab_test")
        q_lower = req["question"].lower()
        if any(k in q_lower for k in ("video", "timestamp", "opening", "scene", "audio", "spoken")):
            if "get_video_segments" not in tools and "inspect_creative" not in tools:
                retrieval_gaps.append("missing_creative_or_video_inspection")
        has_non_english_scope = any(
            (gt.scopes[sid].get("language") or "").lower() not in ("", "en", "en-us", "en-gb")
            and not (gt.scopes[sid].get("language") or "").lower().startswith("en")
            for sid in case_scope_ids
        )
        if has_non_english_scope or any(k in q_lower for k in ("image", "copy", "language")):
            if "inspect_creative" not in tools:
                retrieval_gaps.append("missing_tool:inspect_creative")
        if "peer" in q_lower or "competitor" in q_lower or "benchmark" in q_lower:
            if "peer_benchmark" not in tools:
                retrieval_gaps.append("missing_tool:peer_benchmark")

    return {
        "negative_evidence_flags": flags,
        "retrieval_gaps": retrieval_gaps,
        "passed": len(flags) == 0 and len(retrieval_gaps) == 0,
    }
