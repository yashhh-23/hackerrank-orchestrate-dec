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
    "russian": "ru",
    "dutch": "nl",
    "swedish": "sv",
    "welsh": "cy",
}


def _lang_prefix(lang: str | None) -> str:
    if not lang:
        return ""
    norm = lang.strip().lower()
    if norm in _LANG_ALIASES:
        return _LANG_ALIASES[norm]
    return norm.split("-")[0].split("_")[0]


def _check_retrieval_gaps(
    gt: RawGroundTruth,
    req: dict[str, Any],
    case_scope_ids: set[str],
    relevant_ab_ids: set[str],
    trace: dict[str, Any] | None,
) -> list[str]:
    if trace is None:
        return []
    gaps: list[str] = []
    tools = [t["tool"] for t in trace.get("tools_invoked") or []]
    if "query_performance" not in tools:
        gaps.append("missing_tool:query_performance")
    if relevant_ab_ids and "get_ab_test" not in tools:
        gaps.append("missing_tool:get_ab_test")
    q_lower = req["question"].lower()
    if any(k in q_lower for k in ("video", "timestamp", "opening", "scene", "audio", "spoken")):
        if "get_video_segments" not in tools and "inspect_creative" not in tools:
            gaps.append("missing_creative_or_video_inspection")
    has_non_english_scope = any(
        (lang := (gt.scopes[sid].get("language") or "").lower()) and not lang.startswith("en")
        for sid in case_scope_ids
    )
    if has_non_english_scope or any(k in q_lower for k in ("image", "copy", "language")):
        if "inspect_creative" not in tools:
            gaps.append("missing_tool:inspect_creative")
    if any(k in q_lower for k in ("peer", "competitor", "benchmark")):
        if "peer_benchmark" not in tools:
            gaps.append("missing_tool:peer_benchmark")
    return gaps


def audit_negative_evidence_and_retrieval(
    gt: RawGroundTruth,
    req: dict[str, Any],
    row: dict[str, Any],
    trace: dict[str, Any] | None,
    cards_dir: Path,
) -> dict[str, Any]:
    """Flag ignored disqualifiers at as_of and missing required tool retrievals."""
    flags: list[str] = []

    cid = req["case_id"]
    as_of = req["as_of"]
    try:
        allocs = json.loads(row.get("allocations_json") or "[]")
        comps = json.loads(row.get("comparisons_json") or "[]")
    except (json.JSONDecodeError, TypeError):
        return {"negative_evidence_flags": ["malformed_json"], "retrieval_gaps": [], "passed": False}
    if not isinstance(allocs, list) or not isinstance(comps, list):
        return {"negative_evidence_flags": ["non_list_json"], "retrieval_gaps": [], "passed": False}

    gt_metrics = gt.placement_metrics(req)
    resolved_cards_dir = cards_dir.resolve()

    for a in allocs:
        if not isinstance(a, dict):
            continue
        aid = a.get("ad_variant_id")
        scope = a.get("scope")
        sid = scope.get("scope_id") if isinstance(scope, dict) else None
        if not isinstance(aid, str) or not isinstance(sid, str):
            continue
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

        scope_lang = _lang_prefix(gt.scopes.get(sid, {}).get("language"))
        card_path = (cards_dir / f"{aid}.json").resolve()
        if scope_lang and card_path.is_relative_to(resolved_cards_dir) and card_path.exists():
            try:
                card = json.loads(card_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                card = {}
            if not isinstance(card, dict):
                card = {}
            wf = card.get("whisper_fallback")
            wf_text = wf.get("text") if isinstance(wf, dict) else None
            # Only treat Whisper text as speech when Gemini did not already confirm clear audio with no speech
            has_speech = bool(card.get("spoken_transcript")) or (
                card.get("spoken_transcript") is None and bool(wf_text)
            )
            spoken = _lang_prefix(card.get("spoken_language")) if has_speech else ""
            text_l = _lang_prefix(card.get("text_language"))
            if spoken and spoken not in ("none", "unknown", "unclear", scope_lang):
                flags.append(f"ignored_spoken_language_mismatch:{aid}/{sid}:spoken={spoken}!=scope={scope_lang}")
            if text_l and text_l not in ("none", "unknown", "unclear", scope_lang):
                flags.append(f"ignored_text_language_mismatch:{aid}/{sid}:text={text_l}!=scope={scope_lang}")

    case_scope_ids = {s["scope_id"] for s in gt.scopes_by_case.get(cid, [])}
    relevant_ab_ids = {
        comp_id
        for comp_id, rows in gt.ab_by_id.items()
        if all(
            r["reported_on"] <= as_of
            and r["delivery_id"] in gt.deliveries
            and gt.deliveries[r["delivery_id"]]["delivery_date"] <= as_of
            for r in rows
        )
        and any(
            gt.deliveries[r["delivery_id"]]["scope_id"] in case_scope_ids
            for r in rows
        )
    }
    cited_ab_ids = {c.get("comparison_id") for c in comps if isinstance(c, dict) and c.get("comparison_id")}
    for missing_ab in sorted(relevant_ab_ids - cited_ab_ids):
        flags.append(f"ignored_available_ab_test:{missing_ab}")

    retrieval_gaps = _check_retrieval_gaps(gt, req, case_scope_ids, relevant_ab_ids, trace)
    return {
        "negative_evidence_flags": flags,
        "retrieval_gaps": retrieval_gaps,
        "passed": len(flags) == 0 and len(retrieval_gaps) == 0,
    }
