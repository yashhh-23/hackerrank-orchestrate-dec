"""Creative inspection tool: Creative Card cache first, targeted VLM follow-up on demand."""

from __future__ import annotations

from typing import Any

from .data_layer import DataStore


def inspect_creative(
    store: DataStore,
    ad_id: str,
    question: str | None = None,
    llm_client: Any | None = None,
    case_id: str | None = None,
) -> dict[str, Any]:
    """Return cached Creative Card; invoke VLM only when a targeted follow-up question is needed."""
    ad = store.ads_by_id.get(ad_id)
    if not ad:
        raise KeyError(f"Unknown ad_id={ad_id!r}")

    card = store.get_creative_card(ad_id)
    media_rel = ad.get("media_path") or ""
    first_rel = media_rel.splitlines()[0].strip() if media_rel else ""
    media_abs = (store.dataset_dir / first_rel) if first_rel else None

    result: dict[str, Any] = {
        "ad_id": ad_id,
        "campaign_id": ad["campaign_id"],
        "ad_source": ad["ad_source"],
        "brand": ad["brand"],
        "ad_copy": ad["ad_copy"],
        "cta": ad["cta"],
        "media_path": media_rel,
        "creative_card": card,
        "followup_vlm_answer": None,
    }

    if question and llm_client is not None and media_abs and media_abs.exists():
        vlm_resp = llm_client.inspect_media_followup(
            ad=ad,
            media_path=media_abs,
            creative_card=card,
            question=question,
            case_id=case_id,
        )
        result["followup_vlm_answer"] = vlm_resp

    return result
