"""Prompts for brief parsing and multimodal Creative Card precomputation."""

BRIEF_PARSE_SYSTEM = """You extract structured fields from a marketing campaign brief.
Return ONLY valid JSON with these exact keys:
{
  "campaign_id": string,
  "total_budget_usd": number or null,
  "testing_allowance_usd": number or null,
  "decision_deadline_text": string,
  "primary_metric_definition": string,
  "qualifying_outcome_definition": string,
  "attribution_windows": [string],
  "extracted_numbers_and_dates": [string]
}
Every number and date you report must appear verbatim in the brief."""

VIDEO_CARD_PROMPT = """Analyze this marketing video ad (both visual frames AND spoken audio).
Ad ID: {ad_id} | Brand: {brand} | Ad Copy: {ad_copy} | CTA: {cta}
Known video_segment_metrics ranges (mm:ss): {segment_ranges}

Return ONLY valid JSON with these exact keys:
{{
  "ad_id": "{ad_id}",
  "media_type": "video",
  "summary": "concise 1-2 sentence summary of the video",
  "scenes": [
    {{
      "start_mmss": "00:00",
      "end_mmss": "00:03",
      "visual_description": "what is shown on screen",
      "on_screen_text": "exact text overlays visible",
      "is_product_demo": false
    }}
  ],
  "product_demo_timing": "mm:ss-mm:ss or null if none",
  "spoken_transcript": [
    {{"start_mmss": "00:00", "end_mmss": "00:03", "text": "verbatim spoken words"}}
  ],
  "spoken_only_ctas_or_offers": ["any CTA, offer, price, or restriction spoken in audio but not in ad_copy"],
  "spoken_language": "BCP-47 or language name (e.g. en-US, es-US, ko-KR, none)",
  "text_language": "language of on-screen text and ad copy",
  "transcript_clear": true
}}"""

IMAGE_CARD_PROMPT = """Analyze this marketing image ad.
Ad ID: {ad_id} | Brand: {brand} | Ad Copy: {ad_copy} | CTA: {cta}

Return ONLY valid JSON with these exact keys:
{{
  "ad_id": "{ad_id}",
  "media_type": "image",
  "summary": "concise 1-2 sentence description of the image",
  "layout": "visual composition and focal point",
  "on_screen_text": ["exact text lines visible in the image"],
  "cta_visible": "CTA text visible in image or null",
  "product_visibility": "how the featured product/service appears",
  "text_language": "BCP-47 or language name of text in image and copy",
  "spoken_language": null,
  "visual_details": ["notable details (e.g., store/city name, device model, offer badge, price, eligibility text)"]
}}"""
