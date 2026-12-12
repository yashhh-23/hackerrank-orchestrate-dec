"""Precompute Creative Cards for all 221 ads using Gemini native video+audio and Groq Whisper fallback."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.llm import LLMClient, parse_json_response
from agent.prompts.precompute_prompt import IMAGE_CARD_PROMPT, VIDEO_CARD_PROMPT
from agent.tools.data_layer import DataStore
from agent.tools.performance import _ms_to_mmss


def _has_audio_stream(video_path: Path) -> bool:
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "a",
                "-show_entries",
                "stream=codec_type",
                "-of",
                "csv=p=0",
                str(video_path),
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return bool(out.strip())
    except Exception:
        return False


def _segment_ranges_for_ad(store: DataStore, ad_id: str) -> list[str]:
    ranges: set[str] = set()
    for d in store.deliveries_by_ad.get(ad_id, []):
        for s in store.video_segments_by_delivery.get(d["delivery_id"], []):
            ranges.add(f"{_ms_to_mmss(s['segment_start_ms'])}-{_ms_to_mmss(s['segment_end_ms'])}")
    return sorted(ranges)


def _strip_json_fence(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    return s


def main() -> None:
    root = CODE_DIR.parent
    store = DataStore(dataset_dir=root / "dataset")
    cards_dir = CODE_DIR / "creative_cards" / "cards"
    cards_dir.mkdir(parents=True, exist_ok=True)

    llm = LLMClient()
    try:
        for ad_id, ad in sorted(store.ads_by_id.items()):
            card_path = cards_dir / f"{ad_id}.json"
            if card_path.exists():
                continue

            media_rel = ad.get("media_path") or ""
            if not media_rel:
                card = {
                    "ad_id": ad_id,
                    "media_type": "text_only",
                    "summary": ad.get("ad_copy") or "",
                    "spoken_language": None,
                    "text_language": "unknown",
                    "cta_visible": ad.get("cta"),
                }
                card_path.write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
                print(f"[card] {ad_id}: text_only")
                continue

            media_abs = store.dataset_dir / media_rel
            is_video = media_abs.suffix.lower() == ".mp4"
            if is_video:
                ranges = _segment_ranges_for_ad(store, ad_id)
                prompt = VIDEO_CARD_PROMPT.format(
                    ad_id=ad_id,
                    brand=ad["brand"],
                    ad_copy=ad.get("ad_copy") or "",
                    cta=ad.get("cta") or "",
                    segment_ranges=", ".join(ranges) if ranges else "none",
                )
            else:
                prompt = IMAGE_CARD_PROMPT.format(
                    ad_id=ad_id,
                    brand=ad["brand"],
                    ad_copy=ad.get("ad_copy") or "",
                    cta=ad.get("cta") or "",
                )

            resp = llm.analyze_media(
                stage="creative_card",
                media_path=media_abs,
                prompt=prompt,
                json_mode=True,
                case_id=f"card_{ad_id}",
            )
            card: dict[str, Any] = parse_json_response(resp["content"])
            card["ad_id"] = ad_id
            card["media_path"] = media_rel

            # Audio fallback via Groq whisper-large-v3-turbo if non-Gemini VLM or unclear/missing audio
            if is_video and _has_audio_stream(media_abs):
                needs_whisper = (
                    resp.get("provider") != "google"
                    or not card.get("transcript_clear", True)
                    or not card.get("spoken_transcript")
                    or (card.get("spoken_language") or "").lower() in ("", "unknown", "unclear")
                )
                if needs_whisper and llm.groq_key:
                    w = llm.transcribe_audio_fallback(media_path=media_abs, case_id=f"card_{ad_id}")
                    card["whisper_fallback"] = {
                        "text": w.get("text"),
                        "language": w.get("language"),
                        "segments": w.get("segments"),
                    }
                    if not card.get("spoken_language") or card["spoken_language"].lower() in ("unknown", "unclear"):
                        card["spoken_language"] = w.get("language")

            card_path.write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"[card] {ad_id}: {card.get('media_type')} ({resp['provider']}/{resp['model']})")
    finally:
        llm.close()


if __name__ == "__main__":
    main()
