"""Precompute and deterministically cross-check parsed_briefs.json for all 30 campaigns."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.llm import LLMClient, parse_json_response
from agent.prompts.precompute_prompt import BRIEF_PARSE_SYSTEM
from agent.tools.data_layer import DataStore


def cross_check_brief(parsed: dict[str, Any], raw_md: str) -> list[str]:
    """Verify every extracted number/date appears verbatim in raw_md."""
    warnings: list[str] = []
    for key in ("total_budget_usd", "testing_allowance_usd"):
        val = parsed.get(key)
        if val is not None:
            num_str = str(int(val)) if float(val).is_integer() else str(val)
            if num_str not in raw_md:
                warnings.append(f"{key}={num_str} not found verbatim in raw brief")
    for token in parsed.get("extracted_numbers_and_dates") or []:
        if str(token) not in raw_md:
            warnings.append(f"token {token!r} not found verbatim in raw brief")
    # Also verify numbers in primary/qualifying definitions appear in raw_md
    for num in re.findall(r"\b\d+(?:\.\d+)?\b", parsed.get("decision_deadline_text") or ""):
        if num not in raw_md:
            warnings.append(f"deadline number {num!r} not found in raw brief")
    return warnings


def main() -> None:
    root = CODE_DIR.parent
    store = DataStore(dataset_dir=root / "dataset")
    out_path = CODE_DIR / "creative_cards" / "parsed_briefs.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    existing: dict[str, Any] = {}
    if out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))

    llm = LLMClient()
    try:
        for cid, brief in sorted(store.briefs_by_campaign.items()):
            if cid in existing and not existing[cid].get("cross_check_warnings"):
                continue
            resp = llm.chat(
                stage="brief_parse",
                messages=[
                    {"role": "system", "content": BRIEF_PARSE_SYSTEM},
                    {"role": "user", "content": brief["raw_markdown"]},
                ],
                json_mode=True,
                case_id=f"precompute_{cid}",
            )
            parsed = parse_json_response(resp["content"])
            parsed["campaign_id"] = cid
            parsed["cross_check_warnings"] = cross_check_brief(parsed, brief["raw_markdown"])
            existing[cid] = parsed
            out_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"[brief] {cid}: warnings={parsed['cross_check_warnings']}")
    finally:
        llm.close()


if __name__ == "__main__":
    main()
