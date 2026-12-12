"""CSV writer producing output.csv with exact header, compact JSON, UTF-8, LF line endings."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def _compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _format_number(val: float | int) -> str:
    f = float(val)
    if f.is_integer():
        return str(int(f))
    return f"{round(f, 2)}"


def write_output_csv(
    plans_by_case: dict[str, dict[str, Any]],
    ordered_case_ids: list[str],
    output_path: str | Path,
) -> Path:
    """Write output.csv in exact request order using UTF-8 and LF line endings."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(OUTPUT_COLUMNS)
        for cid in ordered_case_ids:
            plan = plans_by_case[cid]
            writer.writerow(
                [
                    cid,
                    _compact_json(plan["allocations_json"]),
                    _format_number(plan["unallocated_budget_usd"]),
                    _compact_json(plan["decision_metrics_json"]),
                    _compact_json(plan["creative_recommendations_json"]),
                    _compact_json(plan["comparisons_json"]),
                    _compact_json(plan["evidence_refs_json"]),
                    str(plan["rationale"]).replace("\r", " ").replace("\n", " ").strip(),
                ]
            )
    return out
