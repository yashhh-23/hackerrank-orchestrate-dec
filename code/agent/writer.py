"""CSV writer producing output.csv with exact header, compact JSON, UTF-8, LF line endings."""

from __future__ import annotations

import csv
import json
import math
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
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _format_number(val: float | int) -> str:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite number cannot be written to output.csv: {val!r}")
    if f.is_integer():
        return str(int(f))
    return f"{round(f, 2)}"


def write_output_csv(
    plans_by_case: dict[str, dict[str, Any]],
    ordered_case_ids: list[str],
    output_path: str | Path,
) -> Path:
    """Write output.csv atomically in exact request order using UTF-8 and LF line endings."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(OUTPUT_COLUMNS)
        for cid in ordered_case_ids:
            plan = plans_by_case[cid]
            rationale = plan.get("rationale")
            if rationale is None or not str(rationale).strip():
                raise ValueError(f"Empty/None rationale for {cid}")
            writer.writerow(
                [
                    cid,
                    _compact_json(plan["allocations_json"]),
                    _format_number(plan["unallocated_budget_usd"]),
                    _compact_json(plan["decision_metrics_json"]),
                    _compact_json(plan["creative_recommendations_json"]),
                    _compact_json(plan["comparisons_json"]),
                    _compact_json(plan["evidence_refs_json"]),
                    str(rationale).replace("\r", " ").replace("\n", " ").strip(),
                ]
            )
    tmp.replace(out)
    return out
