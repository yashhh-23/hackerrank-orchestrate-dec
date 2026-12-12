"""Generate evaluation/usage_report.md from traces/usage_log.jsonl."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def build_usage_report(
    usage_log_path: str | Path,
    out_md_path: str | Path,
    num_requests: int = 500,
) -> Path:
    log_p = Path(usage_log_path)
    out_p = Path(out_md_path)
    rows: list[dict[str, Any]] = []
    if log_p.exists():
        for line in log_p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))

    by_key: dict[tuple[str, str, str], dict[str, Any]] = defaultdict(
        lambda: {
            "calls": 0,
            "cache_hits": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "audio_seconds": 0.0,
            "actual_cost_usd": 0.0,
            "list_price_usd": 0.0,
        }
    )

    for r in rows:
        bucket = "evaluator" if r["stage"] in ("judge", "calibration", "vlm_recheck") else "agent_and_precompute"
        key = (bucket, r["provider"], r["model"])
        agg = by_key[key]
        agg["calls"] += 1
        if r.get("cache_hit"):
            agg["cache_hits"] += 1
        agg["input_tokens"] += int(r.get("input_tokens") or 0)
        agg["output_tokens"] += int(r.get("output_tokens") or 0)
        agg["audio_seconds"] += float(r.get("audio_seconds") or 0.0)
        agg["actual_cost_usd"] += float(r.get("actual_cost_usd") or 0.0)
        agg["list_price_usd"] += float(r.get("list_price_usd") or 0.0)

    total_calls = sum(v["calls"] for v in by_key.values())
    total_in = sum(v["input_tokens"] for v in by_key.values())
    total_out = sum(v["output_tokens"] for v in by_key.values())
    total_tok = total_in + total_out
    total_list_cost = sum(v["list_price_usd"] for v in by_key.values())
    total_actual_cost = sum(v["actual_cost_usd"] for v in by_key.values())

    denom = max(1, num_requests)
    lines = [
        "# Token Usage and Cost Report",
        "",
        f"- **Requests evaluated:** {num_requests}",
        f"- **Total model calls:** {total_calls}",
        f"- **Total input tokens:** {total_in:,}",
        f"- **Total output tokens:** {total_out:,}",
        f"- **Total tokens:** {total_tok:,}",
        f"- **Average tokens per request:** {total_tok / denom:,.1f}",
        f"- **Actual free-tier spend:** ${total_actual_cost:.4f}",
        f"- **Estimated equivalent list-price cost:** ${total_list_cost:.4f}",
        f"- **Estimated list-price cost per request:** ${total_list_cost / denom:.6f}",
        "",
        "## Per-Provider and Model Breakdown",
        "",
        "| Role | Provider | Model | Calls | Cache Hits | Input Tokens | Output Tokens | Audio (s) | Actual ($) | Est. List ($) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for (bucket, prov, model), v in sorted(by_key.items()):
        lines.append(
            f"| {bucket} | {prov} | `{model}` | {v['calls']} | {v['cache_hits']} | "
            f"{v['input_tokens']:,} | {v['output_tokens']:,} | {v['audio_seconds']:.1f} | "
            f"${v['actual_cost_usd']:.4f} | ${v['list_price_usd']:.4f} |"
        )
    lines.append("")
    out_p.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return out_p
