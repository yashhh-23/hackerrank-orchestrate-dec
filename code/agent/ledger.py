"""Evidence Ledger tracking retrieved numbers, valid as_of source IDs, and tool invocations."""

from __future__ import annotations

from typing import Any


class EvidenceLedger:
    """Stores every retrieved fact and source ID for a single case at as_of."""

    def __init__(self, bundle: dict[str, Any]) -> None:
        self.request = bundle["request"]
        self.case_id = self.request["case_id"]
        self.as_of = self.request["as_of"]
        self.valid_sources: dict[str, str] = {
            self.case_id: f"Request for {self.request['campaign_id']} as_of {self.as_of}"
        }
        self.placements: dict[tuple[str, str], dict[str, Any]] = {}
        self.ab_tests: dict[str, dict[str, Any]] = {}
        self.video_segments: dict[str, dict[str, Any]] = {}
        self.tools_invoked: list[dict[str, Any]] = []

        for s in bundle["scopes"]["case_scopes"]:
            self.valid_sources[s["scope_id"]] = f"case_scope eligible={s['eligible']} cap={s['max_spend_usd']}"
        for s in bundle["scopes"]["peer_scopes"]:
            self.valid_sources[s["scope_id"]] = f"peer_scope {s['country']} {s['audience']}"
        for lim in bundle["ad_limits"]:
            self.valid_sources[lim["limit_id"]] = (
                f"ad_limit {lim['scope_id']}/{lim['ad_id']} max_spend={lim['max_spend_usd']}"
            )
        for ad in bundle["campaign_ads"]:
            self.valid_sources[ad["ad_id"]] = f"ad {ad['brand']} ({ad['ad_source']})"

    def record_tool_call(self, name: str, args: dict[str, Any], result: Any) -> None:
        self.tools_invoked.append({"tool": name, "args": args})
        if not isinstance(result, dict):
            return

        if name == "query_performance":
            for p in result.get("placements") or []:
                self.placements[(p["ad_id"], p["scope_id"])] = p
                for d in p.get("deliveries") or []:
                    self.valid_sources[d["delivery_id"]] = f"delivery {d['delivery_date']} spend={d['spend_usd']}"
                    for rep_key in ("matched_outcome_report", "matched_secondary_report"):
                        rep = d.get(rep_key)
                        if rep:
                            self.valid_sources[rep["report_id"]] = f"{rep_key} reported_on={rep['reported_on']}"
                    for rep in (d.get("other_outcome_reports") or []) + (d.get("other_secondary_reports") or []):
                        self.valid_sources[rep["report_id"]] = f"report reported_on={rep['reported_on']}"

        elif name == "get_ab_test":
            for t in result.get("ab_tests") or []:
                self.ab_tests[t["comparison_id"]] = t
                self.valid_sources[t["comparison_id"]] = f"ab_test reported_on={t['reported_on']}"
                for arm in t.get("arms") or []:
                    for d in arm.get("deliveries") or []:
                        self.valid_sources[d["delivery_id"]] = f"ab delivery {d['delivery_date']}"
                        for rep_key in ("matched_outcome_report", "matched_secondary_report"):
                            rep = d.get(rep_key)
                            if rep:
                                self.valid_sources[rep["report_id"]] = f"{rep_key} reported_on={rep['reported_on']}"

        elif name == "get_video_segments":
            for d in result.get("deliveries") or []:
                self.valid_sources[d["delivery_id"]] = f"video delivery {d['delivery_date']}"
                for seg in d.get("segments") or []:
                    self.video_segments[seg["segment_report_id"]] = seg
                    self.valid_sources[seg["segment_report_id"]] = (
                        f"video_segment {seg['time_range']} clicks={seg['cta_clicks']}"
                    )

        elif name == "peer_benchmark":
            for b in result.get("peer_benchmarks") or []:
                d = b.get("delivery")
                if d:
                    self.valid_sources[d["delivery_id"]] = f"peer delivery {d['delivery_date']}"
                comp = b.get("comparability") or {}
                for rep in comp.get("peer_outcome_events") or []:
                    self.valid_sources[rep["report_id"]] = f"peer outcome {rep['event']}"
                for rep in comp.get("peer_secondary_reports") or []:
                    self.valid_sources[rep["report_id"]] = f"peer secondary {rep['metric']}"

    def summary_for_prompt(self) -> dict[str, Any]:
        return {
            "valid_source_ids": sorted(self.valid_sources.keys()),
            "tools_invoked": [t["tool"] for t in self.tools_invoked],
        }
