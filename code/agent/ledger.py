"""Evidence Ledger tracking retrieved numbers, valid as_of source IDs, and tool invocations."""

from __future__ import annotations

from typing import Any


def _extract_scope_id(obj: dict[str, Any]) -> str | None:
    scope = obj.get("scope")
    return scope.get("scope_id") if isinstance(scope, dict) else None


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

    def _record_delivery_reports(self, delivery: dict[str, Any], *, include_other: bool = False) -> None:
        for rep_key in ("matched_outcome_report", "matched_secondary_report"):
            rep = delivery.get(rep_key)
            if rep:
                self.valid_sources[rep["report_id"]] = f"{rep_key} reported_on={rep['reported_on']}"
        if include_other:
            for rep in (delivery.get("other_outcome_reports") or []) + (delivery.get("other_secondary_reports") or []):
                self.valid_sources[rep["report_id"]] = f"report reported_on={rep['reported_on']}"

    def record_tool_call(self, name: str, args: dict[str, Any], result: Any) -> None:
        ok = not (isinstance(result, dict) and "error" in result)
        self.tools_invoked.append({"tool": name, "args": args, "ok": ok})
        if not isinstance(result, dict):
            return

        if name == "query_performance":
            for p in result.get("placements") or []:
                self.placements[(p["ad_id"], p["scope_id"])] = p
                for d in p.get("deliveries") or []:
                    self.valid_sources[d["delivery_id"]] = f"delivery {d['delivery_date']} spend={d['spend_usd']}"
                    self._record_delivery_reports(d, include_other=True)

        elif name == "get_ab_test":
            for t in result.get("ab_tests") or []:
                self.ab_tests[t["comparison_id"]] = t
                self.valid_sources[t["comparison_id"]] = f"ab_test reported_on={t['reported_on']}"
                for arm in t.get("arms") or []:
                    for d in arm.get("deliveries") or []:
                        self.valid_sources[d["delivery_id"]] = f"ab delivery {d['delivery_date']}"
                        self._record_delivery_reports(d)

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

    def hydrate_plan_from_ledger(self, plan: dict[str, Any]) -> dict[str, Any]:
        """Deterministically stamp exact ledger metrics and filter/supplement evidence_refs_json."""
        if not isinstance(plan, dict):
            return plan

        # 1. Stamp exact primary & secondary metrics from ledger.placements
        dm_list = plan.get("decision_metrics_json")
        if isinstance(dm_list, list):
            for dm in dm_list:
                if not isinstance(dm, dict):
                    continue
                aid = dm.get("ad_variant_id")
                sid = _extract_scope_id(dm)
                if (aid, sid) not in self.placements:
                    continue
                p_led = self.placements[(aid, sid)]
                exp_p = p_led["primary"]
                exp_s = p_led["secondary"]
                if isinstance(dm.get("primary"), dict):
                    # Preserve custom net_value only when question overrides per-ad terms
                    if self.request.get("objective") != "net_value" or exp_p["status"] != "confirmed":
                        dm["primary"]["value"] = exp_p["value"]
                    dm["primary"]["status"] = exp_p["status"]
                    dm["primary"]["unit"] = exp_p["unit"]
                    dm["primary"]["name"] = exp_p["name"]
                if isinstance(dm.get("secondary"), dict):
                    dm["secondary"]["value"] = exp_s["value"]
                    dm["secondary"]["status"] = exp_s["status"]
                    dm["secondary"]["unit"] = exp_s["unit"]
                    dm["secondary"]["name"] = exp_s["name"]
                    dm["secondary"]["operator"] = exp_s["operator"]
                    dm["secondary"]["limit"] = exp_s["limit"]
                    dm["secondary"]["meets_limit"] = exp_s["meets_limit"]

        # 2. Keep only valid as_of-gated source_ids and supplement baseline/funded source_ids
        refs = plan.get("evidence_refs_json")
        clean_refs: list[dict[str, str]] = [
            r
            for r in (refs if isinstance(refs, list) else [])
            if isinstance(r, dict) and r.get("source_id") in self.valid_sources
        ]
        seen_ids: set[str] = {r["source_id"] for r in clean_refs}

        # 3. Drop invalid analyzed comparison_ids not in valid_sources; normalize proposed comparison_id
        comps = plan.get("comparisons_json")
        if isinstance(comps, list):
            clean_comps = []
            for c in comps:
                if not isinstance(c, dict):
                    continue
                if c.get("status") == "analyzed" and c.get("comparison_id") not in self.valid_sources:
                    continue
                if c.get("status") == "proposed" and c.get("comparison_id") is not None:
                    c = dict(c)
                    c["comparison_id"] = None
                clean_comps.append(c)
            plan["comparisons_json"] = clean_comps

        if self.case_id not in seen_ids:
            seen_ids.add(self.case_id)
            clean_refs.insert(0, {"source_id": self.case_id, "detail": self.valid_sources[self.case_id]})

        for a in plan.get("allocations_json") or []:
            if not isinstance(a, dict):
                continue
            aid = a.get("ad_variant_id")
            sid = _extract_scope_id(a)
            if sid and sid in self.valid_sources and sid not in seen_ids:
                seen_ids.add(sid)
                clean_refs.append({"source_id": sid, "detail": self.valid_sources[sid]})
            if (aid, sid) in self.placements:
                for d in self.placements[(aid, sid)].get("deliveries") or []:
                    for rep_key in ("matched_outcome_report", "matched_secondary_report"):
                        rep = d.get(rep_key)
                        if rep and rep["report_id"] in self.valid_sources and rep["report_id"] not in seen_ids:
                            seen_ids.add(rep["report_id"])
                            clean_refs.append({"source_id": rep["report_id"], "detail": self.valid_sources[rep["report_id"]]})

        plan["evidence_refs_json"] = clean_refs
        return plan
