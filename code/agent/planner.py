"""Campaign agent pipeline: baseline bundle -> selective tool loop -> synthesis -> conditional critic -> validator & repair."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .critic import detect_risk_flags, run_critic
from .ledger import EvidenceLedger
from .llm import LLMClient, parse_json_response
from .prompts.planner_prompt import PLANNER_SYSTEM
from .tools import (
    DataStore,
    calc_metrics,
    calc_test_feasibility,
    get_ab_test,
    get_video_segments,
    inspect_creative,
    peer_benchmark,
    query_performance,
)
from .validator import validate_plan

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "query_performance",
            "description": "Query as_of-gated delivery, outcome, and secondary performance metrics for this case.",
            "parameters": {
                "type": "object",
                "properties": {
                    "scope_id": {"type": "string", "description": "Optional scope_id filter"},
                    "ad_id": {"type": "string", "description": "Optional ad_id filter"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_ab_test",
            "description": "Retrieve completed A/B comparisons available by as_of, arms, varied vs held_fixed elements, and pooled metrics.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_video_segments",
            "description": "Get video retention and CTA clicks by mm:ss timestamp range for a video ad.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ad_id": {"type": "string"},
                    "scope_id": {"type": "string"},
                },
                "required": ["ad_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_creative",
            "description": "Read cached Creative Card (visuals, scenes, audio transcript, languages). Pass `question` only for a targeted VLM follow-up.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ad_id": {"type": "string"},
                    "question": {"type": "string"},
                },
                "required": ["ad_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "peer_benchmark",
            "description": "Get peer ad performance and structured comparability checks (goal, country, language, audience, window).",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calc",
            "description": "Exact deterministic calculator for custom net_value terms or proposed test cost & deadline feasibility.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["metrics", "test_feasibility"]},
                    "objective": {"type": "string"},
                    "spend_usd": {"type": "number"},
                    "outcomes": {"type": "integer"},
                    "outcome_value_usd": {"type": "number"},
                    "incentive_cost_usd": {"type": "number"},
                    "request_budget_usd": {"type": "number"},
                    "allocated_usd": {"type": "number"},
                    "arm1_cost_usd": {"type": "number"},
                    "arm2_cost_usd": {"type": "number"},
                    "one_time_fee_usd": {"type": "number"},
                    "delivery_days": {"type": "integer"},
                    "reporting_lag_days": {"type": "integer"},
                    "as_of": {"type": "string"},
                    "test_deadline": {"type": "string"},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "validate_plan",
            "description": "Run deterministic eligibility, cap, budget, and ledger validation on a candidate plan JSON.",
            "parameters": {
                "type": "object",
                "properties": {
                    "plan": {"type": "object"},
                },
                "required": ["plan"],
            },
        },
    },
]


def _compact_tool_result_for_llm(name: str, res: Any) -> Any:
    """Trim verbose fields before appending tool output to LLM chat history (ledger keeps full data)."""
    if not isinstance(res, dict) or "error" in res:
        return res
    if name == "query_performance":
        compact_p = []
        for p in res.get("placements") or []:
            dels = []
            for d in p.get("deliveries") or []:
                mo = d.get("matched_outcome_report")
                ms = d.get("matched_secondary_report")
                dels.append(
                    {
                        "delivery_id": d["delivery_id"],
                        "date": d["delivery_date"],
                        "spend": d["spend_usd"],
                        "out_id": mo["report_id"] if mo else None,
                        "out_count": mo["count"] if mo else None,
                        "out_status": d["outcome_status"],
                        "out_settles": mo.get("settles_on") if mo else None,
                        "sec_id": ms["report_id"] if ms else None,
                        "sec_num": ms["numerator"] if ms else None,
                        "sec_den": ms["denominator"] if ms else None,
                        "sec_status": d["secondary_status"],
                        "sec_settles": ms.get("settles_on") if ms else None,
                    }
                )
            compact_p.append(
                {
                    "ad_id": p["ad_id"],
                    "scope_id": p["scope_id"],
                    "eligible": p["eligible"],
                    "lang": p.get("scope_language"),
                    "spend": p["spend_usd_total"],
                    "confirmed_spend": p["confirmed_spend_usd"],
                    "outcomes": p["confirmed_outcomes"],
                    "primary": p["primary"],
                    "secondary": p["secondary"],
                    "deliveries": dels,
                }
            )
        return {"case_id": res.get("case_id"), "as_of": res.get("as_of"), "placements": compact_p}

    if name == "get_ab_test":
        tests = []
        for t in res.get("ab_tests") or []:
            tests.append(
                {
                    "comparison_id": t["comparison_id"],
                    "reported_on": t["reported_on"],
                    "isolates_single_element": t.get("isolates_single_element"),
                    "arms": [
                        {
                            "arm_id": a["arm_id"],
                            "ad_ids": a["ad_ids"],
                            "scope_ids": a["scope_ids"],
                            "delivery_ids": a["delivery_ids"],
                            "assignment_method": a.get("assignment_method"),
                            "changed_element": a["changed_element"],
                            "held_fixed": a["held_fixed"],
                            "primary": a["primary"],
                            "secondary": a["secondary"],
                        }
                        for a in t.get("arms") or []
                    ],
                }
            )
        return {"case_id": res.get("case_id"), "as_of": res.get("as_of"), "ab_tests": tests}

    if name == "inspect_creative":
        card = dict(res.get("creative_card") or {})
        wf = card.get("whisper_fallback")
        if isinstance(wf, dict):
            card["whisper_fallback"] = {"text": wf.get("text"), "language": wf.get("language")}
        return {**res, "creative_card": card}

    if name == "get_video_segments":
        return {
            "ad_id": res.get("ad_id"),
            "deliveries": [
                {
                    "delivery_id": d["delivery_id"],
                    "scope_id": d["scope_id"],
                    "segments": [
                        {
                            "id": s["segment_report_id"],
                            "range": s["time_range"],
                            "ret_pct": s["retention_pct"],
                            "cta_clicks": s["cta_clicks"],
                        }
                        for s in d.get("segments") or []
                    ],
                }
                for d in res.get("deliveries") or []
            ],
        }

    return res


def _compact_tool_outputs_dict(tool_outputs: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in tool_outputs.items():
        if k in ("get_video_segments", "inspect_creative") and isinstance(v, dict):
            out[k] = {sub_k: _compact_tool_result_for_llm(k, sub_v) for sub_k, sub_v in v.items()}
        else:
            out[k] = _compact_tool_result_for_llm(k, v)
    return out


def _compact_bundle_for_prompt(bundle: dict[str, Any]) -> dict[str, Any]:
    brief = bundle["brief"]
    parsed = brief.get("parsed")
    brief_compact = (
        {
            k: parsed.get(k)
            for k in (
                "total_budget_usd",
                "testing_allowance_usd",
                "decision_deadline_text",
                "primary_metric_definition",
                "qualifying_outcome_definition",
                "attribution_windows",
            )
        }
        if isinstance(parsed, dict)
        else {"raw_markdown": brief.get("raw_markdown", "")[:1000]}
    )
    return {
        "request": bundle["request"],
        "brief": brief_compact,
        "case_scopes": [
            {
                k: s.get(k)
                for k in (
                    "scope_id",
                    "country",
                    "region",
                    "audience",
                    "platform",
                    "channel",
                    "language",
                    "eligible",
                    "max_spend_usd",
                    "remaining_capacity_usd",
                )
            }
            for s in bundle["scopes"]["case_scopes"]
        ],
        "peer_scopes_count": len(bundle["scopes"]["peer_scopes"]),
        "ad_limits": bundle["ad_limits"],
        "campaign_ads": [
            {
                "ad_id": a.get("ad_id"),
                "ad_source": a.get("ad_source"),
                "brand": a.get("brand"),
                "ad_copy": a.get("ad_copy") or "",
                "cta": a.get("cta"),
                "media_path": a.get("media_path"),
            }
            for a in bundle["campaign_ads"]
        ],
    }


def _merge_query_performance(
    tool_outputs: dict[str, Any], req: dict[str, Any], res: dict[str, Any]
) -> None:
    existing_qp = tool_outputs.setdefault(
        "query_performance",
        {"case_id": req["case_id"], "as_of": req["as_of"], "placements": []},
    )
    by_pair = {(p["ad_id"], p["scope_id"]): p for p in existing_qp["placements"]}
    for p in res.get("placements") or []:
        by_pair[(p["ad_id"], p["scope_id"])] = p
    existing_qp["placements"] = [by_pair[k] for k in sorted(by_pair)]


def _execute_calc(args: dict[str, Any], req: dict[str, Any]) -> dict[str, Any]:
    try:
        action = args.get("action")
        if action == "metrics":
            return calc_metrics(
                objective=args.get("objective") or req["objective"],
                spend_usd=float(args["spend_usd"]),
                outcomes=args.get("outcomes"),
                outcome_value_usd=args.get("outcome_value_usd", req.get("outcome_value_usd")),
                incentive_cost_usd=args.get("incentive_cost_usd", req.get("incentive_cost_usd")),
            )
        if action == "test_feasibility":
            return calc_test_feasibility(
                request_budget_usd=float(args.get("request_budget_usd", req["budget_usd"])),
                allocated_usd=float(args.get("allocated_usd", 0.0)),
                arm1_cost_usd=float(args.get("arm1_cost_usd", 0.0)),
                arm2_cost_usd=float(args.get("arm2_cost_usd", 0.0)),
                one_time_fee_usd=float(args.get("one_time_fee_usd", 0.0)),
                delivery_days=int(args.get("delivery_days", 0)),
                reporting_lag_days=int(args.get("reporting_lag_days", 0)),
                as_of=args.get("as_of") or req["as_of"],
                test_deadline=args.get("test_deadline"),
            )
        return {"error": f"Unknown calc action: {action!r}"}
    except (KeyError, TypeError, ValueError) as exc:
        return {"error": f"Invalid calc arguments: {exc}"}


class CampaignPlanner:
    """Runs the end-to-end agent workflow for a single case and saves its trace."""

    def __init__(
        self,
        store: DataStore,
        llm: LLMClient,
        traces_dir: str | Path | None = None,
    ) -> None:
        self.store = store
        self.llm = llm
        self.traces_dir = (
            Path(traces_dir)
            if traces_dir
            else Path(__file__).resolve().parents[1] / "traces"
        )
        self.traces_dir.mkdir(parents=True, exist_ok=True)

    def _execute_tool(
        self,
        name: str,
        args: dict[str, Any],
        bundle: dict[str, Any],
        ledger: EvidenceLedger,
        tool_outputs: dict[str, Any],
    ) -> Any:
        if not isinstance(args, dict) or "_malformed_json" in args or "_raw" in args:
            res = {"error": f"Malformed tool arguments JSON for {name}: expected valid JSON object"}
            ledger.record_tool_call(name, {}, res)
            return res

        req = bundle["request"]
        if name == "query_performance":
            res = query_performance(self.store, req, scope_id=args.get("scope_id"), ad_id=args.get("ad_id"))
            _merge_query_performance(tool_outputs, req, res)
        elif name == "get_ab_test":
            res = get_ab_test(self.store, req)
            tool_outputs["get_ab_test"] = res
        elif name == "get_video_segments":
            try:
                ad_id_arg = args["ad_id"]
                case_scope_ids = {s["scope_id"] for s in bundle["scopes"]["case_scopes"]}
                res = get_video_segments(
                    self.store,
                    ad_id=ad_id_arg,
                    as_of=req["as_of"],
                    scope_id=args.get("scope_id"),
                    case_scope_ids=case_scope_ids,
                )
                tool_outputs.setdefault("get_video_segments", {})[f"{ad_id_arg}:{args.get('scope_id') or 'all'}"] = res
            except (KeyError, TypeError, ValueError) as exc:
                res = {"error": f"Invalid get_video_segments arguments: {exc}"}
        elif name == "inspect_creative":
            try:
                ad_id_arg = args["ad_id"]
                res = inspect_creative(
                    self.store,
                    ad_id=ad_id_arg,
                    question=args.get("question"),
                    llm_client=self.llm if args.get("question") else None,
                    case_id=req["case_id"],
                )
                tool_outputs.setdefault("inspect_creative", {})[ad_id_arg] = res
            except (KeyError, TypeError, ValueError) as exc:
                res = {"error": f"Invalid inspect_creative arguments: {exc}"}
        elif name == "peer_benchmark":
            res = peer_benchmark(self.store, req)
            tool_outputs["peer_benchmark"] = res
        elif name == "calc":
            res = _execute_calc(args, req)
            tool_outputs.setdefault("calc", []).append({"args": args, "result": res})
        elif name == "validate_plan":
            plan_arg = args.get("plan")
            if not isinstance(plan_arg, dict):
                res = {"error": "Invalid validate_plan arguments: `plan` must be a JSON object"}
            else:
                res = validate_plan(plan_arg, bundle, ledger=ledger)
        else:
            res = {"error": f"Unknown tool: {name}"}

        ledger.record_tool_call(name, args, res)
        return res

    def _run_evidence_loop(
        self,
        case_id: str,
        bundle: dict[str, Any],
        ledger: EvidenceLedger,
        tool_outputs: dict[str, Any],
        messages: list[dict[str, Any]],
    ) -> dict[str, Any]:
        for _turn in range(5):
            resp = self.llm.chat(
                stage="planner",
                messages=messages,
                tools=TOOL_SCHEMAS,
                json_mode=False,
                case_id=case_id,
            )
            if resp.get("tool_calls"):
                messages.append(
                    {
                        "role": "assistant",
                        "content": resp.get("content") or "",
                        "tool_calls": resp["tool_calls"],
                        **({"raw_parts": resp["raw_parts"]} if resp.get("raw_parts") else {}),
                    }
                )
                for tc in resp["tool_calls"]:
                    out = self._execute_tool(
                        tc["name"], tc.get("arguments") or {}, bundle, ledger, tool_outputs
                    )
                    compact_out = _compact_tool_result_for_llm(tc["name"], out)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "name": tc["name"],
                            "content": json.dumps(compact_out, ensure_ascii=False, separators=(",", ":")),
                        }
                    )
                continue

            if not resp.get("content"):
                break
            try:
                return parse_json_response(resp["content"])
            except (json.JSONDecodeError, ValueError):
                messages.append({"role": "assistant", "content": resp["content"]})
                messages.append(
                    {
                        "role": "user",
                        "content": "Return ONLY a valid single JSON object matching the required output schema.",
                    }
                )

        # Force final structured synthesis without tools using clean evidence summary
        synth_messages = [
            messages[0],
            messages[1],
            {
                "role": "user",
                "content": (
                    "Retrieved tool evidence:\n"
                    + json.dumps(_compact_tool_outputs_dict(tool_outputs), ensure_ascii=False, separators=(",", ":"))
                    + "\n\nOutput ONLY a single valid JSON object matching the required output schema."
                ),
            },
        ]
        for _attempt in range(2):
            resp = self.llm.chat(
                stage="planner",
                messages=synth_messages,
                tools=None,
                json_mode=True,
                case_id=case_id,
            )
            try:
                return parse_json_response(resp["content"])
            except (json.JSONDecodeError, ValueError) as exc:
                synth_messages.append({"role": "assistant", "content": resp.get("content") or ""})
                synth_messages.append(
                    {
                        "role": "user",
                        "content": f"Your output was not valid JSON ({exc}). Return ONLY the raw JSON object, no prose.",
                    }
                )
        return parse_json_response(resp["content"])

    def _run_critic_loop(
        self,
        case_id: str,
        bundle: dict[str, Any],
        ledger: EvidenceLedger,
        tool_outputs: dict[str, Any],
        messages: list[dict[str, Any]],
        plan: dict[str, Any],
        val_res: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
        critic_history: list[dict[str, Any]] = []
        risk_flags = detect_risk_flags(plan, bundle, tool_outputs, val_res, repaired=False)
        if not risk_flags:
            return plan, val_res, critic_history

        rev_messages = [
            messages[0],
            messages[1],
            {
                "role": "user",
                "content": "Retrieved tool evidence:\n"
                + json.dumps(_compact_tool_outputs_dict(tool_outputs), ensure_ascii=False, separators=(",", ":")),
            },
        ]
        for _critic_iter in range(1):
            critique = run_critic(self.llm, bundle, tool_outputs, plan, risk_flags)
            critic_history.append(critique)
            if critique.get("approved") is True and not critique.get("issues"):
                break
            if critique.get("error"):
                break
            rev_messages.append({"role": "assistant", "content": json.dumps(plan, ensure_ascii=False)})
            rev_messages.append(
                {
                    "role": "user",
                    "content": (
                        "An independent QA critic flagged these issues in your plan:\n"
                        + json.dumps(critique.get("issues") or [], ensure_ascii=False)
                        + "\nFix any valid issues using the ledger facts and return ONLY the corrected plan JSON."
                    ),
                }
            )
            rev = self.llm.chat(
                stage="planner",
                messages=rev_messages,
                tools=None,
                json_mode=True,
                case_id=case_id,
            )
            try:
                plan = ledger.hydrate_plan_from_ledger(parse_json_response(rev["content"]))
                val_res = validate_plan(plan, bundle, ledger=ledger)
            except (json.JSONDecodeError, ValueError) as exc:
                critic_history.append({"approved": False, "error": True, "issues": [f"Revision parse error: {exc}"]})
                break
        return plan, val_res, critic_history

    def _run_repair_loop(
        self,
        case_id: str,
        bundle: dict[str, Any],
        ledger: EvidenceLedger,
        tool_outputs: dict[str, Any],
        messages: list[dict[str, Any]],
        plan: dict[str, Any],
        val_res: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], bool]:
        repaired = False
        repair_history: list[dict[str, Any]] = []
        evidence_msg = {
            "role": "user",
            "content": "Retrieved tool evidence:\n"
            + json.dumps(_compact_tool_outputs_dict(tool_outputs), ensure_ascii=False, separators=(",", ":")),
        }
        repair_messages = [
            messages[0],
            messages[1],
            evidence_msg,
        ]
        for _rep_iter in range(2):
            if val_res["valid"]:
                break
            repaired = True
            repair_history.append(val_res)
            repair_prompt = (
                "Your plan failed deterministic validation with these errors:\n"
                + json.dumps(val_res["errors"], ensure_ascii=False)
                + "\nIf a scope or ad_limit has cap $0.0, is ineligible, or fails secondary limits, remove its allocation and move that amount to unallocated_budget_usd so sum(allocations) + unallocated_budget_usd == budget_usd."
                + "\nValid source_ids in ledger: "
                + json.dumps(sorted(ledger.valid_sources.keys()))
                + "\nFix ALL errors and return ONLY the repaired plan JSON."
            )
            repair_messages.append({"role": "assistant", "content": json.dumps(plan, ensure_ascii=False)})
            repair_messages.append({"role": "user", "content": repair_prompt})
            rep_resp = self.llm.chat(
                stage="repair",
                messages=repair_messages,
                tools=None,
                json_mode=True,
                case_id=case_id,
            )
            try:
                plan = ledger.hydrate_plan_from_ledger(parse_json_response(rep_resp["content"]))
                val_res = validate_plan(plan, bundle, ledger=ledger)
            except (json.JSONDecodeError, ValueError) as exc:
                repair_history.append({"valid": False, "errors": [f"Repair JSON parse error: {exc}"], "warnings": []})
                repair_messages.append({"role": "assistant", "content": rep_resp.get("content") or ""})
                repair_messages.append(
                    {"role": "user", "content": f"Your repair output was not valid JSON ({exc}). Return ONLY raw JSON."}
                )
        return plan, val_res, repair_history, repaired

    def _prefetch_and_synthesize_fast(
        self,
        case_id: str,
        bundle: dict[str, Any],
        ledger: EvidenceLedger,
        tool_outputs: dict[str, Any],
        messages: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Deterministically pre-fetch all as_of-gated tools and synthesize in 1 LLM call."""
        self._execute_tool("query_performance", {}, bundle, ledger, tool_outputs)
        self._execute_tool("get_ab_test", {}, bundle, ledger, tool_outputs)
        self._execute_tool("peer_benchmark", {}, bundle, ledger, tool_outputs)
        for ad in bundle["campaign_ads"]:
            ad_id = ad["ad_id"]
            self._execute_tool("inspect_creative", {"ad_id": ad_id}, bundle, ledger, tool_outputs)
            media_path = str(ad.get("media_path") or "").lower()
            if any(ext in media_path for ext in (".mp4", ".mov", ".webm", ".avi")):
                self._execute_tool("get_video_segments", {"ad_id": ad_id}, bundle, ledger, tool_outputs)

        fast_messages = [
            messages[0],
            {
                "role": "user",
                "content": (
                    messages[1]["content"]
                    + "\n\nPre-fetched as_of-gated tool evidence:\n"
                    + json.dumps(_compact_tool_outputs_dict(tool_outputs), ensure_ascii=False, separators=(",", ":"))
                    + "\n\nAll relevant evidence is above. Output ONLY the final plan JSON."
                ),
            },
        ]
        synth = self.llm.chat(
            stage="planner",
            messages=fast_messages,
            tools=None,
            json_mode=True,
            case_id=case_id,
        )
        try:
            return parse_json_response(synth["content"])
        except (json.JSONDecodeError, ValueError) as exc:
            retry_messages = fast_messages + [
                {"role": "assistant", "content": synth.get("content") or ""},
                {"role": "user", "content": f"Your output was not valid JSON ({exc}). Return ONLY valid raw JSON."},
            ]
            retry = self.llm.chat(
                stage="repair",
                messages=retry_messages,
                tools=None,
                json_mode=True,
                case_id=case_id,
            )
            try:
                return parse_json_response(retry["content"])
            except (json.JSONDecodeError, ValueError):
                return {}

    def run_case(
        self,
        case_id: str,
        csv_filename: str = "marketing_requests.csv",
        force: bool = False,
        fast_mode: bool = False,
    ) -> dict[str, Any]:
        trace_path = (self.traces_dir / f"{case_id}.json").resolve()
        if not trace_path.is_relative_to(self.traces_dir.resolve()):
            raise ValueError(f"Unsafe case_id trace path: {case_id!r}")
        if not force and trace_path.exists():
            try:
                existing = json.loads(trace_path.read_text(encoding="utf-8"))
                if isinstance(existing, dict) and (existing.get("validator_result") or {}).get("valid"):
                    return existing
            except (json.JSONDecodeError, OSError):
                pass

        bundle = self.store.build_baseline_bundle(case_id, csv_filename=csv_filename)
        ledger = EvidenceLedger(bundle)
        tool_outputs: dict[str, Any] = {}
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": PLANNER_SYSTEM},
            {
                "role": "user",
                "content": (
                    "Baseline Bundle:\n"
                    + json.dumps(_compact_bundle_for_prompt(bundle), ensure_ascii=False, separators=(",", ":"))
                    + "\n\nInvestigate with tools as needed, then output the final plan JSON."
                ),
            },
        ]

        if fast_mode:
            raw_plan = self._prefetch_and_synthesize_fast(case_id, bundle, ledger, tool_outputs, messages)
        else:
            raw_plan = self._run_evidence_loop(case_id, bundle, ledger, tool_outputs, messages)
        plan = ledger.hydrate_plan_from_ledger(raw_plan)
        val_res = validate_plan(plan, bundle, ledger=ledger)
        if fast_mode:
            critic_history = []
        else:
            plan, val_res, critic_history = self._run_critic_loop(
                case_id, bundle, ledger, tool_outputs, messages, plan, val_res
            )
        plan, val_res, repair_history, repaired = self._run_repair_loop(
            case_id, bundle, ledger, tool_outputs, messages, plan, val_res
        )
        risk_flags = detect_risk_flags(plan, bundle, tool_outputs, val_res, repaired=repaired)

        trace = {
            "case_id": case_id,
            "campaign_id": bundle["request"]["campaign_id"],
            "as_of": bundle["request"]["as_of"],
            "tools_invoked": ledger.tools_invoked,
            "valid_source_ids": sorted(ledger.valid_sources.keys()),
            "risk_flags": risk_flags,
            "critic_history": critic_history,
            "repair_history": repair_history,
            "repaired": repaired,
            "validator_result": val_res,
            "plan": plan,
        }
        tmp_path = trace_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp_path.replace(trace_path)
        return trace
