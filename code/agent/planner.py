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


def _compact_bundle_for_prompt(bundle: dict[str, Any]) -> dict[str, Any]:
    brief = bundle["brief"]
    return {
        "request": bundle["request"],
        "brief": brief.get("parsed") or {"raw_markdown": brief.get("raw_markdown", "")},
        "case_scopes": bundle["scopes"]["case_scopes"],
        "peer_scopes_count": len(bundle["scopes"]["peer_scopes"]),
        "ad_limits": bundle["ad_limits"],
        "campaign_ads": bundle["campaign_ads"],
    }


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
            res = query_performance(
                self.store,
                req,
                scope_id=args.get("scope_id"),
                ad_id=args.get("ad_id"),
            )
            existing_qp = tool_outputs.setdefault("query_performance", {"case_id": req["case_id"], "as_of": req["as_of"], "placements": []})
            by_pair = {(p["ad_id"], p["scope_id"]): p for p in existing_qp["placements"]}
            for p in res.get("placements") or []:
                by_pair[(p["ad_id"], p["scope_id"])] = p
            existing_qp["placements"] = [by_pair[k] for k in sorted(by_pair)]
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
            try:
                action = args.get("action")
                if action == "metrics":
                    res = calc_metrics(
                        objective=args.get("objective") or req["objective"],
                        spend_usd=float(args["spend_usd"]),
                        outcomes=args.get("outcomes"),
                        outcome_value_usd=args.get("outcome_value_usd", req.get("outcome_value_usd")),
                        incentive_cost_usd=args.get("incentive_cost_usd", req.get("incentive_cost_usd")),
                    )
                elif action == "test_feasibility":
                    res = calc_test_feasibility(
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
                else:
                    res = {"error": f"Unknown calc action: {action!r}"}
            except (KeyError, TypeError, ValueError) as exc:
                res = {"error": f"Invalid calc arguments: {exc}"}
        elif name == "validate_plan":
            res = validate_plan(args.get("plan") or {}, bundle, ledger=ledger)
        else:
            res = {"error": f"Unknown tool: {name}"}

        ledger.record_tool_call(name, args, res)
        return res

    def run_case(
        self,
        case_id: str,
        csv_filename: str = "marketing_requests.csv",
        force: bool = False,
    ) -> dict[str, Any]:
        trace_path = self.traces_dir / f"{case_id}.json"
        if not force and trace_path.exists():
            existing = json.loads(trace_path.read_text(encoding="utf-8"))
            if existing.get("validator_result", {}).get("valid"):
                return existing

        # Stage 0: Deterministic Baseline Bundle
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

        # Stage 1 + 3: Evidence Loop -> Plan Synthesis
        plan: dict[str, Any] | None = None
        for _turn in range(8):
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
                    }
                )
                for tc in resp["tool_calls"]:
                    out = self._execute_tool(
                        tc["name"], tc.get("arguments") or {}, bundle, ledger, tool_outputs
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "name": tc["name"],
                            "content": json.dumps(out, ensure_ascii=False, separators=(",", ":")),
                        }
                    )
                continue

            if resp.get("content"):
                try:
                    plan = parse_json_response(resp["content"])
                    break
                except (json.JSONDecodeError, ValueError):
                    messages.append({"role": "assistant", "content": resp["content"]})
                    messages.append(
                        {
                            "role": "user",
                            "content": "Return ONLY a valid single JSON object matching the required output schema.",
                        }
                    )
            else:
                break

        if plan is None:
            # Force final structured synthesis without tools
            resp = self.llm.chat(
                stage="planner",
                messages=messages
                + [{"role": "user", "content": "Output the final plan JSON object now."}],
                tools=None,
                json_mode=True,
                case_id=case_id,
            )
            plan = parse_json_response(resp["content"])

        # Stage 5 pre-check & Stage 4 Conditional Critic (max 2 loops)
        val_res = validate_plan(plan, bundle, ledger=ledger)
        repaired = False
        critic_history: list[dict[str, Any]] = []

        risk_flags = detect_risk_flags(plan, bundle, tool_outputs, val_res, repaired=repaired)
        if risk_flags:
            for _critic_iter in range(2):
                critique = run_critic(self.llm, bundle, tool_outputs, plan, risk_flags)
                critic_history.append(critique)
                if critique.get("approved") is True and not critique.get("issues"):
                    break
                if critique.get("error"):
                    continue
                # Send critic issues back to planner for revision
                messages.append({"role": "assistant", "content": json.dumps(plan, ensure_ascii=False)})
                messages.append(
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
                    messages=messages,
                    tools=None,
                    json_mode=True,
                    case_id=case_id,
                )
                plan = parse_json_response(rev["content"])
                val_res = validate_plan(plan, bundle, ledger=ledger)

        # Stage 5: Deterministic Validator + Repair Loop (max 2 repairs)
        repair_history: list[dict[str, Any]] = []
        for _rep_iter in range(2):
            if val_res["valid"]:
                break
            repaired = True
            repair_history.append(val_res)
            repair_prompt = (
                "Your plan failed deterministic validation with these errors:\n"
                + json.dumps(val_res["errors"], ensure_ascii=False)
                + "\nValid source_ids in ledger: "
                + json.dumps(sorted(ledger.valid_sources.keys()))
                + "\nFix ALL errors and return ONLY the repaired plan JSON."
            )
            rep_resp = self.llm.chat(
                stage="repair",
                messages=messages
                + [
                    {"role": "assistant", "content": json.dumps(plan, ensure_ascii=False)},
                    {"role": "user", "content": repair_prompt},
                ],
                tools=None,
                json_mode=True,
                case_id=case_id,
            )
            plan = parse_json_response(rep_resp["content"])
            val_res = validate_plan(plan, bundle, ledger=ledger)

        if val_res["valid"]:
            plan = ledger.hydrate_plan_from_ledger(plan)
            val_res = validate_plan(plan, bundle, ledger=ledger)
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
        tmp_path.write_text(
            json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        tmp_path.replace(trace_path)
        return trace
