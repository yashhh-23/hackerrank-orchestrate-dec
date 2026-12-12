"""AI Regression Testing: mocked-LLM E2E parity and silent-failure regression guards."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.planner import CampaignPlanner
from agent.tools import DataStore, get_ab_test
from agent.writer import write_output_csv
from evaluation.checks.hard_checks import RawGroundTruth, run_hard_checks_on_case
from evaluation.checks.negative_evidence import audit_negative_evidence_and_retrieval


class _FakeLLM:
    """Deterministic mock LLM implementing tool loop -> plan synthesis -> critic approval."""

    def __init__(self, sample_row: dict[str, str]) -> None:
        self.sample_row = sample_row
        self.turn = 0

    def chat(self, *, stage: str, **kwargs: Any) -> dict[str, Any]:
        if stage == "critic":
            return {
                "provider": "mock_nim",
                "model": "mock-critic",
                "content": json.dumps({"approved": True, "issues": []}),
                "tool_calls": [],
            }
        self.turn += 1
        if self.turn == 1:
            return {
                "provider": "mock_google",
                "model": "mock-planner",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "name": "query_performance", "arguments": {}},
                    {"id": "c2", "name": "get_ab_test", "arguments": {}},
                    {"id": "c3", "name": "get_video_segments", "arguments": {"ad_id": "ad_13"}},
                ],
            }
        plan = {
            "allocations_json": json.loads(self.sample_row["allocations_json"]),
            "unallocated_budget_usd": float(self.sample_row["unallocated_budget_usd"]),
            "decision_metrics_json": json.loads(self.sample_row["decision_metrics_json"]),
            "creative_recommendations_json": json.loads(self.sample_row["creative_recommendations_json"]),
            "comparisons_json": json.loads(self.sample_row["comparisons_json"]),
            "evidence_refs_json": [{"source_id": self.sample_row["case_id"], "detail": "Baseline request"}],
            "rationale": self.sample_row["rationale"],
        }
        return {
            "provider": "mock_google",
            "model": "mock-planner",
            "content": json.dumps(plan),
            "tool_calls": [],
        }


def test_e2e_mocked_planner_to_independent_evaluator(tmp_path: Path) -> None:
    store = DataStore(dataset_dir=ROOT / "dataset")
    gt = RawGroundTruth(ROOT / "dataset")
    with (ROOT / "dataset" / "sample_marketing_requests.csv").open(encoding="utf-8") as f:
        req = next(csv.DictReader(f))
    cid = req["case_id"]
    with (ROOT / "dataset" / "sample_output.csv").open(encoding="utf-8") as f:
        sample_row = next(r for r in csv.DictReader(f) if r["case_id"] == cid)

    planner = CampaignPlanner(store=store, llm=_FakeLLM(sample_row), traces_dir=tmp_path / "traces")
    trace = planner.run_case(cid, csv_filename="sample_marketing_requests.csv", force=True)
    assert trace["validator_result"]["valid"], trace["validator_result"]["errors"]

    out_csv = tmp_path / "output.csv"
    write_output_csv({cid: trace["plan"]}, [cid], out_csv)
    with out_csv.open(encoding="utf-8") as f:
        out_row = next(csv.DictReader(f))

    hc = run_hard_checks_on_case(gt, req, out_row)
    assert hc["passed"], hc["errors"]
    ne = audit_negative_evidence_and_retrieval(
        gt, req, out_row, trace=trace, cards_dir=CODE_DIR / "creative_cards" / "cards"
    )
    assert ne["passed"], ne


def test_malformed_tool_args_rejected_in_execute_tool(tmp_path: Path) -> None:
    store = DataStore(dataset_dir=ROOT / "dataset")
    bundle = store.build_baseline_bundle("case_01", csv_filename="sample_marketing_requests.csv")
    from agent.ledger import EvidenceLedger

    ledger = EvidenceLedger(bundle)
    planner = CampaignPlanner(store=store, llm=None, traces_dir=tmp_path / "traces")
    res = planner._execute_tool(
        "calc",
        {"_malformed_json": True, "_raw": "{bad"},
        bundle,
        ledger,
        {},
    )
    assert "error" in res
    assert ledger.tools_invoked[-1]["ok"] is False

    res2 = planner._execute_tool("calc", {"action": "typo_action"}, bundle, ledger, {})
    assert "error" in res2


def test_get_ab_test_excludes_partial_future_comparisons() -> None:
    store = DataStore(dataset_dir=ROOT / "dataset")
    req = store.get_request("case_01", csv_filename="sample_marketing_requests.csv")
    # At a date before ab-test_01 reported_on (2026-06-03), no ab_test should be returned
    early_req = dict(req, as_of="2026-05-27")
    ab = get_ab_test(store, early_req)
    assert ab["ab_tests"] == []
