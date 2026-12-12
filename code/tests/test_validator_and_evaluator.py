"""Unit tests for validator, CSV writer, calc, and independent evaluator."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.ledger import EvidenceLedger
from agent.tools import DataStore, calc_test_feasibility, get_ab_test, query_performance
from agent.validator import validate_plan
from agent.writer import OUTPUT_COLUMNS, write_output_csv
from evaluation.checks.anti_hardcode import run_anti_hardcoding_lint
from evaluation.checks.hard_checks import RawGroundTruth, run_hard_checks_on_case


def test_validator_and_writer_on_sample_row(tmp_path: Path) -> None:
    store = DataStore(dataset_dir=ROOT / "dataset")
    with (ROOT / "dataset" / "sample_marketing_requests.csv").open(encoding="utf-8") as f:
        first_req = next(csv.DictReader(f))
    cid = first_req["case_id"]
    with (ROOT / "dataset" / "sample_output.csv").open(encoding="utf-8") as f:
        sample_row = next(r for r in csv.DictReader(f) if r["case_id"] == cid)

    bundle = store.build_baseline_bundle(cid, csv_filename="sample_marketing_requests.csv")
    ledger = EvidenceLedger(bundle)
    perf = query_performance(store, bundle["request"])
    ledger.record_tool_call("query_performance", {}, perf)
    ab = get_ab_test(store, bundle["request"])
    ledger.record_tool_call("get_ab_test", {}, ab)

    plan = {
        "allocations_json": json.loads(sample_row["allocations_json"]),
        "unallocated_budget_usd": float(sample_row["unallocated_budget_usd"]),
        "decision_metrics_json": json.loads(sample_row["decision_metrics_json"]),
        "creative_recommendations_json": json.loads(sample_row["creative_recommendations_json"]),
        "comparisons_json": json.loads(sample_row["comparisons_json"]),
        "evidence_refs_json": [
            {"source_id": cid, "detail": "Request baseline"},
        ],
        "rationale": sample_row["rationale"],
    }
    res = validate_plan(plan, bundle, ledger=ledger)
    assert res["valid"], res["errors"]

    out_csv = tmp_path / "out.csv"
    write_output_csv({cid: plan}, [cid], out_csv)
    raw_bytes = out_csv.read_bytes()
    assert b"\r\n" not in raw_bytes
    with out_csv.open(encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        assert header == OUTPUT_COLUMNS


def test_calc_test_feasibility() -> None:
    res = calc_test_feasibility(
        request_budget_usd=200,
        allocated_usd=100,
        arm1_cost_usd=40,
        arm2_cost_usd=40,
        one_time_fee_usd=10,
        delivery_days=2,
        reporting_lag_days=3,
        as_of="2026-06-01",
        test_deadline="2026-06-07",
    )
    assert res["estimated_cost_usd"] == 90.0
    assert res["available_for_test_usd"] == 100.0
    assert res["fits_budget"] is True
    assert res["fits_deadline"] is True


def test_anti_hardcoding_lint_clean() -> None:
    res = run_anti_hardcoding_lint(CODE_DIR, ROOT / "dataset")
    assert res["passed"], res["violations"]


def test_independent_hard_checks_on_all_37_samples() -> None:
    gt = RawGroundTruth(ROOT / "dataset")
    with (ROOT / "dataset" / "sample_marketing_requests.csv").open(encoding="utf-8") as f:
        sreqs = {r["case_id"]: r for r in csv.DictReader(f)}
    with (ROOT / "dataset" / "sample_output.csv").open(encoding="utf-8") as f:
        souts = list(csv.DictReader(f))
    for row in souts:
        hc = run_hard_checks_on_case(gt, sreqs[row["case_id"]], row)
        assert hc["passed"], f"{row['case_id']}: {hc['errors']}"
