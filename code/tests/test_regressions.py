"""Regression tests for data correctness, NaN/Inf guards, and scoping."""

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
from agent.tools import DataStore, get_video_segments, query_performance
from agent.validator import validate_plan
from evaluation.checks.hard_checks import RawGroundTruth, run_hard_checks_on_case


def test_operational_dashboard_does_not_beat_signed_review() -> None:
    store = DataStore(dataset_dir=ROOT / "dataset")
    gt = RawGroundTruth(ROOT / "dataset")
    req = store.get_request("case_323", csv_filename="marketing_requests.csv")
    perf = query_performance(store, req)
    gt_m = gt.placement_metrics(req)
    # Every confirmed placement in query_performance must match RawGroundTruth
    for p in perf["placements"]:
        key = (p["ad_id"], p["scope_id"])
        assert key in gt_m
        assert p["primary"]["status"] == gt_m[key]["primary"]["status"]
        assert p["primary"]["value"] == gt_m[key]["primary"]["value"]


def test_incomplete_port_is_not_partial_window() -> None:
    store = DataStore(dataset_dir=ROOT / "dataset")
    req = store.get_request("case_63", csv_filename="marketing_requests.csv")
    perf = query_performance(store, req)
    statuses = {p["primary"]["status"] for p in perf["placements"]}
    assert "partial_window" not in statuses


def test_nan_rejected_by_validator_and_hard_checks() -> None:
    store = DataStore(dataset_dir=ROOT / "dataset")
    gt = RawGroundTruth(ROOT / "dataset")
    with (ROOT / "dataset" / "sample_marketing_requests.csv").open(encoding="utf-8") as f:
        req = next(csv.DictReader(f))
    cid = req["case_id"]
    bundle = store.build_baseline_bundle(cid, csv_filename="sample_marketing_requests.csv")
    ledger = EvidenceLedger(bundle)

    bad_plan = {
        "allocations_json": [],
        "unallocated_budget_usd": float("nan"),
        "decision_metrics_json": [],
        "creative_recommendations_json": [],
        "comparisons_json": [],
        "evidence_refs_json": [{"source_id": cid, "detail": "test"}],
        "rationale": "test",
    }
    res = validate_plan(bad_plan, bundle, ledger=ledger)
    assert not res["valid"]

    bad_row = {
        "case_id": cid,
        "allocations_json": "[]",
        "unallocated_budget_usd": "NaN",
        "decision_metrics_json": "[]",
        "creative_recommendations_json": "[]",
        "comparisons_json": "[]",
        "evidence_refs_json": json.dumps([{"source_id": cid, "detail": "test"}]),
        "rationale": "test",
    }
    hc = run_hard_checks_on_case(gt, req, bad_row)
    assert not hc["passed"]


def test_video_segments_scoped_to_case() -> None:
    store = DataStore(dataset_dir=ROOT / "dataset")
    req = store.get_request("case_01", csv_filename="sample_marketing_requests.csv")
    case_scopes = {s["scope_id"] for s in store.list_scopes("case_01")["case_scopes"]}
    vids = get_video_segments(store, "ad_13", req["as_of"], case_scope_ids=case_scopes)
    assert vids["deliveries"]
    for d in vids["deliveries"]:
        assert d["scope_id"] in case_scopes
