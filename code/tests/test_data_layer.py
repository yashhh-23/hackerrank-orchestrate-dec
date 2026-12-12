"""Verification of as_of-gated DataStore and performance tools against all 37 sample plans."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.tools import DataStore, query_performance, get_ab_test, get_video_segments


def test_37_samples_metrics_and_limits() -> None:
    store = DataStore(dataset_dir=ROOT / "dataset")
    sample_reqs = {
        r["case_id"]: r for r in store.load_requests("sample_marketing_requests.csv")
    }
    with (ROOT / "dataset" / "sample_output.csv").open("r", encoding="utf-8", newline="") as f:
        sample_outs = list(csv.DictReader(f))

    assert len(sample_outs) == 37

    for out in sample_outs:
        cid = out["case_id"]
        req = sample_reqs[cid]
        perf = query_performance(store, req)
        by_pair = {(p["ad_id"], p["scope_id"]): p for p in perf["placements"]}

        # Check every decision_metric in worked sample against our deterministic tool
        dm_list = json.loads(out["decision_metrics_json"])
        for item in dm_list:
            ad_id = item["ad_variant_id"]
            sid = item["scope"]["scope_id"]
            assert (ad_id, sid) in by_pair, f"{cid}: missing ({ad_id}, {sid}) in query_performance"
            got = by_pair[(ad_id, sid)]

            exp_p = item["primary"]
            got_p = got["primary"]
            assert got_p["status"] == exp_p["status"], (
                f"{cid} ({ad_id}, {sid}) primary status: got {got_p['status']} != {exp_p['status']}"
            )
            if exp_p["value"] is not None:
                assert got_p["value"] is not None
                assert abs(float(got_p["value"]) - float(exp_p["value"])) <= 0.02, (
                    f"{cid} ({ad_id}, {sid}) primary value: got {got_p['value']} != {exp_p['value']}"
                )

            exp_s = item["secondary"]
            got_s = got["secondary"]
            assert got_s["status"] == exp_s["status"], (
                f"{cid} ({ad_id}, {sid}) secondary status: got {got_s['status']} != {exp_s['status']}"
            )
            assert got_s["meets_limit"] == exp_s["meets_limit"], (
                f"{cid} ({ad_id}, {sid}) meets_limit: got {got_s['meets_limit']} != {exp_s['meets_limit']}"
            )
            if exp_s["value"] is not None:
                assert got_s["value"] is not None
                assert abs(float(got_s["value"]) - float(exp_s["value"])) <= 0.02, (
                    f"{cid} ({ad_id}, {sid}) secondary value: got {got_s['value']} != {exp_s['value']}"
                )

        # Check allocations respect scope eligibility, scope cap, and ad_limits at as_of
        limits_map = {
            (l["scope_id"], l["ad_id"]): l
            for l in store.get_ad_limits(cid, req["as_of"])
        }
        scopes_map = {s["scope_id"]: s for s in store.list_scopes(cid)["case_scopes"]}
        allocs = json.loads(out["allocations_json"])
        for a in allocs:
            sid = a["scope"]["scope_id"]
            ad_id = a["ad_variant_id"]
            amt = float(a["allocation_usd"])
            assert scopes_map[sid]["eligible"] == 1
            if scopes_map[sid]["max_spend_usd"] is not None:
                assert amt <= float(scopes_map[sid]["max_spend_usd"]) + 1e-6
            if (sid, ad_id) in limits_map:
                lim = limits_map[(sid, ad_id)]
                assert amt <= float(lim["max_spend_usd"]) + 1e-6
                if lim["remaining_capacity"] == 0:
                    assert amt == 0


def test_ab_test_and_video_segments_case_01() -> None:
    store = DataStore(dataset_dir=ROOT / "dataset")
    req = store.get_request("case_01", csv_filename="sample_marketing_requests.csv")
    ab = get_ab_test(store, req)
    assert len(ab["ab_tests"]) == 1
    assert ab["ab_tests"][0]["comparison_id"] == "ab-test_01"
    vids = get_video_segments(store, "ad_13", req["as_of"])
    assert any(
        seg["time_range"] == "00:03–00:04"
        for d in vids["deliveries"]
        for seg in d["segments"]
    )
