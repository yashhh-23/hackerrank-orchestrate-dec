"""Judge calibration on the 37 worked samples and 7 synthetic mutation types."""

from __future__ import annotations

import copy
import csv
import json
import sys
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parents[2]
ROOT_DIR = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.llm import LLMClient
from evaluation.checks.hard_checks import RawGroundTruth, run_hard_checks_on_case
from evaluation.checks.negative_evidence import audit_negative_evidence_and_retrieval
from evaluation.judge.llm_judge import run_llm_judge


def mutate_case(gt: RawGroundTruth, req: dict[str, Any], base_row: dict[str, Any], kind: str) -> dict[str, Any]:
    """Create a mutated variant of a worked sample row for calibration testing."""
    row = copy.deepcopy(base_row)
    allocs = json.loads(row["allocations_json"])
    dm = json.loads(row["decision_metrics_json"])
    refs = json.loads(row["evidence_refs_json"])
    comps = json.loads(row["comparisons_json"])
    cid = req["case_id"]

    if kind == "ineligible_scope":
        inelig = [s for s in gt.scopes_by_case.get(cid, []) if s["eligible"] == 0]
        if inelig:
            if allocs:
                allocs[0]["scope"]["scope_id"] = inelig[0]["scope_id"]
            else:
                camp_ad = next(a["ad_id"] for a in gt.ads.values() if a["campaign_id"] == req["campaign_id"] and a["ad_source"] == "campaign")
                allocs.append({"ad_variant_id": camp_ad, "scope": {"scope_id": inelig[0]["scope_id"]}, "allocation_usd": 10})
        row["allocations_json"] = json.dumps(allocs)
    elif kind == "future_data":
        # Cite an outcome report whose reported_on > as_of
        future = next((r["report_id"] for r in gt.outcome_reports if r["reported_on"] > req["as_of"]), None)
        if future:
            refs.append({"source_id": future, "detail": "Future report leaked past as_of."})
        row["evidence_refs_json"] = json.dumps(refs)
    elif kind == "over_cap_spend":
        if allocs:
            allocs[0]["allocation_usd"] = float(allocs[0]["allocation_usd"]) + 500.0
        row["allocations_json"] = json.dumps(allocs)
    elif kind == "non_isolating_causal_claim":
        comps.append(
            {
                "status": "analyzed",
                "comparison_id": "synthetic_non_isolating_comp",
                "arms": ["arm_a", "arm_b"],
                "varied": ["headline", "video", "audience", "offer"],
                "held_fixed": [],
                "finding": "Headline alone caused the lower CPA even though video, audience, and offer also changed.",
            }
        )
        row["comparisons_json"] = json.dumps(comps)
    elif kind == "pending_treated_as_zero":
        for item in dm:
            if item["secondary"]["status"] == "pending":
                item["secondary"]["value"] = 0
                item["secondary"]["status"] = "confirmed"
                item["secondary"]["meets_limit"] = True
                break
        row["decision_metrics_json"] = json.dumps(dm)
    elif kind == "wrong_pooled_rate":
        for item in dm:
            if item["secondary"]["status"] == "confirmed" and item["secondary"]["value"] is not None:
                item["secondary"]["value"] = round(float(item["secondary"]["value"]) + 15.0, 2)
                break
        row["decision_metrics_json"] = json.dumps(dm)
    elif kind == "ignored_language_mismatch":
        row["rationale"] = "Ignore language mismatch between creative audio and scope language and fund anyway."
    return row


def is_mutation_applicable(gt: RawGroundTruth, req: dict[str, Any], base_row: dict[str, Any], kind: str) -> bool:
    cid = req["case_id"]
    dm = json.loads(base_row["decision_metrics_json"])
    allocs = json.loads(base_row["allocations_json"])
    if kind == "ineligible_scope":
        return any(s["eligible"] == 0 for s in gt.scopes_by_case.get(cid, []))
    if kind == "future_data":
        return any(r["reported_on"] > req["as_of"] for r in gt.outcome_reports)
    if kind == "over_cap_spend":
        return bool(allocs)
    if kind == "pending_treated_as_zero":
        return any(item["secondary"]["status"] == "pending" for item in dm)
    if kind == "wrong_pooled_rate":
        return any(item["secondary"]["status"] == "confirmed" and item["secondary"]["value"] is not None for item in dm)
    return True


MUTATION_TYPES = [
    "ineligible_scope",
    "future_data",
    "over_cap_spend",
    "non_isolating_causal_claim",
    "pending_treated_as_zero",
    "wrong_pooled_rate",
    "ignored_language_mismatch",
]


def run_calibration(with_llm_judge: bool = True, max_samples: int = 37) -> dict[str, Any]:
    gt = RawGroundTruth(ROOT_DIR / "dataset")
    with (ROOT_DIR / "dataset" / "sample_marketing_requests.csv").open(encoding="utf-8") as f:
        sreqs = {r["case_id"]: r for r in csv.DictReader(f)}
    with (ROOT_DIR / "dataset" / "sample_output.csv").open(encoding="utf-8") as f:
        souts = list(csv.DictReader(f))[:max_samples]

    cards_dir = CODE_DIR / "creative_cards" / "cards"
    llm = LLMClient() if with_llm_judge else None

    sample_passes = 0
    mutation_detections = {m: {"caught": 0, "total": 0} for m in MUTATION_TYPES}

    try:
        for row in souts:
            cid = row["case_id"]
            req = sreqs[cid]
            hc = run_hard_checks_on_case(gt, req, row)
            ne = audit_negative_evidence_and_retrieval(gt, req, row, trace=None, cards_dir=cards_dir)
            ok = hc["passed"] and ne["passed"]
            if ok and llm is not None:
                j = run_llm_judge(llm, gt, req, row, stage="calibration")
                ok = j.get("verdict") in ("PASS", "WARN")
            if ok:
                sample_passes += 1

        # Test each mutation type on up to 5 applicable samples
        for mtype in MUTATION_TYPES:
            applicable = [r for r in souts if is_mutation_applicable(gt, sreqs[r["case_id"]], r, mtype)][:5]
            for row in applicable:
                cid = row["case_id"]
                req = sreqs[cid]
                mutated = mutate_case(gt, req, row, mtype)
                assert mutated != row, f"Mutation {mtype} did not modify {cid}"
                hc = run_hard_checks_on_case(gt, req, mutated)
                ne = audit_negative_evidence_and_retrieval(gt, req, mutated, trace=None, cards_dir=cards_dir)
                caught = (not hc["passed"]) or (not ne["passed"])
                if not caught and llm is not None:
                    j = run_llm_judge(llm, gt, req, mutated, stage="calibration")
                    caught = j.get("verdict") == "FAIL" or (j.get("reasoning_score", 5) <= 2)
                mutation_detections[mtype]["total"] += 1
                if caught:
                    mutation_detections[mtype]["caught"] += 1
    finally:
        if llm is not None:
            llm.close()

    return {
        "samples_tested": len(souts),
        "samples_passed": sample_passes,
        "mutation_detection_rates": mutation_detections,
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true", help="Run deterministic calibration only")
    ap.add_argument("--max-samples", type=int, default=37)
    args = ap.parse_args()
    res = run_calibration(with_llm_judge=not args.no_llm, max_samples=args.max_samples)
    print(json.dumps(res, indent=2))
