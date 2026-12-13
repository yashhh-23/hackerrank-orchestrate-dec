"""Independent evaluator for all scored traces and output.csv."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.llm import LLMClient
from evaluation.checks.anti_hardcode import run_anti_hardcoding_lint
from evaluation.checks.hard_checks import EXPECTED_HEADER, RawGroundTruth, run_hard_checks_on_case
from evaluation.checks.negative_evidence import audit_negative_evidence_and_retrieval
from evaluation.judge.llm_judge import run_llm_judge, run_scoped_vlm_recheck
from evaluation.usage_report import build_usage_report


def _load_output_csv(out_path: Path, expected_ids: set[str]) -> tuple[bool, dict[str, dict[str, Any]]]:
    raw_bytes = out_path.read_bytes()
    lf_ok = b"\r\n" not in raw_bytes
    with out_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        header = list(reader.fieldnames or [])
        all_rows = list(reader)

    duplicate_ids: list[str] = []
    out_rows: dict[str, dict[str, Any]] = {}
    for r in all_rows:
        cid_r = r.get("case_id", "")
        if cid_r in out_rows:
            duplicate_ids.append(cid_r)
        out_rows[cid_r] = r

    extra_ids = sorted(set(out_rows.keys()) - expected_ids)
    header_ok = header == EXPECTED_HEADER and lf_ok and not duplicate_ids and not extra_ids
    return header_ok, out_rows


def _evaluate_case(
    gt: RawGroundTruth,
    req: dict[str, Any],
    row: dict[str, Any] | None,
    traces_dir: Path,
    cards_dir: Path,
    vlm_cache_dir: Path,
    llm: LLMClient | None,
) -> dict[str, Any]:
    cid = req["case_id"]
    if row is None:
        return {
            "case_id": cid,
            "verdict": "FAIL",
            "evidence_score": 1,
            "reasoning_score": 1,
            "decision_score": 1,
            "errors": ["Missing row in output.csv"],
            "negative_evidence_flags": [],
            "retrieval_gaps": [],
            "vlm_recheck": [],
            "judge": None,
        }

    trace_p = (traces_dir / f"{cid}.json").resolve()
    trace = None
    if trace_p.is_relative_to(traces_dir.resolve()) and trace_p.exists():
        try:
            trace = json.loads(trace_p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            trace = None

    hc = run_hard_checks_on_case(gt, req, row)
    ne = audit_negative_evidence_and_retrieval(gt, req, row, trace=trace, cards_dir=cards_dir)

    judge_res = None
    vlm_res: list[dict[str, Any]] = []
    if llm is not None:
        judge_res = run_llm_judge(llm, gt, req, row, stage="judge")
        vlm_res = run_scoped_vlm_recheck(llm, gt, row, cache_dir=vlm_cache_dir)

    vlm_failed = any(v.get("supported") is False for v in vlm_res)
    j_verdict = judge_res.get("verdict") if judge_res else None
    j_invalid = judge_res is not None and j_verdict not in ("PASS", "WARN", "FAIL")
    if not hc["passed"] or vlm_failed or j_verdict == "FAIL" or j_invalid:
        verdict = "FAIL"
    elif ne["negative_evidence_flags"] or ne["retrieval_gaps"] or j_verdict == "WARN":
        verdict = "WARN"
    else:
        verdict = "PASS"

    if not hc["passed"] or ne["retrieval_gaps"]:
        evidence_score = 1
    elif ne["negative_evidence_flags"]:
        evidence_score = 3
    else:
        evidence_score = judge_res.get("evidence_score", 1) if judge_res else 5

    fallback_score = 5 if hc["passed"] else 1
    return {
        "case_id": cid,
        "verdict": verdict,
        "evidence_score": evidence_score,
        "reasoning_score": judge_res.get("reasoning_score", 1) if judge_res else fallback_score,
        "decision_score": judge_res.get("decision_score", 1) if judge_res else fallback_score,
        "errors": hc["errors"],
        "negative_evidence_flags": ne["negative_evidence_flags"],
        "retrieval_gaps": ne["retrieval_gaps"],
        "vlm_recheck": vlm_res,
        "judge": judge_res,
    }


def _write_evaluation_reports(
    eval_dir: Path,
    results: list[dict[str, Any]],
    counts: dict[str, int],
    header_ok: bool,
    lint_res: dict[str, Any],
) -> None:
    jsonl_path = eval_dir / "evaluation.jsonl"
    with jsonl_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")

    md_lines = [
        "# Independent Campaign Agent Evaluation",
        "",
        f"- **Header Valid:** {header_ok}",
        f"- **Anti-Hardcoding Lint Passed:** {lint_res['passed']} (violations: {len(lint_res['violations'])})",
        f"- **Cases Evaluated:** {len(results)}",
        f"- **Verdicts:** PASS={counts['PASS']}, WARN={counts['WARN']}, FAIL={counts['FAIL']}",
        "",
        "| case_id | Verdict | Evidence | Reasoning | Decision | Notes / Flags |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    for r in results:
        notes = r["errors"] + r["negative_evidence_flags"] + r["retrieval_gaps"]
        if r["judge"] and r["judge"].get("notes"):
            notes.append(r["judge"]["notes"])
        note_str = "; ".join(str(x) for x in notes).replace("\n", " ").replace("|", "/")[:220]
        md_lines.append(
            f"| {r['case_id']} | {r['verdict']} | {r['evidence_score']} | {r['reasoning_score']} | {r['decision_score']} | {note_str} |"
        )
    md_lines.append("")
    (eval_dir / "evaluation.md").write_text("\n".join(md_lines), encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run independent evaluator across scored cases.")
    parser.add_argument("--requests-csv", default=str(ROOT_DIR / "dataset" / "marketing_requests.csv"))
    parser.add_argument("--output-csv", default=str(ROOT_DIR / "output.csv"))
    parser.add_argument("--traces-dir", default=str(CODE_DIR / "traces"))
    parser.add_argument("--no-llm", action="store_true", help="Skip LLM judge and VLM re-check")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    gt = RawGroundTruth(ROOT_DIR / "dataset")
    with open(args.requests_csv, "r", encoding="utf-8", newline="") as f:
        requests = list(csv.DictReader(f))
    if args.limit is not None:
        if args.limit < 0:
            raise ValueError("--limit must be non-negative")
        requests = requests[: args.limit]

    header_ok, out_rows = _load_output_csv(Path(args.output_csv), {r["case_id"] for r in requests})
    lint_res = run_anti_hardcoding_lint(CODE_DIR, ROOT_DIR / "dataset")

    traces_dir = Path(args.traces_dir)
    cards_dir = CODE_DIR / "creative_cards" / "cards"
    vlm_cache_dir = CODE_DIR / ".cache" / "vlm_recheck"

    llm = None if args.no_llm else LLMClient(usage_log_path=traces_dir / "usage_log.jsonl")
    results: list[dict[str, Any]] = []
    counts = {"PASS": 0, "WARN": 0, "FAIL": 0}

    try:
        for req in requests:
            res = _evaluate_case(gt, req, out_rows.get(req["case_id"]), traces_dir, cards_dir, vlm_cache_dir, llm)
            counts[res["verdict"]] += 1
            results.append(res)
    finally:
        if llm is not None:
            llm.close()

    eval_dir = CODE_DIR / "evaluation"
    _write_evaluation_reports(eval_dir, results, counts, header_ok, lint_res)

    build_usage_report(
        usage_log_path=traces_dir / "usage_log.jsonl",
        out_md_path=eval_dir / "usage_report.md",
        num_requests=len(requests),
    )
    print(f"Evaluated {len(results)} cases: PASS={counts['PASS']} WARN={counts['WARN']} FAIL={counts['FAIL']}")
    if not header_ok or not lint_res["passed"] or counts["FAIL"] > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
