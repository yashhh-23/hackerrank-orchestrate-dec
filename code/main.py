"""Entry point: python3 code/main.py -> ../output.csv (or repo root output.csv)."""

from __future__ import annotations

import argparse
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
ROOT_DIR = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.llm import LLMClient
from agent.planner import CampaignPlanner
from agent.tools.data_layer import DataStore
from agent.writer import write_output_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Run marketing budget allocation agent.")
    parser.add_argument("--csv", default="marketing_requests.csv", help="Input requests CSV inside dataset/ or path")
    parser.add_argument("--out", default=str(ROOT_DIR / "output.csv"), help="Output CSV path")
    parser.add_argument("--limit", type=int, default=None, help="Run only first N requests")
    parser.add_argument("--case-ids", default="", help="Comma-separated case_ids to run")
    parser.add_argument("--force", action="store_true", help="Ignore existing trace checkpoints")
    parser.add_argument("--workers", type=int, default=10, help="Concurrent worker threads (default 10)")
    parser.add_argument("--fast", action="store_true", help="Pre-fetch evidence deterministically and synthesize in 1 LLM call")
    parser.add_argument("--traces-dir", default=str(CODE_DIR / "traces"), help="Trace checkpoint directory")
    args = parser.parse_args()

    store = DataStore(dataset_dir=ROOT_DIR / "dataset")
    requests = store.load_requests(args.csv)
    if args.case_ids:
        wanted = {c.strip() for c in args.case_ids.split(",") if c.strip()}
        available = {r["case_id"] for r in requests}
        missing = sorted(wanted - available)
        if missing:
            raise ValueError(f"Unknown --case-ids: {missing}")
        requests = [r for r in requests if r["case_id"] in wanted]
    if args.limit is not None:
        if args.limit < 0:
            raise ValueError("--limit must be non-negative")
        requests = requests[: args.limit]

    traces_dir = Path(args.traces_dir)
    plans_by_case: dict[str, dict] = {}
    ordered_ids = [r["case_id"] for r in requests]

    invalid_cases: list[str] = []
    print_lock = threading.Lock()
    total = len(requests)
    with LLMClient(usage_log_path=traces_dir / "usage_log.jsonl") as llm:
        planner = CampaignPlanner(store=store, llm=llm, traces_dir=traces_dir)

        def _run_one(req: dict) -> tuple[str, dict]:
            cid = req["case_id"]
            trace = planner.run_case(cid, csv_filename=args.csv, force=args.force, fast_mode=args.fast)
            return cid, trace

        done_count = 0
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = {pool.submit(_run_one, req): req["case_id"] for req in requests}
            for fut in as_completed(futures):
                cid, trace = fut.result()
                done_count += 1
                plans_by_case[cid] = trace["plan"]
                valid = trace["validator_result"]["valid"]
                if not valid:
                    invalid_cases.append(cid)
                status = "VALID" if valid else f"INVALID: {trace['validator_result']['errors']}"
                with print_lock:
                    print(f"[{done_count}/{total}] {cid}: {status} (risk_flags={trace['risk_flags']})")

    out_path = write_output_csv(plans_by_case, ordered_ids, args.out)
    print(f"Wrote {len(ordered_ids)} plans to {out_path}")
    if invalid_cases:
        print(f"ERROR: {len(invalid_cases)} cases failed validation: {invalid_cases}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
