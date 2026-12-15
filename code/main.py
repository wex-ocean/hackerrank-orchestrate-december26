"""CLI entry point for generating campaign budget allocation plans."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent import CampaignAgent
from schemas import CasePlan, OUTPUT_CSV_COLUMNS
from tools import DatasetRepository


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the campaign budget allocation agent and generate output CSV."
    )
    parser.add_argument(
        "--input",
        default="dataset/marketing_requests.csv",
        help="Path to input marketing requests CSV.",
    )
    parser.add_argument(
        "--output",
        default="output.csv",
        help="Path to output CSV.",
    )
    parser.add_argument(
        "--dataset-dir",
        default="dataset",
        help="Directory containing campaign_briefs/, media/, and SQLite databases.",
    )
    parser.add_argument(
        "--model",
        default="gemini-3.1-flash-lite",
        help="Gemini model name for decision reasoning.",
    )
    parser.add_argument(
        "--vision-model",
        default=None,
        help="Optional Gemini model name for multimodal image/video inspection (defaults to --model).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of requests to process.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=5,
        help="Number of requests to batch per LLM call in live mode (default: 5).",
    )
    parser.add_argument(
        "--rpm",
        type=float,
        default=12.0,
        help="Maximum Gemini API requests per minute (default: 12.0).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of concurrent worker threads for batch execution (default: 1).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip cases that already have a valid trace JSON in --trace-dir.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run deterministic SQLite retrieval and baseline planner without calling LLM/VLM APIs.",
    )
    parser.add_argument(
        "--trace-dir",
        default="code/evaluation/traces",
        help="Directory to store per-case agent traces as JSON.",
    )
    parser.add_argument(
        "--usage-report",
        default="code/evaluation/usage_report.md",
        help="Path to write token usage and cost markdown report.",
    )
    parser.add_argument(
        "--media-cache",
        default="code/.cache/media_cache.json",
        help="Path to disk cache for multimodal creative descriptions keyed by media_path.",
    )
    return parser.parse_args()


def _write_trace(trace_dir: Path, case_id: str, trace: dict[str, Any]) -> None:
    trace_file = trace_dir / f"{case_id}.json"
    trace_file.write_text(
        json.dumps(trace, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def main() -> int:
    args = parse_args()
    repo = DatasetRepository(args.dataset_dir)
    requests = repo.load_requests(args.input)
    if args.limit is not None:
        requests = requests[: args.limit]

    agent = CampaignAgent(
        repo=repo,
        model=args.model,
        vision_model=args.vision_model,
        dry_run=args.dry_run,
        media_cache_path=args.media_cache,
        rpm=args.rpm,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    trace_dir = Path(args.trace_dir)
    trace_dir.mkdir(parents=True, exist_ok=True)
    usage_path = Path(args.usage_report)
    usage_path.parent.mkdir(parents=True, exist_ok=True)

    results: list[tuple[CasePlan, dict[str, Any]] | None] = [None] * len(requests)
    pending_indices: list[int] = []

    if args.resume:
        for idx, req in enumerate(requests):
            tf = trace_dir / f"{req['case_id']}.json"
            if tf.exists():
                try:
                    trace_data = json.loads(tf.read_text(encoding="utf-8"))
                    plan = CasePlan.model_validate(trace_data["final_plan"])
                    for call in trace_data.get("llm_calls", []):
                        bsz = max(1, int(call.get("batch_size", 1))) if call.get("batched") else 1
                        agent.usage.record(
                            call.get("model", args.model),
                            int(call.get("input_tokens", 0)),
                            int(call.get("output_tokens", 0)),
                            calls_increment=1.0 / bsz,
                        )
                    for m_insp in trace_data.get("media_inspections", []):
                        agent.usage.record_media_cache(hit=bool(m_insp.get("cached", True)))
                    results[idx] = (plan, trace_data)
                    continue
                except Exception:
                    pass
            pending_indices.append(idx)
        if len(pending_indices) < len(requests):
            print(
                f"Resuming: loaded {len(requests) - len(pending_indices)} traces; "
                f"{len(pending_indices)} remaining.",
                flush=True,
            )
    else:
        pending_indices = list(range(len(requests)))

    batch_size = 1 if args.dry_run else max(1, int(args.batch_size))
    workers = 1 if args.dry_run else max(1, int(args.workers))
    batches: list[list[int]] = [
        pending_indices[i : i + batch_size]
        for i in range(0, len(pending_indices), batch_size)
    ]

    completed = len(requests) - len(pending_indices)
    if workers == 1:
        for b_idxs in batches:
            b_reqs = [requests[i] for i in b_idxs]
            b_res = agent.solve_batch(b_reqs)
            for idx, (plan, trace) in zip(b_idxs, b_res):
                results[idx] = (plan, trace)
                _write_trace(trace_dir, requests[idx]["case_id"], trace)
                completed += 1
            if completed % 10 == 0 or completed == len(requests):
                print(f"[{completed}/{len(requests)}] Processed {requests[b_idxs[-1]]['case_id']}", flush=True)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            future_map = {
                pool.submit(agent.solve_batch, [requests[i] for i in b_idxs]): b_idxs
                for b_idxs in batches
            }
            for fut in as_completed(future_map):
                b_idxs = future_map[fut]
                b_res = fut.result()
                for idx, (plan, trace) in zip(b_idxs, b_res):
                    results[idx] = (plan, trace)
                    _write_trace(trace_dir, requests[idx]["case_id"], trace)
                    completed += 1
                if completed % 10 == 0 or completed == len(requests):
                    print(f"[{completed}/{len(requests)}] Processed {requests[b_idxs[-1]]['case_id']}", flush=True)

    rows_written = 0
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for idx, item in enumerate(results):
            assert item is not None
            plan, _ = item
            writer.writerow(plan.to_csv_row())
            rows_written += 1

    run_mode = "dry-run (deterministic)" if args.dry_run else f"live ({args.model}, batch_size={batch_size})"
    usage_path.write_text(
        agent.usage.render_markdown(total_requests=rows_written, run_mode=run_mode),
        encoding="utf-8",
        newline="\n",
    )
    print(f"Wrote {rows_written} rows to {output_path} and usage report to {usage_path}.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
