"""Command line entry point.

Examples:
  python3 -m prefix_cache_sim.cli run --data-dir data --days 3
  python3 -m prefix_cache_sim.cli run --data-dir data --gpus 4 --capacity 4096
  python3 -m prefix_cache_sim.cli web --result-dir data/results
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .diagnose.pipeline import run_pipeline
from .engine.simulator import SimParams


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Prefix-cache reuse simulator and diagnosis tool")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="generate traffic and run the pipeline")
    p_run.add_argument("--data-dir", default="data")
    p_run.add_argument("--result-dir", default=None)
    p_run.add_argument("--days", type=int, default=3)
    p_run.add_argument("--seed", type=int, default=20251201)
    p_run.add_argument("--gpus", type=int, default=2)
    p_run.add_argument("--capacity", type=int, default=4096,
                       help="KV cache block capacity per GPU")
    p_run.add_argument("--concurrency", type=int, default=8)
    p_run.add_argument("--reuse-log", action="store_true",
                       help="reuse an existing requests.jsonl")

    p_web = sub.add_parser("web", help="serve the dashboard")
    p_web.add_argument("--data-dir", default="data")
    p_web.add_argument("--result-dir", default=None)
    p_web.add_argument("--host", default="127.0.0.1")
    p_web.add_argument("--port", type=int, default=8000)

    args = ap.parse_args(argv)

    if args.cmd == "run":
        data_dir = Path(args.data_dir)
        result_dir = Path(args.result_dir or data_dir / "results")
        params = SimParams(
            n_gpus=args.gpus,
            block_capacity=args.capacity,
            max_concurrency=args.concurrency,
        )
        run_pipeline(
            data_dir, result_dir, days=args.days, seed=args.seed,
            regenerate=not args.reuse_log, base_params=params)
        return 0

    if args.cmd == "web":
        data_dir = Path(args.data_dir)
        result_dir = Path(args.result_dir or data_dir / "results")
        from .web.app import create_app
        app = create_app(data_dir, result_dir)
        app.run(host=args.host, port=args.port, debug=False)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
