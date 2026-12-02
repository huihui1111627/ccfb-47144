"""End-to-end pipeline: traffic -> baseline sim -> detection -> attribution
-> remediation scenarios -> per-caller advice -> JSON artifacts for the UI.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import List

from ..engine.metrics import hit_rate_timeseries, summarize
from ..engine.simulator import SimParams
from ..generator.traffic import build_traffic
from ..tokenizer import BPETokenizer
from .advice import build_advice
from .diagnose import attribute, detect_all
from .scenarios import scenario_matrix
from .transforms import render_wire


def load_requests(data_dir: Path) -> List[dict]:
    reqs = []
    with Path(data_dir, "requests.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            reqs.append(json.loads(line))
    return reqs


def build_segment_views(requests: List[dict], tokenizer: BPETokenizer,
                        per_caller: int = 20) -> dict:
    """For the dashboard: token-level reusable/volatile segment map for a
    sample of requests per caller. Uses the annotation only for visualization
    boundaries; reusability statistics come from actual simulation results."""
    by_caller: dict = defaultdict(list)
    for req in requests:
        by_caller[req["caller_id"]].append(req)

    views = {}
    for cid, reqs in by_caller.items():
        sample = reqs[:per_caller]
        # token offsets must follow the wire serialization used for cache keys
        rendered = []
        offset = 0
        role_cursor = None
        for seg in sample[0]["_segments"]:
            if seg["role"] != role_cursor:
                role_cursor = seg["role"]
                offset += len(tokenizer.encode(role_cursor + ":"))
            n_tok = len(tokenizer.encode(seg["text"]))
            rendered.append({
                "kind": seg["kind"],
                "role": seg["role"],
                "stable": seg["stable"],
                "flaw": seg["flaw"],
                "text_preview": seg["text"][:120].replace("\n", " ⏎ "),
                "token_start": offset,
                "token_end": offset + n_tok,
                "n_tokens": n_tok,
            })
            offset += n_tok
        # cross-request stability of each segment kind, measured on the wire
        kind_seen: dict = defaultdict(set)
        for req in sample:
            for seg in req["_segments"]:
                kind_seen[seg["kind"]].add(seg["text"][:40])
        stability = {k: {"distinct_values": len(v),
                         "stable": len(v) <= 1}
                     for k, v in kind_seen.items()}
        views[cid] = {
            "example_request_id": sample[0]["request_id"],
            "n_tokens": len(sample[0]["_token_ids"]),
            "segments": rendered,
            "wire_stability": stability,
        }
    return views


def run_pipeline(data_dir: Path, result_dir: Path, days: int = 3,
                 seed: int = 20251201, regenerate: bool = True,
                 base_params: SimParams = None) -> dict:
    data_dir = Path(data_dir)
    result_dir = Path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)

    if regenerate or not (data_dir / "requests.jsonl").exists():
        ground, tokenizer, n = build_traffic(data_dir, days=days, seed=seed)
        print(f"[generate] {n} requests, {tokenizer.vocab_size} token vocab")
    else:
        tokenizer = BPETokenizer.load(data_dir / "tokenizer.json")
        ground = json.loads((data_dir / "ground_truth.json").read_text("utf-8"))
        print(f"[generate] reused existing log in {data_dir}")

    requests = load_requests(data_dir)
    params = base_params or SimParams()

    # ---- wire-level detection (attribution scopes its counterfactuals by
    #      the detected defects, so detection runs first)
    print("[diagnose] wire-level defect detection ...")
    detections = detect_all(requests, tokenizer)

    # ---- baseline simulation + counterfactual attribution
    print("[sim] baseline and counterfactuals ...")
    attribution = attribute(requests, tokenizer, params, detections)

    # ---- remediation scenarios
    print("[scenarios] re-simulating remediation matrix ...")
    scenarios = scenario_matrix(requests, tokenizer, params)

    # ---- advice; the all-fixes (S6) per-caller hit rate supplies the honest,
    #      non-overlapping total instead of summing per-flaw counterfactuals
    combined_by_caller = next(
        s for s in scenarios if s["scenario_id"] == "S6-code-fixes-all"
    )["by_caller"]
    advice = build_advice(
        detections, ground,
        attribution["caller_flaw_recovery"],
        attribution["baseline"]["by_caller"],
        combined_by_caller)

    # ---- segment views and time series for the UI
    segment_views = build_segment_views(requests, tokenizer)
    baseline_ts = next(s for s in scenarios
                       if s["scenario_id"] == "S0-baseline")["timeseries"]

    # ---- compact, JSON-serializable artifacts (records stored separately)
    scenario_out = []
    for s in scenarios:
        scenario_out.append({k: v for k, v in s.items() if k != "records"})

    results = {
        "meta": {
            "days": days,
            "seed": seed,
            "total_requests": len(requests),
            "sim_params": params.__dict__,
            "vocab_size": tokenizer.vocab_size,
            "block_size": params.block_size,
        },
        "ground_truth": ground,
        "detections": detections,
        "attribution": {
            k: v for k, v in attribution.items()
            if not k.endswith("_records")
        },
        "scenarios": scenario_out,
        "advice": advice,
        "segment_views": segment_views,
        "baseline_timeseries": baseline_ts,
    }
    with (result_dir / "results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False)

    # per-request baseline records for drill-downs (JSONL)
    with (result_dir / "baseline_records.jsonl").open("w", encoding="utf-8") as f:
        for r in attribution["baseline_records"]:
            f.write(json.dumps(r.__dict__, ensure_ascii=False) + "\n")

    # final GPU cache snapshots from the combined scenario for the cache view
    combined = next(s for s in scenarios
                    if s["scenario_id"] == "S7-combined")
    with (result_dir / "gpu_reports.json").open("w", encoding="utf-8") as f:
        json.dump({"baseline": attribution["baseline"]["gpu"],
                   "combined": combined["gpu"]}, f, ensure_ascii=False, indent=2)

    print(f"[done] artifacts written to {result_dir}")
    return results
