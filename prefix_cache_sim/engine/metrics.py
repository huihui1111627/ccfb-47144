"""Aggregate metrics over simulation records."""
from __future__ import annotations

import statistics
from collections import defaultdict
from typing import Dict, List

from .simulator import RequestRecord


def _pct(xs: List[float], q: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    k = min(len(xs) - 1, max(0, int(round((q / 100.0) * (len(xs) - 1)))))
    return xs[k]


def _hit_rate(cached: float, total: float) -> float:
    # block-granular KV counts whole blocks, so a fully cached short prompt can
    # tally slightly more cached tokens than its exact length; clamp to [0, 1].
    if total <= 0:
        return 0.0
    return round(min(1.0, max(0.0, cached / total)), 4)


def summarize(records: List[RequestRecord], n_gpus: int) -> dict:
    if not records:
        return {}
    total_tokens = sum(r.n_tokens for r in records)
    cached_tokens = sum(r.cached_tokens for r in records)
    ttfts = [r.ttft_ms for r in records]
    queues = [r.queue_ms for r in records]

    per_gpu = defaultdict(lambda: {"reqs": 0, "tokens": 0, "busy_ms": 0.0})
    for r in records:
        g = per_gpu[r.gpu_id]
        g["reqs"] += 1
        g["tokens"] += r.n_tokens
        g["busy_ms"] += r.compute_ms
    gpu_reqs = [per_gpu[g]["reqs"] for g in range(n_gpus)]
    gpu_tokens = [per_gpu[g]["tokens"] for g in range(n_gpus)]
    mean_reqs = statistics.mean(gpu_reqs)
    mean_tokens = statistics.mean(gpu_tokens)

    return {
        "requests": len(records),
        "total_prompt_tokens": total_tokens,
        "cached_tokens": cached_tokens,
        "token_hit_rate": _hit_rate(cached_tokens, total_tokens),
        "request_full_hit_rate": round(
            sum(1 for r in records if r.cached_tokens >= r.n_tokens)
            / len(records), 4),
        "request_any_hit_rate": round(
            sum(1 for r in records if r.cached_tokens > 0) / len(records), 4),
        "ttft_mean_ms": round(statistics.mean(ttfts), 2),
        "ttft_p50_ms": round(_pct(ttfts, 50), 2),
        "ttft_p95_ms": round(_pct(ttfts, 95), 2),
        "ttft_p99_ms": round(_pct(ttfts, 99), 2),
        "queue_mean_ms": round(statistics.mean(queues), 2),
        "queue_p95_ms": round(_pct(queues, 95), 2),
        "gpu_request_cv": round(
            statistics.pstdev(gpu_reqs) / mean_reqs, 4) if mean_reqs else 0.0,
        "gpu_token_cv": round(
            statistics.pstdev(gpu_tokens) / mean_tokens, 4) if mean_tokens else 0.0,
        "gpu_requests": gpu_reqs,
        "gpu_tokens": gpu_tokens,
    }


def summarize_by_caller(records: List[RequestRecord]) -> Dict[str, dict]:
    groups: Dict[str, List[RequestRecord]] = defaultdict(list)
    for r in records:
        groups[r.caller_id].append(r)
    out = {}
    for caller_id, rs in groups.items():
        total = sum(r.n_tokens for r in rs)
        cached = sum(r.cached_tokens for r in rs)
        ttfts = [r.ttft_ms for r in rs]
        out[caller_id] = {
            "requests": len(rs),
            "total_prompt_tokens": total,
            "cached_tokens": cached,
            "token_hit_rate": _hit_rate(cached, total),
            "request_any_hit_rate": round(
                sum(1 for r in rs if r.cached_tokens > 0) / len(rs), 4),
            "ttft_mean_ms": round(statistics.mean(ttfts), 2),
            "ttft_p95_ms": round(_pct(ttfts, 95), 2),
            "mean_prompt_tokens": round(total / len(rs), 1),
        }
    return out


def hit_rate_timeseries(records: List[RequestRecord], bin_seconds: int = 1800
                        ) -> List[dict]:
    """Hit rate and TTFT per time bin (default 30 min)."""
    t0 = min(r.ts for r in records)
    bins: Dict[int, dict] = defaultdict(
        lambda: {"reqs": 0, "tokens": 0, "cached": 0, "ttft": [],
                 "callers": defaultdict(lambda: {"tokens": 0, "cached": 0,
                                                 "reqs": 0})})
    for r in records:
        b = (r.ts - t0) // bin_seconds
        d = bins[b]
        d["reqs"] += 1
        d["tokens"] += r.n_tokens
        d["cached"] += r.cached_tokens
        d["ttft"].append(r.ttft_ms)
        c = d["callers"][r.caller_id]
        c["tokens"] += r.n_tokens
        c["cached"] += r.cached_tokens
        c["reqs"] += 1

    out = []
    for b in sorted(bins):
        d = bins[b]
        out.append({
            "bin": b,
            "ts": t0 + b * bin_seconds,
            "requests": d["reqs"],
            "token_hit_rate": _hit_rate(d["cached"], d["tokens"]),
            "ttft_mean_ms": round(statistics.mean(d["ttft"]), 2),
            "callers": {
                cid: {
                    "token_hit_rate": _hit_rate(v["cached"], v["tokens"]),
                    "requests": v["reqs"],
                }
                for cid, v in d["callers"].items()
            },
        })
    return out
