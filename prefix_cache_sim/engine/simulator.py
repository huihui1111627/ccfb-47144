"""Discrete-event prefix-cache simulator.

Models N GPUs, each with its own prefix KV cache, behind one router. Requests
arrive on timestamps from the generated log and are processed with bounded
per-GPU concurrency, so queuing time (the reason TTFT balloons under load) is
reproduced instead of assumed away.

TTFT components (milliseconds):
  queue wait            — requests ahead on the same GPU
  cached prefix read    — cache_hit_ms per *cached block* (fast path)
  prompt compute        — prefill_ms per *uncached* token
The cached portion therefore reads at a fraction of full prefill cost.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from .cache import BLOCK_SIZE, GPUPrefixCache
from .router import Router


@dataclass
class SimParams:
    n_gpus: int = 2
    block_capacity: int = 2500          # blocks per GPU (40k tokens @16)
    block_size: int = BLOCK_SIZE
    max_concurrency: int = 1            # prefill slots per GPU (a 70B engine
                                        # runs very few concurrent prefills;
                                        # peak-hour bursts queue behind this)
    # 70B-class engine: uncached prompt compute ~1.2 ms/token; reading a
    # cached 16-token block is roughly a tenth of recomputing those tokens.
    prefill_ms_per_token: float = 1.2
    cache_hit_ms_per_block: float = 1.6
    routing: str = "random"             # random|roundrobin|caller|prefix
    router_seed: int = 7


@dataclass
class RequestRecord:
    request_id: str
    caller_id: str
    ts: int
    gpu_id: int
    n_tokens: int
    cached_tokens: int
    cached_blocks: int
    inserted_blocks: int
    evicted_blocks: int
    queue_ms: float
    compute_ms: float
    ttft_ms: float
    start_ms: float
    finish_ms: float


class Simulator:
    def __init__(self, params: SimParams):
        self.params = params
        self.caches = [
            GPUPrefixCache(i, params.block_capacity, params.block_size)
            for i in range(params.n_gpus)
        ]
        self.router = Router(params.routing, params.n_gpus, params.router_seed)
        # per-GPU event heap of completion times (in ms since sim start)
        self._busy_until: List[List[float]] = [
            [] for _ in range(params.n_gpus)
        ]

    def _gpu_available(self, gpu_id: int, now: float) -> float:
        heap = self._busy_until[gpu_id]
        while heap and heap[0] <= now:
            heapq.heappop(heap)
        if len(heap) < self.params.max_concurrency:
            return now
        return heap[0]

    def run(self, requests: List[dict],
            transform: Optional[Callable[[dict], List[int]]] = None
            ) -> List[RequestRecord]:
        """requests: log dicts (must contain caller_id, ts, _token_ids).
        transform: optional wire -> token ids (remediation scenarios)."""
        p = self.params
        records: List[RequestRecord] = []
        t0 = requests[0]["ts"] if requests else 0

        for req in requests:
            token_ids = transform(req) if transform else req["_token_ids"]
            gpu_id = self.router.pick(req["caller_id"], token_ids)
            cache = self.caches[gpu_id]

            now_ms = (req["ts"] - t0) * 1000.0
            start_ms = self._gpu_available(gpu_id, now_ms)
            queue_ms = max(0.0, start_ms - now_ms)

            result = cache.lookup_and_fill(token_ids)
            uncached_tokens = len(token_ids) - result.reusable_block_tokens
            compute_ms = (
                result.cached_blocks * p.cache_hit_ms_per_block
                + uncached_tokens * p.prefill_ms_per_token
            )
            finish_ms = start_ms + compute_ms
            heapq.heappush(self._busy_until[gpu_id], finish_ms)

            records.append(RequestRecord(
                request_id=req["request_id"],
                caller_id=req["caller_id"],
                ts=req["ts"],
                gpu_id=gpu_id,
                n_tokens=len(token_ids),
                cached_tokens=result.reusable_block_tokens,
                cached_blocks=result.cached_blocks,
                inserted_blocks=result.inserted_blocks,
                evicted_blocks=result.evicted_blocks,
                queue_ms=queue_ms,
                compute_ms=compute_ms,
                ttft_ms=queue_ms + compute_ms,
                start_ms=start_ms,
                finish_ms=finish_ms,
            ))
        return records

    # ------------------------------------------------------------- reporting
    def gpu_report(self) -> List[dict]:
        p = self.params
        out = []
        for gpu_id, cache in enumerate(self.caches):
            s = cache.stats
            out.append({
                "gpu_id": gpu_id,
                "blocks_cached": len(cache.blocks),
                "block_capacity": p.block_capacity,
                "utilization": round(cache.utilization(), 4),
                "lookups": s["lookups"],
                "full_hits": s["hits"],
                "partial_hits": s["partial_hits"],
                "misses": s["misses"],
                "tokens_served_from_cache": s["tokens_served_from_cache"],
                "tokens_requested": s["tokens_requested"],
                "blocks_evicted": s["blocks_evicted"],
            })
        return out
