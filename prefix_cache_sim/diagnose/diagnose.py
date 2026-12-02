"""Wire-level diagnosis and counterfactual loss attribution.

Two stages:

1. detect(): read rendered requests like a real gateway log would, and find
   volatile prefix content / unstable ordering / unstable truncation. The
   generator's `_segments` annotation is never used here.
2. attribute(): run counterfactual simulations — each defect fixed in turn on
   an isolated large cache (the *potential* loss it causes) and on the real
   multi-GPU setup (the loss recoverable given routing/eviction) — plus the
   two non-caller losses: request spreading across GPUs and cache eviction.
"""
from __future__ import annotations

import re
import statistics
from collections import Counter, defaultdict
from typing import Dict, List, Optional

from ..engine.metrics import summarize, summarize_by_caller
from ..engine.simulator import SimParams, Simulator
from ..tokenizer import BPETokenizer
from .patterns import (
    HISTORY_LINE_RE as HISTORY_LINE_RE_FIRST,
    TAIL_DYN_RE, detect_head_flaws, history_prefix_line_count,
    message_content, tool_names_in_order,
)
from .transforms import make_caller_scoped_transform, make_transform

SAMPLE_SIZE = 200


# ================================================================ detection
def detect_caller(caller_id: str, reqs: List[dict],
                  tokenizer: BPETokenizer) -> dict:
    sample = reqs[:SAMPLE_SIZE] if len(reqs) > SAMPLE_SIZE else reqs
    head_counter: Counter = Counter()
    head_positions: Dict[str, List[int]] = defaultdict(list)
    evidence: Dict[str, List[str]] = defaultdict(list)
    tool_orders = Counter()
    tool_block_token_pos: Optional[int] = None
    history_line_counts = Counter()
    history_token_pos: Optional[int] = None
    tail_dynamic = 0
    first_divergence_tokens: List[int] = []

    base_content = message_content(sample[0])
    base_tokens = tokenizer.encode_tokens(base_content)

    for req in sample:
        content = message_content(req)
        tokens = tokenizer.encode_tokens(content)
        # ---- head decorations
        for flaw_id, label, s, e in detect_head_flaws(content):
            head_counter[flaw_id] += 1
            toks_before = len(tokenizer.encode_tokens(content[:s]))
            head_positions[flaw_id].append(toks_before)
            if len(evidence[flaw_id]) < 3:
                evidence[flaw_id].append(content[s:e].strip()[:80])
        # ---- tool ordering
        names = tool_names_in_order(content)
        if names is not None and len(names) > 1:
            tool_orders[tuple(names)] += 1
            if tool_block_token_pos is None:
                pos = content.find("Available tools:")
                tool_block_token_pos = (
                    len(tokenizer.encode_tokens(content[:pos]))
                    if pos >= 0 else None)
        # ---- history/background truncation stability
        n_hist = history_prefix_line_count(content)
        if n_hist:
            history_line_counts[n_hist] += 1
            if history_token_pos is None:
                # first history line position in tokens
                m = HISTORY_LINE_RE_FIRST.search(content)
                history_token_pos = (
                    len(tokenizer.encode_tokens(content[:m.start()]))
                    if m else None)
        # ---- tail-side dynamic values (correct placement)
        if TAIL_DYN_RE.search(content):
            tail_dynamic += 1
        # ---- first divergence vs. the first sample (token-level)
        if req is not sample[0]:
            d = 0
            for a, b in zip(tokens, base_tokens):
                if a != b:
                    break
                d += 1
            first_divergence_tokens.append(d)

    flaws = []
    # head flaws must appear on most requests, but a jitter defect (e.g. a
    # random 0..4-space indent) legitimately renders as "no decoration" on
    # some draws, so the bar is 60% rather than near-100%.
    for flaw_id, count in head_counter.most_common():
        if count / len(sample) >= 0.6:
            positions = head_positions[flaw_id]
            flaws.append({
                "flaw_id": flaw_id,
                "kind": "head",
                "frequency": round(count / len(sample), 3),
                "token_start_median": int(statistics.median(positions)),
                "token_start_max": max(positions),
                "evidence": evidence[flaw_id],
            })

    # F4: same tool set emitted in multiple distinct orderings
    if tool_orders and len(tool_orders) > 1:
        most_common_order, top_count = tool_orders.most_common(1)[0]
        flaws.append({
            "flaw_id": "F4",
            "kind": "tool_order",
            "frequency": round(1 - top_count / sum(tool_orders.values()), 3),
            "distinct_orderings": len(tool_orders),
            "token_start": tool_block_token_pos,
            "tool_count": len(most_common_order),
            "evidence": [" | ".join(list(o)[:4]) + " ..."
                         for o, _ in tool_orders.most_common(3)],
        })

    # F5: history region whose truncation boundary varies across requests.
    # A fixed-length shared background gives one count -> no defect.
    if len(history_line_counts) > 2:
        flaws.append({
            "flaw_id": "F5",
            "kind": "history_jitter",
            "distinct_truncations": len(history_line_counts),
            "token_start": history_token_pos,
            "evidence": [
                f"{len(history_line_counts)} distinct retained-line counts "
                f"across {len(sample)} requests: "
                f"{dict(sorted(history_line_counts.items()))}"],
        })

    return {
        "caller_id": caller_id,
        "sampled": len(sample),
        "flaws": flaws,
        "tail_dynamic_correct": tail_dynamic / len(sample) >= 0.8,
        "first_divergence_token_median": (
            int(statistics.median(first_divergence_tokens))
            if first_divergence_tokens else None),
        "first_divergence_token_p10": (
            int(sorted(first_divergence_tokens)
                [max(0, len(first_divergence_tokens) // 10)])
            if first_divergence_tokens else None),
    }


def detect_all(requests: List[dict], tokenizer: BPETokenizer) -> List[dict]:
    by_caller: Dict[str, List[dict]] = defaultdict(list)
    for req in requests:
        by_caller[req["caller_id"]].append(req)
    return [detect_caller(cid, reqs, tokenizer)
            for cid, reqs in sorted(by_caller.items())]


# ============================================================ counterfactuals
def _run(requests: List[dict], params: SimParams, transform=None) -> dict:
    sim = Simulator(params)
    records = sim.run(requests, transform=transform)
    summary = summarize(records, params.n_gpus)
    by_caller = summarize_by_caller(records)
    return {
        "summary": summary,
        "by_caller": by_caller,
        "records": records,
        "gpu": sim.gpu_report(),
        "sim": sim,
    }


def _strip_runtime(run: dict) -> dict:
    return {k: v for k, v in run.items() if k not in ("records", "sim")}


def attribute(requests: List[dict], tokenizer: BPETokenizer,
              base_params: SimParams,
              detections: Optional[List[dict]] = None) -> dict:
    """Run the full counterfactual matrix and return structured attribution."""
    if detections is None:
        detections = detect_all(requests, tokenizer)
    # flaw -> callers that actually exhibit it on the wire
    flaw_callers: Dict[str, List[str]] = defaultdict(list)
    for det in detections:
        for f in det["flaws"]:
            flaw_callers[f["flaw_id"]].append(det["caller_id"])

    baseline = _run(requests, base_params)
    base_cached = baseline["summary"]["cached_tokens"]
    base_total = baseline["summary"]["total_prompt_tokens"]

    # ---- ideal reference: everything fixed, one huge cache (no eviction),
    #      one GPU (no spreading). Cold-start misses remain and are measured.
    ideal_params = SimParams(
        n_gpus=1,
        block_capacity=max(base_params.block_capacity * base_params.n_gpus * 4,
                           200_000),
        block_size=base_params.block_size,
        max_concurrency=base_params.max_concurrency * base_params.n_gpus,
        prefill_ms_per_token=base_params.prefill_ms_per_token,
        cache_hit_ms_per_block=base_params.cache_hit_ms_per_block,
        routing="random",
    )
    ideal_transform = make_caller_scoped_transform(
        tokenizer, requests,
        move_tail=True, sort_tools=True, fix_history=True)
    ideal = _run(requests, ideal_params, ideal_transform)
    ideal_cached = ideal["summary"]["cached_tokens"]

    # ---- spreading loss: same code, same capacity, but 1 GPU vs N
    single_params = SimParams(
        n_gpus=1,
        block_capacity=base_params.block_capacity * base_params.n_gpus,
        block_size=base_params.block_size,
        max_concurrency=base_params.max_concurrency * base_params.n_gpus,
        prefill_ms_per_token=base_params.prefill_ms_per_token,
        cache_hit_ms_per_block=base_params.cache_hit_ms_per_block,
        routing="random",
    )
    single = _run(requests, single_params)
    spreading_loss_tokens = (single["summary"]["cached_tokens"] - base_cached)

    # ---- eviction loss: enlarge every GPU cache, no code change
    big_params = SimParams(
        n_gpus=base_params.n_gpus,
        block_capacity=base_params.block_capacity * 4,
        block_size=base_params.block_size,
        max_concurrency=base_params.max_concurrency,
        prefill_ms_per_token=base_params.prefill_ms_per_token,
        cache_hit_ms_per_block=base_params.cache_hit_ms_per_block,
        routing=base_params.routing,
        router_seed=base_params.router_seed,
    )
    big = _run(requests, big_params)
    eviction_loss_tokens = big["summary"]["cached_tokens"] - base_cached

    # ---- per-flaw potential loss, measured ONLY on the callers that have
    #      that flaw. Two measurement regimes reflect the physics:
    #        head/tool defects -> isolated huge single cache: their loss is
    #          that the shared prefix is never built at all, so no amount of
    #          capacity can hide it and the infinite-cache bound isolates it;
    #        history-jitter F5 -> the REAL N-GPU topology (see below).
    flaw_fixes = {
        "F1": dict(move_tail=True),
        "F2": dict(move_tail=True),
        "F3": dict(move_tail=True),
        "F6": dict(move_tail=True),
        "F7": dict(move_tail=True),
        "F8": dict(move_tail=True),
        "F10": dict(move_tail=True),
        "F4": dict(sort_tools=True),
        "F5": dict(fix_history=True),
    }
    iso_params = SimParams(
        n_gpus=1,
        block_capacity=ideal_params.block_capacity,
        block_size=base_params.block_size,
        max_concurrency=ideal_params.max_concurrency,
        prefill_ms_per_token=base_params.prefill_ms_per_token,
        cache_hit_ms_per_block=base_params.cache_hit_ms_per_block,
        routing="random",
    )
    by_caller_reqs: Dict[str, List[dict]] = defaultdict(list)
    for req in requests:
        by_caller_reqs[req["caller_id"]].append(req)

    per_flaw = {}
    for flaw_id, kw in flaw_fixes.items():
        affected = flaw_callers.get(flaw_id, [])
        if not affected:
            per_flaw[flaw_id] = {
                "potential_recovered_tokens": 0,
                "isolated_hit_rate": None,
                "isolated_ttft_mean_ms": None,
                "affected_callers": [],
                "regime": "none",
            }
            continue
        scoped = [r for cid in affected for r in by_caller_reqs[cid]]
        # F5 is a topology/fragmentation loss: on one GPU every truncation
        # variant eventually fits (~full hit); only the real multi-GPU spread
        # under bounded capacity exposes it. Other flaws use the isolated cache.
        regime_params = base_params if flaw_id == "F5" else iso_params
        scoped_base = _run(scoped, regime_params)
        if flaw_id == "F5":
            t = make_caller_scoped_transform(
                tokenizer, scoped, fix_history=True)
        else:
            t = make_transform(tokenizer, **kw)
        run = _run(scoped, regime_params, t)
        gained = (run["summary"]["cached_tokens"]
                  - scoped_base["summary"]["cached_tokens"])
        per_flaw[flaw_id] = {
            "potential_recovered_tokens": max(0, gained),
            "isolated_hit_rate": run["summary"]["token_hit_rate"],
            "isolated_ttft_mean_ms": run["summary"]["ttft_mean_ms"],
            "affected_callers": affected,
            "scoped_requests": len(scoped),
            "regime": "real-topology" if flaw_id == "F5" else "infinite-cache",
        }

    # ---- per-caller per-flaw recoverability on the REAL N-GPU topology,
    #      so routing contention and eviction reduce the number honestly.
    #      Each caller's baseline is simulated ONCE; counterfactuals run only
    #      for flaws the caller actually has.
    caller_flaw_recovery: Dict[str, Dict[str, int]] = defaultdict(dict)
    caller_baseline_cached: Dict[str, int] = {}
    for cid, reqs in by_caller_reqs.items():
        base_c = caller_baseline_cached.get(cid)
        if base_c is None:
            base_c = _run(reqs, base_params)["summary"]["cached_tokens"]
            caller_baseline_cached[cid] = base_c
        for flaw_id, kw in flaw_fixes.items():
            if cid not in flaw_callers.get(flaw_id, []):
                caller_flaw_recovery[cid][flaw_id] = 0
                continue
            if flaw_id == "F5":
                t = make_caller_scoped_transform(
                    tokenizer, reqs, fix_history=True)
            else:
                t = make_transform(tokenizer, **kw)
            run = _run(reqs, base_params, t)
            caller_flaw_recovery[cid][flaw_id] = max(
                0, run["summary"]["cached_tokens"] - base_c)

    # ---- cold start loss: tokens the ideal run itself could not cache
    cold_start_tokens = base_total - ideal_cached

    return {
        "baseline": _strip_runtime(baseline),
        "ideal": _strip_runtime(ideal),
        "single_gpu": _strip_runtime(single),
        "big_cache": _strip_runtime(big),
        "loss_ledger": {
            "cold_start_tokens": cold_start_tokens,
            "spreading_loss_tokens": max(0, spreading_loss_tokens),
            "eviction_loss_tokens": max(0, eviction_loss_tokens),
            "per_flaw_potential_tokens": {
                f: v["potential_recovered_tokens"]
                for f, v in per_flaw.items()},
        },
        "per_flaw": per_flaw,
        "caller_flaw_recovery": {
            cid: dict(v) for cid, v in caller_flaw_recovery.items()},
        "baseline_records": baseline["records"],
        "ideal_records": ideal["records"],
    }
