"""Remediation scenario re-simulation.

Each scenario re-runs the *same* request log with one or more changes:
code-level transforms (volatile->tail, fixed tool order, stable truncation),
routing policy, and cache capacity. Metrics are directly comparable because
arrival times, prompts and hardware timings never change between runs.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Dict, List

from ..engine.metrics import hit_rate_timeseries, summarize, summarize_by_caller
from ..engine.simulator import SimParams, Simulator
from ..tokenizer import BPETokenizer
from .transforms import make_caller_scoped_transform, make_transform


def _t(requests, tokenizer, **kw):
    # caller-scoped whenever history is involved (per-caller canonical head);
    # plain transforms don't need the scope but it is harmless to always use it
    return make_caller_scoped_transform(tokenizer, requests, **kw)


def scenario_matrix(requests: List[dict], tokenizer: BPETokenizer,
                    base: SimParams) -> List[dict]:
    big_capacity = base.block_capacity * 4

    def params(**overrides):
        return replace(base, **overrides)

    scenarios = [
        ("S0-baseline", "现状：随机路由 + 原有缓存",
         params(), None),
        ("S1-big-cache-only", "只加显存（缓存×4），不改代码、不调路由",
         params(block_capacity=big_capacity), None),
        ("S2-move-tail", "调用方改造：会变的内容挪到稳定前缀之后",
         params(),
         _t(requests, tokenizer, move_tail=True)),
        ("S3-sort-tools", "调用方改造：工具列表固定顺序",
         params(),
         _t(requests, tokenizer, sort_tools=True)),
        ("S4-fix-history", "调用方改造：历史/背景截断方式固定",
         params(),
         _t(requests, tokenizer, fix_history=True)),
        ("S5-prefix-routing", "路由改造：按前缀亲和，同前缀固定到同一台",
         params(routing="prefix"), None),
        ("S6-code-fixes-all", "全部调用方改造（S2+S3+S4）",
         params(),
         _t(requests, tokenizer, move_tail=True, sort_tools=True,
            fix_history=True)),
        ("S7-combined", "组合拳：全部代码改造 + 前缀路由 + 缓存×4",
         params(block_capacity=big_capacity, routing="prefix"),
         _t(requests, tokenizer, move_tail=True, sort_tools=True,
            fix_history=True)),
    ]

    results = []
    for sid, title, p, transform in scenarios:
        sim = Simulator(p)
        records = sim.run(requests, transform=transform)
        results.append({
            "scenario_id": sid,
            "title": title,
            "params": {
                "n_gpus": p.n_gpus,
                "block_capacity": p.block_capacity,
                "routing": p.routing,
                "max_concurrency": p.max_concurrency,
            },
            "summary": summarize(records, p.n_gpus),
            "by_caller": summarize_by_caller(records),
            "gpu": sim.gpu_report(),
            "timeseries": hit_rate_timeseries(records),
            "records": records,
        })
    return results
