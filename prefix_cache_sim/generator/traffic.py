"""Synthetic traffic generator.

Renders each CallerSpec into wire-format chat-completion requests built from
*segments*. Segments carry a `kind` so the ground-truth annotation (and the
"what is reusable" view) knows exactly which bytes are volatile, while the
diagnosis layer only sees the rendered text and must rediscover that itself.

Output:
  <data_dir>/requests.jsonl          one request per line (wire-like payload)
  <data_dir>/ground_truth.json       specs + per-caller flaw placement map
  <data_dir>/tokenizer.json          trained BPE tokenizer, shared by all parts
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

from ..tokenizer import BPETokenizer
from ..wire import messages_to_wire_text
from .catalog import KIND_TO_FLAW, LINE_BASE, build_catalog

DAY_SECONDS = 86_400
EPOCH_BASE = 1_764_547_200  # 2025-12-01 00:00:00 UTC, fixed for reproducibility
# Deterministic remediation truncation: every request keeps the same FIRST K
# history/background lines, so their rendered prefixes are byte-identical.
FIXED_KEEP_K = 4

USER_NAMES = [
    "alice", "bob", "carol", "dave", "erin", "frank", "grace", "heidi",
    "ivan", "judy", "mallory", "nina", "oscar", "peggy", "trent", "wendy",
]
QUESTIONS = [
    "Where is my order {oid} and when will it arrive?",
    "I want a refund for order {oid}, the item arrived damaged.",
    "Can you change the delivery address of order {oid}?",
    "The coupon code did not work on order {oid}, please help.",
    "Why was my payment for order {oid} declined?",
    "I need an invoice for order {oid} with company details.",
    "The courier says order {oid} is lost, what do I do now?",
    "Please explain the return window that applies to order {oid}.",
]
CODE_TASKS = [
    "Refactor the retry loop in client/transport.py to use exponential backoff.",
    "Add input validation to the create_user endpoint and cover it with tests.",
    "Why does the parser raise KeyError when the config misses defaults?",
    "Split the monolithic billing service into invoice and payment modules.",
    "Make the worker pool shut down gracefully on SIGTERM without dropping jobs.",
    "Review PR 4821: the cache invalidation path looks racy, check it.",
    "Generate table-driven tests for the date range helper in util/date.go.",
    "Debug why websocket reconnects duplicate event subscriptions.",
]
DOC_TOPICS = [
    "quarterly financial report", "supplier contract amendment",
    "clinical trial on lipid-lowering therapy", "incident postmortem",
    "regulatory filing on data residency", "merger due-diligence memo",
    "product launch press release", "internal audit findings",
]
BANNERS = [
    "[SYSTEM NOTICE] Release 2025.12 rolling out this week.",
    "[SERVICE UPDATE] New retention policy applies from January first.",
    "[OPS REMINDER] Please tag urgent tickets in the dashboard.",
    "[PLATFORM NEWS] The search index will rebuild tonight at 2am.",
]
TOOL_NAMES = [
    "search_knowledge_base", "get_order", "refund_order", "update_address",
    "escalate_ticket", "send_email", "check_inventory", "validate_coupon",
    "create_invoice", "lookup_policy", "log_event", "translate_text",
    "run_static_check", "open_pull_request", "fetch_test_coverage",
    "query_metrics",
]
TOOL_DESC = (
    "Call this tool when the task needs {need}. It returns structured data "
    "that must be checked before replying to the user."
)
TOOL_NEEDS = [
    "external data", "order state", "a payment action", "customer master data",
    "human follow-up", "outbound communication", "stock information",
    "pricing rules", "billing records", "policy wording", "audit trail",
    "language conversion", "code quality gates", "repository changes",
    "coverage numbers", "runtime telemetry",
]
HISTORY_TURNS = [
    ("user", "Earlier I asked about {x}; what was the conclusion?"),
    ("assistant", "We concluded the safest path is option two, with a rollback plan."),
    ("user", "Can you compare that against the alternative once more?"),
    ("assistant", "The alternative is faster but skips the compliance check."),
    ("user", "Let's keep the compliant option and draft the ticket text."),
    ("assistant", "Draft prepared: title, summary, and rollback steps included."),
    ("user", "One more thing — who should review the ticket before merge?"),
    ("assistant", "Route it to the on-call reviewer and the security on-call."),
]
BG_SENTENCES = [
    "Background material, section {n}: the relevant policy was last revised in "
    "March and now requires explicit consent before data export.\n",
    "Reference excerpt {n}: volumes grew twelve percent year over year while "
    "support tickets stayed flat, indicating better self-service deflection.\n",
    "Historical note {n}: a similar incident in August was resolved by "
    "replaying the failed jobs after the queue worker was restarted.\n",
]


@dataclass
class Segment:
    kind: str
    text: str
    role: str = "system"          # system / user / assistant / tool
    stable: bool = True           # stable across this caller's requests?
    flaw: Optional[str] = None    # planted flaw this segment evidences


class TrafficRenderer:
    def __init__(self, spec, rng: random.Random):
        self.spec = spec
        self.rng = rng
        self.static_body = LINE_BASE[spec.line] + spec.static_extra

    # ------------------------------------------------------------- decorators
    def _lead_segments(self, ctx) -> List[Segment]:
        """Volatile head decorations — the order here is the rendered order."""
        spec = self.spec
        out: List[Segment] = []
        if "F7" in spec.flaws:
            n = self.rng.randint(0, 4)
            out.append(Segment("lead_space", " " * n, stable=False, flaw="F7"))
        if "F1" in spec.flaws:
            out.append(Segment(
                "ts_sec", f"[time {ctx['ts_str_sec']}]\n", stable=False, flaw="F1"))
        if "F6" in spec.flaws:
            out.append(Segment(
                "ts_min", f"[time {ctx['ts_str_min']}]\n", stable=False, flaw="F6"))
        if "F3" in spec.flaws:
            out.append(Segment(
                "trace_tag", f"[trace {ctx['trace_id']}]\n",
                stable=False, flaw="F3"))
        if "F2" in spec.flaws:
            out.append(Segment(
                "user_session",
                f"[user {ctx['user']} session {ctx['session_id']}]\n",
                stable=False, flaw="F2"))
        if "F8" in spec.flaws:
            out.append(Segment(
                "debug_float",
                f"[debug sampling_rate={self.rng.random():.8f} shard=3]\n",
                stable=False, flaw="F8"))
        if "F10" in spec.flaws:
            out.append(Segment(
                "banner", BANNERS[self.rng.randrange(len(BANNERS))] + "\n",
                stable=False, flaw="F10"))
        return out

    def _tool_segments(self, fixed_order: bool) -> List[Segment]:
        if self.spec.n_tools == 0:
            return []
        k = self.spec.n_tools
        idxs = list(range(k))
        if not fixed_order and self.spec.shuffle_tools:
            self.rng.shuffle(idxs)
        parts = ["Available tools:\n"]
        for rank, j in enumerate(idxs, 1):
            parts.append(f"{rank}. {TOOL_NAMES[j]} — "
                         f"{TOOL_DESC.format(need=TOOL_NEEDS[j])}\n")
        return [Segment("tool_block", "".join(parts),
                        stable=fixed_order or not self.spec.shuffle_tools,
                        flaw="F4" if self.spec.shuffle_tools else None)]

    def _history_segments(self, ctx, fixed_truncation: bool) -> List[Segment]:
        if not self.spec.history:
            return []
        turns = list(HISTORY_TURNS)
        if fixed_truncation:
            # deterministic remediation: every request keeps the SAME first K
            # oldest turns, so the rendered history prefix is byte-identical
            kept = turns[:FIXED_KEEP_K]
        else:
            # planted F5: a random number of OLDEST turns is dropped, so the
            # history starts at a different (random) position on every request
            drop = self.rng.randint(0, len(turns) - FIXED_KEEP_K)
            kept = turns[drop:]
        segs = []
        for role, text in kept:
            segs.append(Segment(
                "history", text.format(x="the refund flow") + "\n",
                role=role, stable=fixed_truncation,
                flaw=None if fixed_truncation else "F5"))
        return segs

    def _background_segments(self) -> List[Segment]:
        """Shared bulk material for summarizers. With F5 a random number of
        the OLDEST sections is dropped, so the background block starts at a
        different point on every request (prefix-breaking truncation)."""
        if self.spec.line != "summary":
            return []
        total = 9
        if "F5" in self.spec.flaws:
            drop = self.rng.randint(0, total - FIXED_KEEP_K)
        else:
            drop = 0
        segs = []
        for n in range(drop + 1, total + 1):
            segs.append(Segment(
                "history" if "F5" in self.spec.flaws else "static_doc",
                BG_SENTENCES[n % len(BG_SENTENCES)].format(n=n),
                role="user",
                stable="F5" not in self.spec.flaws,
                flaw="F5" if "F5" in self.spec.flaws else None))
        return segs

    def _current_user_text(self, ctx) -> str:
        spec = self.spec
        if spec.line == "support":
            t = self.rng.choice(QUESTIONS)
            return t.format(oid=ctx["order_id"])
        if spec.line == "coding":
            return self.rng.choice(CODE_TASKS)
        return ("Summarize the following document set about the "
                f"{self.rng.choice(DOC_TOPICS)} (job {ctx['job_id']}).")

    # ----------------------------------------------------------------- render
    def render(self, ctx, fixed_order=False, fixed_truncation=False,
               move_volatile_tail=False) -> List[Segment]:
        lead = self._lead_segments(ctx)
        system_static = [Segment("static_system", self.static_body)]
        tools = self._tool_segments(fixed_order=fixed_order)
        history = self._history_segments(ctx, fixed_truncation)
        background = self._background_segments()
        current = [Segment("user_turn", self._current_user_text(ctx),
                           role="user", stable=False)]
        tail: List[Segment] = []
        if self.spec.tail_dynamic:
            tail.append(Segment(
                "tail_dyn",
                f"\n[request context] user={ctx['user']} job={ctx['job_id']} "
                f"trace={ctx['trace_id']} ts={ctx['ts_str_sec']}",
                role="user", stable=False, flaw="F9"))

        if move_volatile_tail:
            # remediation: strip volatile head decorators; append at the end
            moved = [Segment(s.kind, s.text, role=s.role, stable=False,
                             flaw=s.flaw) for s in lead]
            head = system_static + tools
            body = history + background + current + tail + moved
            return head + body
        return lead + system_static + tools + history + background + current + tail


# --------------------------------------------------------------------- traffic
def diurnal_weight(hour: int, peak_hours) -> float:
    """Two daily peaks (morning / evening), quiet overnight."""
    w = 0.25
    for peak in peak_hours:
        w += math.exp(-((hour - peak) ** 2) / (2 * 2.2 ** 2))
    return w


def _poisson(rng: random.Random, lam: float) -> int:
    """Knuth's Poisson sampler (lam is small here, < ~30)."""
    import math as _math
    l = _math.exp(-lam)
    k = 0
    p = 1.0
    while p > l:
        k += 1
        p *= rng.random()
    return k - 1


def sample_arrival_times(rng: random.Random, per_day: int, days: int,
                         peak_hours) -> List[int]:
    """Two daily peaks (morning / evening), quiet overnight. `per_day` is the
    expected daily count; the 24 hourly weights share it."""
    weights = [diurnal_weight(h, peak_hours) for h in range(24)]
    total_w = sum(weights)
    times: List[int] = []
    for d in range(days):
        for h in range(24):
            lam = per_day * weights[h] / total_w
            n = _poisson(rng, lam)
            offsets = sorted(rng.randrange(3600) for _ in range(n))
            for off in offsets:
                times.append(EPOCH_BASE + d * DAY_SECONDS + h * 3600 + off)
    return times


def build_traffic(data_dir: Path, days: int = 3, seed: int = 20251201):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    catalog = build_catalog()
    rng = random.Random(seed)

    # ---- first pass: render everything, collect corpus for tokenizer train
    all_requests = []
    corpus_texts: List[str] = []
    ground = {"callers": [], "flaw_catalog": {}}
    session_seq = 0

    for spec in catalog:
        renderer = TrafficRenderer(spec, rng)
        times = sample_arrival_times(rng, spec.per_day, days, spec.peak_hours)
        # session model: chat-like callers keep a session id for 3-8 requests
        sessions: Dict[str, dict] = {}
        reqs_for_caller = []

        for ts in times:
            user = rng.choice(USER_NAMES)
            if spec.line == "summary":
                key = f"job-{rng.randrange(max(1, spec.per_day // 6))}"
            else:
                # sticky sessions, occasionally new
                if not sessions or rng.random() < 0.18:
                    session_seq += 1
                    key = f"sess-{session_seq:06d}"
                    sessions[key] = {"user": user, "n": 0}
                key = rng.choice(list(sessions.keys()))
                user = sessions[key]["user"]
                sessions[key]["n"] += 1
            ctx = {
                "ts": ts,
                "ts_str_sec": _fmt_ts(ts, "%Y-%m-%d %H:%M:%S"),
                "ts_str_min": _fmt_ts(ts, "%Y-%m-%d %H:%M"),
                "trace_id": f"{rng.getrandbits(64):016x}",
                "user": user,
                "session_id": key,
                "order_id": f"ORD-{rng.randrange(100000, 999999)}",
                "job_id": f"J-{rng.randrange(10000, 99999)}",
            }
            segments = renderer.render(ctx)
            reqs_for_caller.append((ts, ctx, segments))
            corpus_texts.extend(s.text for s in segments)
            # train on the exact wire representation too, so role markers
            # ("system:", "user:") get proper sub-word coverage
            corpus_texts.append(messages_to_wire_text(
                _segments_to_messages(segments)))

        all_requests.append((spec, reqs_for_caller))
        ground["callers"].append({
            "caller_id": spec.caller_id,
            "name": spec.name,
            "line": spec.line,
            "flaws": spec.flaws,
            "per_day": spec.per_day,
            "n_requests": len(reqs_for_caller),
            "n_tools": spec.n_tools,
            "shuffle_tools": spec.shuffle_tools,
            "history": spec.history,
            "tail_dynamic": spec.tail_dynamic,
            "notes": spec.notes,
            "stable_prefix_kinds": _stable_prefix_kinds(spec),
        })

    # ---- train the shared tokenizer on the rendered corpus
    tokenizer = BPETokenizer.train(corpus_texts, max_merges=4000)
    tokenizer.save(data_dir / "tokenizer.json")

    # ---- write JSONL in global arrival order
    flat = []
    for spec, reqs in all_requests:
        for ts, ctx, segments in reqs:
            flat.append((ts, spec, ctx, segments))
    flat.sort(key=lambda x: (x[0], x[1].caller_id))

    log_path = data_dir / "requests.jsonl"
    with log_path.open("w", encoding="utf-8") as f:
        for rid, (ts, spec, ctx, segments) in enumerate(flat):
            messages = _segments_to_messages(segments)
            wire_text = messages_to_wire_text(messages)
            tok_ids = tokenizer.encode(wire_text)
            payload = {
                "request_id": f"req-{rid:07d}",
                "ts": ts,
                "caller_id": spec.caller_id,
                "model": "self-hosted-llm-70b-sim",
                "messages": messages,
                # annotation block: the simulator's wire parser must NOT rely
                # on this; it is ground truth for validation / visualization
                "_segments": [asdict(s) for s in segments],
                "_token_ids": tok_ids,
                "_ctx": {k: v for k, v in ctx.items() if k != "ts"},
            }
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    ground["flaw_catalog"] = {
        f: {"key": v["key"], "label": v["label"],
            "segment_kind": next((k for k, ff in KIND_TO_FLAW.items() if ff == f),
                                 None)}
        for f, v in {
            "F1": {"key": "leading-timestamp-sec", "label": "开头拼秒级时间戳"},
            "F2": {"key": "leading-user-session", "label": "开头拼用户名/会话编号"},
            "F3": {"key": "leading-trace-tag", "label": "开头拼 trace/随机标签"},
            "F4": {"key": "tool-order-shuffle", "label": "工具列表顺序随机"},
            "F5": {"key": "history-jitter", "label": "历史截断点不固定"},
            "F6": {"key": "leading-timestamp-min", "label": "开头拼分钟级时间戳"},
            "F7": {"key": "leading-space-jitter", "label": "开头空白/缩进抖动"},
            "F8": {"key": "leading-debug-float", "label": "开头 debug 浮点字段"},
            "F9": {"key": "volatile-at-tail", "label": "动态内容放尾部（正确）"},
            "F10": {"key": "banner-rotate", "label": "开头轮播 banner"},
        }.items()
    }
    ground["days"] = days
    ground["seed"] = seed
    ground["total_requests"] = len(flat)
    with (data_dir / "ground_truth.json").open("w", encoding="utf-8") as f:
        json.dump(ground, f, ensure_ascii=False, indent=2)

    return ground, tokenizer, len(flat)


def _stable_prefix_kinds(spec) -> List[str]:
    kinds = ["static_system"]
    if spec.n_tools and not spec.shuffle_tools:
        kinds.append("tool_block")
    if spec.history:
        kinds.append("history")
    if spec.line == "summary":
        kinds.append("static_doc")
    return kinds


def _segments_to_messages(segments: List[Segment]) -> List[dict]:
    """Collapse consecutive same-role segments into chat messages, matching
    how a real gateway log would look (the segment annotation stays separate)."""
    messages = []
    for s in segments:
        role = s.role if s.role != "tool" else "system"
        if messages and messages[-1]["role"] == role:
            messages[-1]["content"] += s.text
        else:
            messages.append({"role": role, "content": s.text})
    return messages


def _fmt_ts(ts: int, fmt: str) -> str:
    import datetime as _dt
    return _dt.datetime.utcfromtimestamp(ts).strftime(fmt)
