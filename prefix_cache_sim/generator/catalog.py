"""Caller catalog: 14 callers over 3 service lines, with planted defects.

Each caller has a *catalog spec* describing how its prompts are assembled and
which prefix-cache defects are planted. The generator turns these specs into
wire-format requests; the diagnosis layer later rediscovers the defects from
the rendered text alone (the spec is ground truth used only for validation).

Defect registry (the 9 planted "flaws"):
  F1 leading-timestamp-sec   current time (second precision) at prompt head
  F2 leading-user-session    username + conversation id at prompt head
  F3 leading-trace-tag       trace id / random request tag at prompt head
  F4 tool-order-shuffle      tool list emitted in randomized order, early
  F5 history-jitter          multi-turn history truncated at a random point
  F6 leading-timestamp-min   minute-precision timestamp at prompt head
  F7 leading-space-jitter    random leading indentation/whitespace
  F8 leading-debug-float     debug blob with a random float at prompt head
  F9 volatile-at-tail        dynamic values placed AFTER the stable prefix
                             (correct behaviour; should cache well)
F10 banner-rotate            rotating banner sentence at prompt head
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

# --------------------------------------------------------------------- flaws
FLAWS = {
    "F1": {"key": "leading-timestamp-sec", "label": "开头拼秒级时间戳"},
    "F2": {"key": "leading-user-session", "label": "开头拼用户名/会话编号"},
    "F3": {"key": "leading-trace-tag", "label": "开头拼 trace/随机标签"},
    "F4": {"key": "tool-order-shuffle", "label": "工具列表顺序随机"},
    "F5": {"key": "history-jitter", "label": "历史消息截断点不固定"},
    "F6": {"key": "leading-timestamp-min", "label": "开头拼分钟级时间戳"},
    "F7": {"key": "leading-space-jitter", "label": "开头空白/缩进抖动"},
    "F8": {"key": "leading-debug-float", "label": "开头 debug 浮点字段"},
    "F9": {"key": "volatile-at-tail", "label": "动态内容放在尾部（正确写法）"},
    "F10": {"key": "banner-rotate", "label": "开头轮播 banner"},
}

# Kinds of volatile segments, mapped to the flaw they evidence.
KIND_TO_FLAW = {
    "ts_sec": "F1",
    "user_session": "F2",
    "trace_tag": "F3",
    "tool_block": "F4",       # ordering defect only when shuffled
    "history": "F5",
    "ts_min": "F6",
    "lead_space": "F7",
    "debug_float": "F8",
    "tail_dyn": "F9",
    "banner": "F10",
}


@dataclass
class CallerSpec:
    caller_id: str
    name: str
    line: str                      # support / coding / summary
    flaws: List[str]
    n_tools: int = 0
    shuffle_tools: bool = False
    history: bool = False          # multi-turn conversations
    # traffic shape (per-day request count and peak hour, local time)
    per_day: int = 3000
    peak_hours: tuple = (10, 20)
    static_extra: str = ""
    tail_dynamic: bool = False     # F9 style: variables after stable prefix
    notes: str = ""


# Long shared system-prompt bodies per service line (realistic static bulk).
LINE_BASE = {
    "support": (
        "You are a customer-service agent for an e-commerce platform. "
        "Always address the customer politely, follow the refund policy, "
        "escalate complaints about payments or logistics to a human agent, "
        "and never invent order status. Verify the order id before quoting "
        "any delivery date. Keep answers concise, in the customer's language. "
        "When unsure, ask a clarifying question instead of guessing. "
        "Reference the knowledge-base article ids KB-100 through KB-140. "
        "Operating rules: refunds above two hundred currency units require a "
        "supervisor approval code; digital goods are non-refundable once the "
        "download link has been used; replacement shipments reuse the original "
        "delivery address unless the customer provides a verified new one. "
        "Identity verification: ask for the registered email suffix and the "
        "last four digits of the order phone number before discussing any "
        "personal data, and never read full card numbers back to the customer. "
        "Tone and style: empathetic first, factual second; acknowledge the "
        "customer's issue in one short sentence before giving the solution; "
        "avoid legalistic phrasing and do not promise compensation that the "
        "policy does not explicitly grant. Write at a ninth-grade reading level "
        "and keep each reply under one hundred and fifty words unless the "
        "customer asks for a detailed walkthrough. "
        "Escalation matrix: payment disputes to team PAY, lost shipments to "
        "team LOG, account lockouts to team SEC, and everything else stays "
        "with the frontline queue; always include the ticket id when handing "
        "off and summarize the steps already attempted. "
        "Compliance: conversations may be recorded for quality assurance, "
        "personal data is retained per the privacy notice, and cross-border "
        "orders follow the customs policy CP-7. Mark any answer derived from "
        "a policy older than the current revision as provisional and invite "
        "the customer to wait for a confirmed answer. "
    ),
    "coding": (
        "You are an in-house coding assistant used by engineering teams. "
        "When editing code, preserve the project style guide (PEP 8 for "
        "Python, the Google style for Java), add type annotations to new "
        "functions, and include unit tests for every behavior change. Never "
        "silently drop error handling. Prefer the standard library over new "
        "third-party dependencies. Explain trade-offs briefly and cite the "
        "module or file being changed. Follow the secure-coding checklist "
        "SEC-1 through SEC-12, especially input validation and secret handling. "
        "Repository conventions: modules expose one public class per file, "
        "private helpers start with an underscore, configuration is injected "
        "through the settings object rather than environment reads deep in the "
        "call stack, and all time handling goes through the clock abstraction "
        "so tests stay deterministic. Logging uses structured key-value fields, "
        "never string concatenation, and log levels follow the developer guide. "
        "Testing requirements: branch coverage on changed code must stay above "
        "eighty percent; network and filesystem access are mocked at the "
        "boundary; flaky tests must be quarantined with a ticket id rather than "
        "re-run silently; every bug fix gets a regression test that fails on "
        "the parent commit and passes on the fix commit. "
        "Review priorities, in order: correctness and data loss, security and "
        "privacy, backward compatibility of public interfaces, performance of "
        "hot paths, readability. Do not propose large rewrites during a review; "
        "file a follow-up ticket instead. When two approaches are equivalent, "
        "prefer the one that deletes the most code. "
        "Security checklist highlights: validate all external input at the "
        "trust boundary, parameterize every database query, avoid shelling out "
        "with interpolated strings, treat deserialized data as untrusted, do "
        "not log secrets or access tokens, and use the approved secrets client "
        "for credentials. Dependency upgrades require a changelog review and a "
        "canary deploy before reaching production. "
        "Service ownership: each change must name the owning team, feature "
        "flags default off in production, database migrations are backward "
        "compatible across one deploy, and any new metric gets a documented "
        "alert or an explicit note explaining why none is needed. "
    ),
    "summary": (
        "You are a batch document-summarization service. Produce a neutral "
        "three-paragraph summary: key facts, numbers and entities first; "
        "risks and open questions second; recommended next steps third. "
        "Do not copy sentences verbatim, do not add information absent from "
        "the source, and mark uncertain claims with [uncertain]. Preserve "
        "units and dates exactly. Output plain text with no marketing tone. "
        "Extraction rules: every numeric claim in the summary must trace to a "
        "span in the source and keep the original unit, currency and reporting "
        "period; convert nothing between unit systems; dates follow ISO 8601; "
        "named entities use the source spelling on first mention and may be "
        "shortened afterwards. Tables are summarized as ranges and trends, "
        "not reproduced cell by cell. "
        "Neutrality and calibration: hedge with the source's own confidence "
        "language, never introduce stronger claims than the document makes, "
        "separate observations from recommendations, and label any synthesis "
        "that combines information from different sections. Contradictions "
        "between source sections go into the risks paragraph verbatim. "
        "Batching behavior: each job is independent, so do not carry context "
        "between documents; truncation, when required, removes whole sentences "
        "from the oldest section first and records the cut point in the job "
        "manifest; the output schema is fixed and machine-validated downstream. "
        "Domain addenda: legal summaries must flag jurisdiction and governing "
        "clauses; medical summaries include study design, sample size and "
        "funding source; financial summaries distinguish audited figures from "
        "projections; anything marked privileged is redacted rather than "
        "paraphrased. "
        "Quality bar: summaries are checked for entity coverage against the "
        "source index, for hallucinated numbers against the extraction ledger, "
        "and for tone against the neutrality rubric. A failed check returns the "
        "job to the queue with the failing rule id, never a silently edited "
        "document. "
    ),
}

CALLER_EXTRA = {
    "support-web": "Channel: web chat. SLA target first response under 30 seconds. ",
    "support-app": "Channel: mobile app in-app chat. Use shorter sentences for small screens. ",
    "support-voice": "Channel: voice bot transcript. Avoid markdown; spoken style only. ",
    "support-escal": "This team handles escalated disputes and chargebacks; require id verification. ",
    "support-clean": "Channel: web chat, stable build v12. No per-request decorations. ",
    "coding-review": "Mode: pull-request review. Focus on correctness and regressions. ",
    "coding-gen": "Mode: code generation from natural-language tickets. ",
    "coding-test": "Mode: test generation; target 80 percent branch coverage on changed files. ",
    "coding-debug": "Mode: interactive debugging sessions with long histories. ",
    "coding-clean": "Mode: repository Q&A, stable build v12. No per-request decorations. ",
    "summary-news": "Input class: news and press releases. ",
    "summary-legal": "Input class: contracts and legal correspondence; be conservative. ",
    "summary-med": "Input class: medical literature; include citations. ",
    "summary-batch": "Input class: long internal reports processed overnight. ",
}


def _spec(cid, name, line, flaws, **kw) -> CallerSpec:
    return CallerSpec(
        caller_id=cid, name=name, line=line, flaws=list(flaws),
        static_extra=CALLER_EXTRA[cid], **kw,
    )


def build_catalog() -> List[CallerSpec]:
    return [
        # ---------------- customer service (5) ----------------
        _spec("support-web", "官网网页客服", "support",
              ["F1"], per_day=850, peak_hours=(10, 20),
              notes="每条请求最前面拼秒级时间"),
        _spec("support-app", "App 在线客服", "support",
              ["F2"], per_day=900, peak_hours=(11, 21),
              notes="开头拼用户名和会话编号"),
        _spec("support-voice", "语音机器人坐席", "support",
              ["F6", "F7"], per_day=1800, peak_hours=(9, 19),
              notes="分钟级时间戳 + 开头缩进抖动"),
        _spec("support-escal", "投诉升级专席", "support",
              ["F3", "F2"], per_day=900, peak_hours=(10, 15),
              notes="traceId 与用户身份都塞在开头"),
        _spec("support-clean", "标准版客服（对照组）", "support",
              ["F9"], per_day=1600, peak_hours=(10, 20),
              tail_dynamic=True,
              notes="动态字段放在消息尾部，前缀稳定"),
        # ---------------- coding assistants (5) ----------------
        _spec("coding-review", "代码评审助手", "coding",
              ["F4"], n_tools=12, shuffle_tools=True, per_day=1400,
              peak_hours=(11, 17), notes="12 个工具每次随机排序"),
        _spec("coding-gen", "代码生成助手", "coding",
              ["F3", "F4"], n_tools=8, shuffle_tools=True, per_day=1600,
              peak_hours=(10, 16), notes="随机 trace 标签 + 工具乱序"),
        _spec("coding-test", "单测生成助手", "coding",
              ["F8", "F4"], n_tools=6, shuffle_tools=True, per_day=1200,
              peak_hours=(14, 18), notes="开头 debug 浮点 + 工具乱序"),
        _spec("coding-debug", "交互式 Debug 助手", "coding",
              ["F5", "F3"], history=True, per_day=1300,
              peak_hours=(15, 22), notes="历史截断点随机 + trace 标签"),
        _spec("coding-clean", "知识库问答（对照组）", "coding",
              ["F9"], n_tools=4, shuffle_tools=False, per_day=850,
              peak_hours=(11, 17), tail_dynamic=True,
              notes="工具固定顺序，动态内容在尾部"),
        # ---------------- batch summarization (4) ----------------
        _spec("summary-news", "新闻摘要批处理", "summary",
              ["F5"], history=True, per_day=1300, peak_hours=(8, 18),
              notes="拼接的背景材料截断点随机"),
        _spec("summary-legal", "合同摘要批处理", "summary",
              ["F10", "F1"], per_day=850, peak_hours=(9, 17),
              notes="轮播 banner + 秒级时间戳"),
        _spec("summary-med", "医学文献摘要", "summary",
              ["F8"], per_day=800, peak_hours=(10, 16),
              notes="开头塞带随机浮点的调试字段"),
        _spec("summary-batch", "夜间长报告摘要（对照组）", "summary",
              ["F9"], per_day=850, peak_hours=(2, 23),
              tail_dynamic=True, notes="夜间批处理，动态部分在尾部"),
    ]
