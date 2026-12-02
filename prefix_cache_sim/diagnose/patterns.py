"""Wire-level patterns and remediation transforms.

Everything here operates on the rendered request text/messages only — never
on the generator's `_segments` annotation. That is what makes the diagnosis
credible: the same code would run against a real gateway log.

Detection runs on *message content* (role markers like "system:" are protocol
framing, not prompt content, and real gateway logs expose messages separately).
Cache-key tokenization still uses the full wire serialization in wire.py.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

# Ordered patterns for volatile *head* decorations. Each entry:
# (flaw_id, human label, compiled regex anchored at string start)
HEAD_PATTERNS = [
    ("F7", "开头空白/缩进抖动", re.compile(r"^[ \t]{1,5}")),
    ("F1", "开头拼秒级时间戳",
     re.compile(r"^\[time \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\]\n?")),
    ("F6", "开头拼分钟级时间戳",
     re.compile(r"^\[time \d{4}-\d{2}-\d{2} \d{2}:\d{2}\]\n?")),
    ("F3", "开头拼 trace/随机标签",
     re.compile(r"^\[trace [0-9a-f]{16}\]\n?")),
    ("F2", "开头拼用户名/会话编号",
     re.compile(r"^\[user [a-z]+ session [A-Za-z0-9\-]+\]\n?")),
    ("F8", "开头 debug 浮点字段",
     re.compile(r"^\[debug sampling_rate=\d\.\d{8} shard=\d+\]\n?")),
    ("F10", "开头轮播 banner",
     re.compile(r"^\[(?:SYSTEM NOTICE|SERVICE UPDATE|OPS REMINDER|"
                r"PLATFORM NEWS)\][^\n]*\n?")),
]

# Tail-side dynamic block (F9 correct pattern)
TAIL_DYN_RE = re.compile(
    r"\[request context\] user=[a-z]+ job=J-\d+ trace=[0-9a-f]{16} "
    r"ts=\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}")

TOOL_HEADER_RE = re.compile(r"Available tools:\n(?P<body>(?:\d+\..*\n?)+)",
                            re.DOTALL)
TOOL_LINE_RE = re.compile(r"^\d+\.\s([A-Za-z_]+)\s—", re.MULTILINE)

# lines that only occur inside history / background regions
HISTORY_LINE_RE = re.compile(
    r"^(?:Earlier I asked|We concluded|[Tt]he alternative|Draft prepared|"
    r"Route it to|Background material|Reference excerpt|Historical note)",
    re.MULTILINE,
)
# deterministic remediation truncation point (shared with the generator's
# fixed_truncation path so generated "fixed" and diagnosed "fixed" agree)
HISTORY_KEEP_K = 4


def message_content(req: dict) -> str:
    """Prompt content without role framing (what a gateway log shows)."""
    return "".join(m["content"] for m in req["messages"])


def detect_head_flaws(text: str) -> List[Tuple[str, str, int, int]]:
    """Return list of (flaw_id, label, start, end) for volatile head blocks,
    in rendered order. Repeatedly strips a match so consecutive decorations
    are all found."""
    found = []
    pos = 0
    rest = text
    while True:
        for flaw_id, label, rx in HEAD_PATTERNS:
            m = rx.match(rest)
            if m:
                found.append((flaw_id, label, pos, pos + m.end()))
                pos += m.end()
                rest = rest[m.end():]
                break
        else:
            break
    return found


def find_tool_block(text: str) -> Optional[re.Match]:
    return TOOL_HEADER_RE.search(text)


def tool_names_in_order(text: str) -> Optional[List[str]]:
    m = find_tool_block(text)
    if not m:
        return None
    return TOOL_LINE_RE.findall(m.group("body"))


def canonical_tool_text(text: str) -> Tuple[str, bool]:
    """Sort tool entries by name; return (new_text, changed). The original
    entry text is preserved verbatim (only the leading rank number is
    re-emitted), so tool names and descriptions are never rewritten."""
    m = find_tool_block(text)
    if not m:
        return text, False
    body = m.group("body")
    entries = re.findall(r"^\d+\..*?(?=^\d+\.|\Z)", body,
                         re.MULTILINE | re.DOTALL)
    entries = [e.strip() for e in entries if e.strip()]
    if len(entries) <= 1:
        return text, False
    names = [TOOL_LINE_RE.match(e).group(1) for e in entries]
    if names == sorted(names):
        return text, False
    # pair each full entry with its parsed name, sort by name, then re-rank
    paired = sorted(zip(names, entries), key=lambda x: x[0])
    new_body = "".join(
        f"{i}. {entry.split('. ', 1)[1]}\n"
        for i, (_name, entry) in enumerate(paired, 1))
    return text[:m.start("body")] + new_body + text[m.end("body"):], True


def history_prefix_line_count(text: str) -> int:
    """How many history/background lines appear before the current user turn.
    A caller with unstable truncation yields a varying count across requests;
    a static shared background yields the same count every time."""
    return len(HISTORY_LINE_RE.findall(text))


def detect_history_region(text: str) -> Optional[Tuple[int, int]]:
    """Span covering *all* history/background lines in one message (the
    lines are contiguous in the generated traffic). Returns None when the
    message contains no history lines."""
    matches = list(HISTORY_LINE_RE.finditer(text))
    if not matches:
        return None
    start = matches[0].start()
    end = matches[-1].end()
    line_end = text.find("\n", end)
    return start, len(text) if line_end == -1 else line_end
