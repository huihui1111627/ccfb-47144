"""Wire-level remediation transforms: request dict -> token id list.

The simulator consumes token ids, so each transform rewrites message content
and re-serializes with the same canonical wire format used at cache-key time.
Four independently switchable remediations mirror the brief:

  move_tail     volatile head blocks move behind the stable system prompt
  sort_tools    tool list emitted in a fixed (name-sorted) order
  fix_history   prefix-breaking history truncation is made deterministic
Routing policy and cache capacity are simulator parameters, handled elsewhere.
"""
from __future__ import annotations

import copy
from collections import OrderedDict
from typing import Dict, List

from ..tokenizer import BPETokenizer
from ..wire import messages_to_wire_text
from .patterns import (
    HISTORY_KEEP_K, HISTORY_LINE_RE, canonical_tool_text,
    detect_head_flaws, message_content,
)


def render_wire(req: dict) -> str:
    """Serialize a request the same way the cache key is built."""
    return messages_to_wire_text(req["messages"])


def _move_volatile_to_tail(content: str) -> str:
    head_flaws = detect_head_flaws(content)
    if not head_flaws:
        return content
    cut = head_flaws[-1][3]
    moved = content[:cut].strip()
    return content[cut:] + "\n" + moved + "\n"


def build_canonical_history(requests: List[dict]) -> List[str]:
    """Corpus-wide ordered list of distinct history/background lines, in the
    order they first appear. The first HISTORY_KEEP_K of them are the canonical
    head every remediated request must start with (the oldest shared lines)."""
    seen: "OrderedDict[str, None]" = OrderedDict()
    for req in requests:
        for line in message_content(req).splitlines():
            if HISTORY_LINE_RE.match(line) and line not in seen:
                seen[line] = None
    return list(seen.keys())


def _stabilize_history(messages: List[dict], canonical_lines: List[str]
                       ) -> bool:
    """Remediate prefix-breaking truncation.

    Defective callers drop a random number of OLDEST history lines, so each
    request starts its history at a different point and nothing after it can
    be reused. The fix restores a canonical head: every request is made to
    begin with the same first K canonical lines (re-inserting any that this
    request had dropped), leaving its remaining content untouched. Re-inserted
    lines EXTEND the shared prefix rather than deleting cacheable tail tokens.
    Returns whether anything changed."""
    present = {ln for msg in messages for ln in msg["content"].splitlines()
               if HISTORY_LINE_RE.match(ln)}
    if not present:
        return False
    head = canonical_lines[:HISTORY_KEEP_K]
    missing = [ln for ln in head if ln not in present]
    if not missing:
        return False
    for msg in messages:
        if any(HISTORY_LINE_RE.match(ln)
               for ln in msg["content"].splitlines()):
            msg["content"] = "\n".join(missing) + "\n" + msg["content"]
            return True
    return False


def _rewrite_messages(req: dict, *, move_tail: bool, sort_tools: bool,
                      fix_history: bool,
                      canonical_history: List[str] = None) -> List[dict]:
    messages = copy.deepcopy(req["messages"])
    changed_any = False
    for msg in messages:
        content = msg["content"]
        if sort_tools:
            content, changed = canonical_tool_text(content)
            changed_any = changed_any or changed
        if move_tail:
            new_content = _move_volatile_to_tail(content)
            if new_content != content:
                changed_any = True
                content = new_content
        msg["content"] = content
    if fix_history and canonical_history is not None:
        changed_any = _stabilize_history(messages, canonical_history) \
            or changed_any
    return messages if changed_any else req["messages"]


def transform_tokens(req: dict, tokenizer: BPETokenizer, *,
                     move_tail: bool = False, sort_tools: bool = False,
                     fix_history: bool = False,
                     canonical_history: List[str] = None) -> List[int]:
    if not (move_tail or sort_tools or fix_history):
        return list(req["_token_ids"])
    messages = _rewrite_messages(
        req, move_tail=move_tail, sort_tools=sort_tools,
        fix_history=fix_history, canonical_history=canonical_history)
    if messages is req["messages"]:
        return list(req["_token_ids"])
    return tokenizer.encode(messages_to_wire_text(messages))


def make_transform(tokenizer: BPETokenizer, *, move_tail=False, sort_tools=False,
                   fix_history=False, canonical_history=None):
    def _t(req: dict) -> List[int]:
        return transform_tokens(
            req, tokenizer, move_tail=move_tail,
            sort_tools=sort_tools, fix_history=fix_history,
            canonical_history=canonical_history)
    return _t


def build_caller_canonical(requests: List[dict]) -> Dict[str, List[str]]:
    """Per-caller canonical history head (each caller has its own template)."""
    out: Dict[str, List[str]] = {}
    by_caller: Dict[str, List[dict]] = {}
    for req in requests:
        by_caller.setdefault(req["caller_id"], []).append(req)
    for cid, reqs in by_caller.items():
        out[cid] = build_canonical_history(reqs)
    return out


def make_caller_scoped_transform(tokenizer: BPETokenizer, requests: List[dict],
                                 *, move_tail=False, sort_tools=False,
                                 fix_history=False):
    """Transform that picks each request's own caller canonical history, so a
    single closure works over the mixed-caller request log."""
    canonical = build_caller_canonical(requests)

    def _t(req: dict) -> List[int]:
        return transform_tokens(
            req, tokenizer, move_tail=move_tail,
            sort_tools=sort_tools, fix_history=fix_history,
            canonical_history=canonical.get(req["caller_id"]))
    return _t
