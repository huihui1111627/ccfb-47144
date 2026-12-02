"""Canonical wire serialization shared by generator, simulator and diagnosis.

The prefix cache keys on exactly this byte string, so every component must
derive token ids from it — otherwise the simulated cache would not match the
real gateway behavior.
"""
from __future__ import annotations

from typing import List


def messages_to_wire_text(messages: List[dict]) -> str:
    return "".join(m["role"] + ":" + m["content"] for m in messages)
