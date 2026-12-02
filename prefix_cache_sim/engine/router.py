"""Request routers (the part that spreads prefixes across GPUs)."""
from __future__ import annotations

from typing import List


def fnv1a_64(data: bytes) -> int:
    """FNV-1a 64-bit: deterministic, allocation-free, no hash-length cap."""
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


class Router:
    def __init__(self, kind: str, n_gpus: int, seed: int = 7):
        assert kind in ("random", "roundrobin", "caller", "prefix")
        self.kind = kind
        self.n_gpus = n_gpus
        self._rr = 0
        # deterministic pseudo-random sequence independent of the RNG used
        # for traffic generation, so router changes don't perturb the data
        self._seq = self._lcg(seed)

    @staticmethod
    def _lcg(seed: int):
        state = seed & 0xFFFFFFFF
        while True:
            state = (1103515245 * state + 12345) & 0x7FFFFFFF
            yield state

    def pick(self, caller_id: str, token_ids: List[int]) -> int:
        if self.kind == "random":
            return next(self._seq) % self.n_gpus
        if self.kind == "roundrobin":
            g = self._rr % self.n_gpus
            self._rr += 1
            return g
        if self.kind == "caller":
            return fnv1a_64(caller_id.encode()) % self.n_gpus
        # prefix affinity: hash caller + first 64 token ids. Requests sharing
        # a real prefix share a routing key even without caller metadata.
        head = caller_id + "|" + ",".join(map(str, token_ids[:64]))
        return fnv1a_64(head.encode()) % self.n_gpus
