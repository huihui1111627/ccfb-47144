"""Simulated per-GPU prefix KV cache.

Real inference engines (vLLM / SGLang / TensorRT-LLM) store KV at block
granularity and only cache *prefixes*. We model the same thing:

  * tokens are grouped into fixed-size blocks (default 16);
  * a prefix tree (radix-style) of cached blocks lives on each GPU;
  * lookup walks the tree block by block and returns the longest cached prefix;
  * uncached prefix blocks are inserted; trailing blocks of a request are
    never cached (they are not a prefix another request can extend);
  * capacity is measured in cached blocks; LRU eviction reclaims a block and
    its whole subtree (a child block is meaningless without its ancestor).

Everything is token-id based, so granularity matches the trained tokenizer.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

BLOCK_SIZE = 16


@dataclass
class LookupResult:
    cached_tokens: int           # exact reusable prefix length in tokens
    cached_blocks: int           # complete blocks reusable
    inserted_blocks: int         # blocks this request had to fill
    evicted_blocks: int
    cache_blocks_after: int
    # reusable prefix at block granularity (multiple of BLOCK_SIZE)
    reusable_block_tokens: int


class _Node:
    __slots__ = ("block_id", "children", "depth", "parent")

    def __init__(self, block_id: Optional[int], depth: int,
                 parent: "Optional[_Node]" = None):
        self.block_id = block_id          # None only for the root
        self.children: Dict[Tuple[int, ...], "_Node"] = {}
        self.depth = depth
        self.parent = parent


class GPUPrefixCache:
    def __init__(self, gpu_id: int, block_capacity: int,
                 block_size: int = BLOCK_SIZE):
        self.gpu_id = gpu_id
        self.block_capacity = block_capacity
        self.block_size = block_size
        self.root = _Node(None, 0)
        # block_id -> (token tuple, node); LRU order, most recent last
        self.blocks: "OrderedDict[int, Tuple[Tuple[int, ...], _Node]]" = OrderedDict()
        self._next_id = 0
        self.stats = {
            "lookups": 0, "hits": 0, "partial_hits": 0, "misses": 0,
            "tokens_requested": 0, "tokens_served_from_cache": 0,
            "blocks_inserted": 0, "blocks_evicted": 0,
        }

    # ------------------------------------------------------------- internals
    def _new_block_id(self) -> int:
        bid = self._next_id
        self._next_id += 1
        return bid

    def _evict_one(self) -> int:
        """Evict the LRU block and its whole subtree. Returns blocks freed."""
        if not self.blocks:
            return 0
        _bid, (_tup, node) = next(iter(self.blocks.items()))
        freed = 0
        stack = [node]
        while stack:
            cur = stack.pop()
            for child in cur.children.values():
                stack.append(child)
            if cur.block_id is not None and cur.block_id in self.blocks:
                del self.blocks[cur.block_id]
                freed += 1
        # detach the evicted subtree from its parent
        if node.parent is not None:
            for key, child in list(node.parent.children.items()):
                if child is node:
                    del node.parent.children[key]
        self.stats["blocks_evicted"] += freed
        return freed

    def _ensure_capacity(self, need: int) -> int:
        evicted = 0
        while len(self.blocks) + need > self.block_capacity:
            freed = self._evict_one()
            if freed == 0:
                break
            evicted += freed
        return evicted

    def _touch(self, block_id: int) -> None:
        if block_id in self.blocks:
            self.blocks.move_to_end(block_id)

    # ---------------------------------------------------------------- lookup
    def lookup_and_fill(self, token_ids: List[int],
                        blocks: List[Tuple[int, ...]] = None) -> LookupResult:
        self.stats["lookups"] += 1
        self.stats["tokens_requested"] += len(token_ids)
        bs = self.block_size
        if blocks is None:
            blocks = [tuple(token_ids[i:i + bs])
                      for i in range(0, len(token_ids), bs)]
        node = self.root
        cached_blocks = 0
        for block in blocks:
            nxt = node.children.get(block)
            if nxt is None:
                break
            cached_blocks += 1
            self._touch(nxt.block_id)
            node = nxt

        cached_tokens = min(cached_blocks * bs, len(token_ids))
        self.stats["tokens_served_from_cache"] += cached_tokens

        # insert only this request's *prefix* blocks. blocks beyond the first
        # missing one are trailing decode material and must not become cached
        # prefixes another request could extend.
        inserted = 0
        evicted = 0
        for block in blocks[cached_blocks:]:
            if len(self.blocks) >= self.block_capacity:
                evicted += self._ensure_capacity(1)
                if len(self.blocks) >= self.block_capacity:
                    break
            bid = self._new_block_id()
            child = _Node(bid, node.depth + 1, parent=node)
            node.children[block] = child
            self.blocks[bid] = (block, child)
            node = child
            inserted += 1

        if cached_blocks == 0:
            self.stats["misses"] += 1
        elif cached_blocks == len(blocks):
            self.stats["hits"] += 1
        else:
            self.stats["partial_hits"] += 1
        self.stats["blocks_inserted"] += inserted

        return LookupResult(
            cached_tokens=cached_tokens,
            cached_blocks=cached_blocks,
            inserted_blocks=inserted,
            evicted_blocks=evicted,
            cache_blocks_after=len(self.blocks),
            reusable_block_tokens=cached_blocks * bs,
        )

    # ----------------------------------------------------------- introspection
    def snapshot_prefixes(self, limit: int = 12) -> List[dict]:
        out = []
        stack = [(self.root, (), 0)]
        leaves = []
        while stack:
            node, tup, depth = stack.pop()
            if not node.children:
                leaves.append((depth, tup))
            for block, child in node.children.items():
                stack.append((child, tup + block, depth + 1))
        leaves.sort(key=lambda x: (-x[0], x[1]))
        for depth, tup in leaves[:limit]:
            out.append({
                "gpu_id": self.gpu_id,
                "depth_blocks": depth,
                "tokens": len(tup),
                "prefix_token_ids": list(tup[:64]),
            })
        return out

    def utilization(self) -> float:
        return len(self.blocks) / self.block_capacity if self.block_capacity else 0.0
