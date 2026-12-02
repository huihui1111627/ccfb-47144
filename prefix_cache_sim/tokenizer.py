"""Deterministic sub-word tokenizer (BPE) with real pre-tokenization.

No external dependency (no tiktoken/huggingface). The merge table is trained
on the generator's corpus and persisted to JSON, so every component
(generator / simulator / diagnosis) sees exactly the same token granularity.

Pre-tokenization follows the GPT-2 style split:
  - contractions and punctuation kept as individual tokens
  - runs of letters / numbers / whitespace kept together, then BPE-merged
"""
from __future__ import annotations

import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

# Standard-library equivalent of the GPT-2 pretokenizer pattern. Python 3.9's
# `re` lacks Unicode property classes (\p{L}); the synthetic corpus is ASCII,
# so letter/number runs use \w with explicit underscore exclusion. If a CJK
# corpus is ever used, swap in the third-party `regex` package pattern below.
try:
    import regex as _re_mod  # type: ignore
    _PAT = _re_mod.compile(
        r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
        _re_mod.UNICODE,
    )
except ImportError:
    # \w keeps underscore inside a word (identifiers like send_email stay one
    # pretoken, mirroring how real BPE tokenizers treat the underscore bond)
    _PAT = re.compile(
        r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z_]\w*| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+""",
    )


def pretokenize(text: str) -> List[str]:
    return _PAT.findall(text)


class BPETokenizer:
    def __init__(self, merges: List[Tuple[str, str]], vocab: List[str]):
        # merges in application order (rank = index)
        self.merges = list(merges)
        self.merge_rank: Dict[Tuple[str, str], int] = {
            pair: i for i, pair in enumerate(self.merges)
        }
        self.vocab = list(vocab)
        self.token_to_id: Dict[str, int] = {tok: i for i, tok in enumerate(self.vocab)}
        # every single character is guaranteed encodable (OOV -> char tokens)
        for ch in vocab:
            pass

    # ------------------------------------------------------------------ train
    @classmethod
    def train(cls, texts: Sequence[str], max_merges: int = 4000) -> "BPETokenizer":
        # word frequencies after pre-tokenization (each prompt repeats the
        # same template words thousands of times, so distinct words are few)
        word_counts: Counter = Counter()
        for text in texts:
            word_counts.update(pretokenize(text))

        symbols: set = set()
        word_pieces: Dict[str, List[str]] = {}
        # pair -> total frequency across the corpus, maintained incrementally
        pair_counts: Counter = Counter()
        pair_index: Dict[Tuple[str, str], set] = {}

        for word, count in word_counts.items():
            pieces = list(word)
            word_pieces[word] = pieces
            symbols.update(pieces)
            for pair in zip(pieces, pieces[1:]):
                pair_counts[pair] += count
                pair_index.setdefault(pair, set()).add(word)

        merges: List[Tuple[str, str]] = []
        for _ in range(max_merges):
            if not pair_counts:
                break
            # deterministic tie-break: highest frequency, then lexicographic
            best_pair = min(
                pair_counts,
                key=lambda p: (-pair_counts[p], p[0], p[1]),
            )
            if pair_counts[best_pair] < 2:
                break
            a, b = best_pair
            merged = a + b
            symbols.add(merged)
            merges.append(best_pair)

            # only words containing this pair need to be re-walked
            affected = list(pair_index.get(best_pair, ()))
            # drop the merged pair before the local updates
            pair_index.pop(best_pair, None)
            del pair_counts[best_pair]
            for word in affected:
                count = word_counts[word]
                old = word_pieces[word]
                new: List[str] = []
                i = 0
                while i < len(old):
                    if i < len(old) - 1 and old[i] == a and old[i + 1] == b:
                        new.append(merged)
                        i += 2
                    else:
                        new.append(old[i])
                        i += 1
                if new == old:
                    continue  # pair no longer adjacent in this word
                # remove this word's contribution from old pair counts ...
                for pair in zip(old, old[1:]):
                    pair_counts[pair] -= count
                    if pair_counts[pair] <= 0:
                        del pair_counts[pair]
                        pair_index.pop(pair, None)
                    else:
                        pair_index.get(pair, set()).discard(word)
                # ... and add its new pair contributions
                for pair in zip(new, new[1:]):
                    pair_counts[pair] += count
                    pair_index.setdefault(pair, set()).add(word)
                word_pieces[word] = new

        # vocab: characters first (single-char coverage guarantee), then merges
        base_chars = sorted(c for c in symbols if len(c) == 1)
        extra = sorted(c for c in symbols if len(c) > 1)
        vocab = base_chars + extra
        return cls(merges, vocab)

    # ----------------------------------------------------------------- encode
    def encode(self, text: str) -> List[int]:
        return [self.token_to_id[t] for t in self.encode_tokens(text)]

    @lru_cache(maxsize=200_000)
    def _encode_word(self, word: str) -> Tuple[str, ...]:
        pieces = list(word)
        while len(pieces) > 1:
            best_rank = None
            best_idx = -1
            for i, pair in enumerate(zip(pieces, pieces[1:])):
                rank = self.merge_rank.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_idx = i
            if best_rank is None:
                break
            pieces = (
                pieces[:best_idx]
                + [pieces[best_idx] + pieces[best_idx + 1]]
                + pieces[best_idx + 2:]
            )
        return tuple(pieces)

    def encode_tokens(self, text: str) -> List[str]:
        out: List[str] = []
        for word in pretokenize(text):
            out.extend(self._encode_word(word))
        return out

    def decode(self, ids: Sequence[int]) -> str:
        return "".join(self.vocab[i] for i in ids)

    # ------------------------------------------------------------- serialize
    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump({"merges": self.merges, "vocab": self.vocab}, f,
                      ensure_ascii=False)

    @classmethod
    def load(cls, path: Path) -> "BPETokenizer":
        with Path(path).open("r", encoding="utf-8") as f:
            data = json.load(f)
        return cls([tuple(m) for m in data["merges"]], data["vocab"])

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)
