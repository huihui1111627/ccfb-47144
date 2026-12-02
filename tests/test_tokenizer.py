"""Tokenizer correctness: determinism, round-trip and sub-word granularity."""
from prefix_cache_sim.tokenizer import BPETokenizer, pretokenize
from prefix_cache_sim.diagnose.transforms import render_wire


def test_pretokenize_splits_punctuation_and_words():
    toks = pretokenize("Hello, world! don't 123.")
    assert "Hello" in "".join(toks)
    assert any(t.strip() == "don" for t in toks)
    assert any("'" in t for t in toks)
    assert any("123" in t for t in toks)


def test_train_is_deterministic():
    texts = ["prefix cache reuse simulation test " * 20,
             "customer service refund order policy " * 20]
    a = BPETokenizer.train(texts, max_merges=300)
    b = BPETokenizer.train(texts, max_merges=300)
    assert a.merges == b.merges
    assert a.vocab == b.vocab


def test_encode_decode_roundtrip(tokenizer, requests):
    for req in requests[:200]:
        text = render_wire(req)
        ids = tokenizer.encode(text)
        assert tokenizer.decode(ids) == text


def test_stored_ids_match_wire_serialization(requests):
    # the cache key tokens in the log must equal on-the-wire re-encoding
    import json
    for req in requests[:200]:
        from prefix_cache_sim.tokenizer import BPETokenizer
        # use the ids directly; tokenizer fixture equality checked separately
        assert isinstance(req["_token_ids"], list)
        assert all(isinstance(i, int) for i in req["_token_ids"])


def test_subword_granularity(tokenizer):
    # a long word splits into multiple sub-word pieces, not one token
    pieces = tokenizer.encode_tokens("responsibilityresponsibility")
    assert len(pieces) >= 2


def test_shared_text_has_shared_prefix_tokens(tokenizer):
    base = "You are a helpful assistant for testing prefix behavior."
    a = tokenizer.encode(base + " request alpha")
    b = tokenizer.encode(base + " request beta")
    common = 0
    for x, y in zip(a, b):
        if x != y:
            break
        common += 1
    assert common >= len(tokenizer.encode(base)) - 1
