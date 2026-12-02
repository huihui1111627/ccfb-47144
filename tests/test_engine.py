"""Prefix cache, router and simulator mechanics."""
from prefix_cache_sim.engine.cache import GPUPrefixCache, BLOCK_SIZE
from prefix_cache_sim.engine.router import Router, fnv1a_64
from prefix_cache_sim.engine.simulator import Simulator, SimParams


def test_full_then_partial_prefix_hit():
    cache = GPUPrefixCache(0, block_capacity=1000)
    ids = list(range(128))
    r1 = cache.lookup_and_fill(ids)
    assert r1.cached_blocks == 0          # cold start
    # identical request: every block cached
    r2 = cache.lookup_and_fill(ids)
    assert r2.cached_blocks == len(ids) // BLOCK_SIZE
    # shorter prefix of the same tokens: full prefix hit
    r3 = cache.lookup_and_fill(ids[:64])
    assert r3.cached_blocks == 64 // BLOCK_SIZE


def test_divergent_first_token_means_no_reuse():
    cache = GPUPrefixCache(0, block_capacity=1000)
    cache.lookup_and_fill(list(range(64)))
    r = cache.lookup_and_fill([999] + list(range(1, 64)))
    assert r.cached_blocks == 0


def test_lru_eviction_frees_capacity():
    cap = 4
    cache = GPUPrefixCache(0, block_capacity=cap)
    # distinct prefixes so each fills unique blocks
    for seed in range(6):
        cache.lookup_and_fill([seed * 1000 + i for i in range(BLOCK_SIZE)])
    assert len(cache.blocks) <= cap
    assert cache.stats["blocks_evicted"] > 0


def test_eviction_of_ancestor_removes_subtree():
    cache = GPUPrefixCache(0, block_capacity=2)
    cache.lookup_and_fill(list(range(BLOCK_SIZE * 2)))
    # force eviction pressure with unrelated prefixes
    for seed in range(1, 6):
        cache.lookup_and_fill([7000 + seed * 100 + i for i in range(BLOCK_SIZE)])
    # no dangling nodes: every reachable node has a live block id
    seen = set()
    stack = [cache.root]
    while stack:
        n = stack.pop()
        if n.block_id is not None:
            assert n.block_id in cache.blocks
            seen.add(n.block_id)
        stack.extend(n.children.values())
    assert seen == set(cache.blocks.keys())


def test_router_prefix_affinity_is_stable():
    r = Router("prefix", n_gpus=4)
    ids = list(range(128))
    g1 = r.pick("caller-x", ids)
    g2 = r.pick("caller-x", ids)
    assert g1 == g2
    # same prefix head -> same GPU even if tails differ
    g3 = r.pick("caller-x", ids[:64] + [4242])
    assert g3 == g1


def test_random_router_spreads_across_gpus():
    r = Router("random", n_gpus=4)
    picks = {r.pick("c", [i]) for i in range(40)}
    assert len(picks) >= 2


def test_fnv_deterministic():
    assert fnv1a_64(b"abc") == fnv1a_64(b"abc")
    assert fnv1a_64(b"abc") != fnv1a_64(b"abd")


def test_simulator_queues_under_saturation():
    # many long prompts arriving at once, one prefill slot -> queue builds
    reqs = []
    for i in range(40):
        reqs.append({
            "request_id": f"r{i}", "caller_id": "c", "ts": i // 10,
            "_token_ids": list(range(256)),
        })
    p = SimParams(n_gpus=1, block_capacity=1000, max_concurrency=1)
    recs = Simulator(p).run(reqs)
    assert max(r.queue_ms for r in recs) > 0
    # a cache-friendly second wave on the SAME warm engine should cost less
    # compute (cached prefix read vs full recompute) than the cold first wave
    p2 = SimParams(n_gpus=1, block_capacity=1000, max_concurrency=8)
    sim = Simulator(p2)
    first = sim.run(reqs)
    second = sim.run(reqs)
    assert sum(r.compute_ms for r in second) < sum(r.compute_ms for r in first)
