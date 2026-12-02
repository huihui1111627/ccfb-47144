"""Pytest fixtures: build a small but complete dataset once per session."""
import pytest

from prefix_cache_sim.diagnose.pipeline import run_pipeline
from prefix_cache_sim.engine.simulator import SimParams
from prefix_cache_sim.generator.traffic import build_traffic
from prefix_cache_sim.tokenizer import BPETokenizer
from prefix_cache_sim.diagnose.transforms import render_wire


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("pcs_data")
    build_traffic(d, days=1, seed=20251201)
    return d


@pytest.fixture(scope="session")
def tokenizer(data_dir):
    return BPETokenizer.load(data_dir / "tokenizer.json")


@pytest.fixture(scope="session")
def requests(data_dir):
    import json
    with (data_dir / "requests.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


@pytest.fixture(scope="session")
def results(data_dir):
    params = SimParams()  # default 2 GPUs, bounded capacity, concurrency 1
    return run_pipeline(
        data_dir, data_dir / "results", days=1, seed=20251201,
        regenerate=False, base_params=params)
