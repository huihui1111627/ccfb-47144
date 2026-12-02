"""Dashboard API smoke tests via the Flask test client (no live server)."""
import pytest

from prefix_cache_sim.web.app import create_app


@pytest.fixture(scope="module")
def client(results, data_dir):
    app = create_app(data_dir, data_dir / "results")
    app.config.update(TESTING=True)
    return app.test_client()


def test_overview(client):
    r = client.get("/api/overview")
    assert r.status_code == 200
    j = r.get_json()
    assert len(j["scenario_headers"]) == 8
    assert "token_hit_rate" in j["baseline"]
    assert len(j["gpu_baseline"]) == j["meta"]["sim_params"]["n_gpus"]


def test_callers_match_all_14(client):
    j = client.get("/api/callers").get_json()
    assert len(j["callers"]) == 14
    # every non-control caller's detection matches its planted flaws
    for c in j["callers"]:
        if not c["planted_flaws"] or c["planted_flaws"] == ["F9"]:
            assert c["detection_match"]
        else:
            assert c["detection_match"], c["caller_id"]


def test_caller_detail_has_advice(client):
    j = client.get("/api/caller/support-web").get_json()
    assert j["advice"] is not None
    assert any(i["flaw_id"] == "F1" for i in j["advice"]["advice"])
    assert j["segment_view"]["segments"]


def test_attribution_endpoint(client):
    j = client.get("/api/attribution").get_json()
    assert "loss_ledger" in j and "per_flaw" in j
    assert j["loss_ledger"]["cold_start_tokens"] > 0


def test_scenarios_and_timeseries(client):
    j = client.get("/api/scenarios").get_json()
    assert len(j["scenarios"]) == 8
    t = client.get("/api/timeseries?scenario=S7-combined").get_json()
    assert t["scenario_id"] == "S7-combined"
    assert len(t["timeseries"]) > 1
    # bins carry per-caller breakdowns for the curve view
    assert "callers" in t["timeseries"][0]


def test_segment_endpoint(client):
    j = client.get("/api/segment/coding-review").get_json()
    kinds = {s["kind"] for s in j["segments"]}
    assert "tool_block" in kinds


def test_index_renders(client):
    r = client.get("/")
    assert r.status_code == 200
    assert b"prefix" in r.data.lower() or "前缀".encode() in r.data
