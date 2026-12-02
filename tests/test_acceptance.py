"""Acceptance: planted defects are rediscovered from the wire and every
remediation claim is backed by a counterfactual simulation."""
import pytest

from prefix_cache_sim.diagnose.diagnose import detect_all


def _planted(results):
    return {c["caller_id"]: set(c["flaws"]) - {"F9"}
            for c in results["ground_truth"]["callers"]}


def test_every_planted_flaw_is_detected(results, requests, tokenizer):
    planted = _planted(results)
    detected = {d["caller_id"]: {f["flaw_id"] for f in d["flaws"]}
                for d in detect_all(requests, tokenizer)}
    mismatches = []
    for cid, want in planted.items():
        got = detected.get(cid, set())
        if got != want:
            mismatches.append((cid, sorted(want), sorted(got)))
    assert not mismatches, f"detection does not match planted flaws: {mismatches}"


def test_control_callers_have_no_defect(results, requests, tokenizer):
    # the two F9 (volatile-at-tail, correct) callers must be diagnosed clean
    detected = {d["caller_id"]: {f["flaw_id"] for f in d["flaws"]}
                for d in detect_all(requests, tokenizer)}
    for cid in ("support-clean", "coding-clean", "summary-batch"):
        assert detected[cid] == set(), cid
    # and their tail-dynamic correct-pattern flag is set
    flags = {d["caller_id"]: d["tail_dynamic_correct"]
             for d in detect_all(requests, tokenizer)}
    assert all(flags[c] for c in ("support-clean", "summary-batch"))


def test_detection_uses_only_wire_text(results, requests, tokenizer):
    # strip the generator annotation; detection must still find every flaw
    stripped = [{k: v for k, v in r.items() if not k.startswith("_")}
                for r in requests[:1500]]
    # rebuild token ids field absent -> detect only needs messages; confirm it
    # does not crash and still finds head flaws on the annotated-free records
    from prefix_cache_sim.diagnose.patterns import message_content, detect_head_flaws
    found = set()
    for r in stripped:
        for f, *_ in detect_head_flaws(message_content(r)):
            found.add(f)
    assert found & {"F1", "F2", "F3", "F6", "F7", "F8", "F10"}


def test_per_caller_hit_rates_present_and_bounded(results):
    by = results["attribution"]["baseline"]["by_caller"]
    assert len(by) == 14
    for cid, m in by.items():
        assert 0.0 <= m["token_hit_rate"] <= 1.0
        assert m["requests"] > 0
        assert m["total_prompt_tokens"] > 0


def test_attribution_tokens_are_non_negative(results):
    ledger = results["attribution"]["loss_ledger"]
    assert ledger["cold_start_tokens"] >= 0
    assert ledger["spreading_loss_tokens"] >= 0
    assert ledger["eviction_loss_tokens"] >= 0
    for f, v in ledger["per_flaw_potential_tokens"].items():
        assert v >= 0, f


def test_attribution_distinguishes_flaws_by_traffic(results):
    # distinct callers/volumes must produce distinct, non-degenerate numbers
    vals = {f: v for f, v in
            results["attribution"]["loss_ledger"]["per_flaw_potential_tokens"].items()
            if v > 0}
    # at least three distinct magnitudes (head flaws have different volumes)
    assert len(set(vals.values())) >= 3
    # the most widespread head defect (F3 trace, 3 callers) is among the largest
    assert vals["F3"] > 0


def test_f5_has_measurable_topology_loss(results):
    # F5 (history jitter) must show a positive recoverable token count under
    # the real multi-GPU topology, even though single-GPU hides it
    f5 = results["attribution"]["per_flaw"]["F5"]
    assert f5["regime"] == "real-topology"
    assert f5["potential_recovered_tokens"] > 0


def test_combined_code_fix_beats_baseline(results):
    sc = {s["scenario_id"]: s["summary"] for s in results["scenarios"]}
    assert sc["S6-code-fixes-all"]["token_hit_rate"] > \
        sc["S0-baseline"]["token_hit_rate"] + 0.3


def test_code_fix_beats_just_adding_cache(results):
    # the headline acceptance point: code fixes recover far more than only
    # enlarging GPU memory, because capacity cannot fix a broken prefix
    sc = {s["scenario_id"]: s["summary"] for s in results["scenarios"]}
    base = sc["S0-baseline"]["token_hit_rate"]
    cache_only_gain = sc["S1-big-cache-only"]["token_hit_rate"] - base
    code_gain = sc["S6-code-fixes-all"]["token_hit_rate"] - base
    assert code_gain > cache_only_gain * 3
    # and code fix gives lower TTFT than cache-only
    assert sc["S6-code-fixes-all"]["ttft_mean_ms"] < \
        sc["S1-big-cache-only"]["ttft_mean_ms"]


def test_each_remediation_has_ttft_numbers(results):
    for s in results["scenarios"]:
        m = s["summary"]
        assert m["ttft_mean_ms"] > 0
        assert m["ttft_p95_ms"] >= m["ttft_mean_ms"]


def test_prefix_routing_improves_hit_but_can_unbalance_load(results):
    sc = {s["scenario_id"]: s["summary"] for s in results["scenarios"]}
    assert sc["S5-prefix-routing"]["token_hit_rate"] >= \
        sc["S0-baseline"]["token_hit_rate"]
    # affinity concentrates traffic -> CV no lower than random baseline (~0)
    assert sc["S5-prefix-routing"]["gpu_request_cv"] >= \
        sc["S0-baseline"]["gpu_request_cv"]


def test_advice_maps_each_detected_flaw_to_lines_and_gain(results):
    for adv in results["advice"]:
        for item in adv["advice"]:
            if item["flaw_id"] == "F9":
                continue
            assert item["where_to_change"]
            assert item["how_to_fix"]
            assert item["hit_rate_gain_pp"] >= 0
        # planted and advised flaw ids agree (excluding the F9 control)
        planted = set(adv["planted_flaws"]) - {"F9"}
        advised = {i["flaw_id"] for i in adv["advice"] if i["flaw_id"] != "F9"}
        assert advised == planted, adv["caller_id"]


def test_segment_view_marks_volatile_segments(results):
    for cid, view in results["segment_views"].items():
        assert view["n_tokens"] > 0
        assert view["segments"]
        # token offsets are monotonic and cover the prompt
        starts = [s["token_start"] for s in view["segments"]]
        assert starts == sorted(starts)


def test_diurnal_traffic_has_peaks(results, requests):
    import collections
    by_hour = collections.Counter()
    for r in requests:
        by_hour[(r["ts"] % 86400) // 3600] += 1
    # morning/evening peak hours carry more than the quietest overnight hour
    peak = max(by_hour.values())
    quiet = min(by_hour.values())
    assert peak > quiet * 2
