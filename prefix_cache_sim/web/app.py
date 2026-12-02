"""Flask dashboard: read-only visualization over pipeline artifacts."""
from __future__ import annotations

import json
from pathlib import Path

from flask import Flask, jsonify, render_template, request


def create_app(data_dir: Path, result_dir: Path) -> Flask:
    data_dir = Path(data_dir)
    result_dir = Path(result_dir)
    app = Flask(__name__, template_folder="templates",
                static_folder="static")

    def load_results() -> dict:
        with (result_dir / "results.json").open("r", encoding="utf-8") as f:
            return json.load(f)

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/api/overview")
    def api_overview():
        r = load_results()
        return jsonify({
            "meta": r["meta"],
            "baseline": r["scenarios"][0]["summary"],
            "combined": next(s["summary"] for s in r["scenarios"]
                             if s["scenario_id"] == "S7-combined"),
            "scenario_headers": [
                {"id": s["scenario_id"], "title": s["title"],
                 "summary": s["summary"]}
                for s in r["scenarios"]],
            "gpu_baseline": r["attribution"]["baseline"]["gpu"],
            "gpu_combined": next(s["gpu"] for s in r["scenarios"]
                                 if s["scenario_id"] == "S7-combined"),
        })

    @app.route("/api/callers")
    def api_callers():
        r = load_results()
        gt = {c["caller_id"]: c for c in r["ground_truth"]["callers"]}
        base_by = r["attribution"]["baseline"]["by_caller"]
        rows = []
        for adv in r["advice"]:
            cid = adv["caller_id"]
            rows.append({
                "caller_id": cid,
                "name": adv["name"],
                "line": adv["line"],
                "planted_flaws": adv["planted_flaws"],
                "detected_flaw_ids": adv["detected_flaw_ids"],
                "detection_match":
                    set(adv["detected_flaw_ids"])
                    == (set(adv["planted_flaws"]) - {"F9"}),
                "baseline_hit_rate": adv["baseline_hit_rate"],
                "baseline_ttft_p95_ms": adv["baseline_ttft_p95_ms"],
                "total_hit_rate_gain_pp": adv["total_hit_rate_gain_pp"],
                "expected_hit_rate_after": adv["expected_hit_rate_after"],
                "requests": base_by.get(cid, {}).get("requests", 0),
                "mean_prompt_tokens":
                    base_by.get(cid, {}).get("mean_prompt_tokens", 0),
            })
        return jsonify({"callers": rows,
                        "flaw_catalog": r["ground_truth"]["flaw_catalog"]})

    @app.route("/api/caller/<caller_id>")
    def api_caller_detail(caller_id):
        r = load_results()
        adv = next((a for a in r["advice"]
                    if a["caller_id"] == caller_id), None)
        det = next((d for d in r["detections"]
                    if d["caller_id"] == caller_id), None)
        seg = r["segment_views"].get(caller_id)
        recovery = r["attribution"]["caller_flaw_recovery"].get(caller_id, {})
        per_scenario = {
            s["scenario_id"]: s["by_caller"].get(caller_id)
            for s in r["scenarios"]}
        return jsonify({
            "advice": adv,
            "detection": det,
            "segment_view": seg,
            "flaw_recovery_tokens": recovery,
            "per_scenario": per_scenario,
        })

    @app.route("/api/attribution")
    def api_attribution():
        r = load_results()
        return jsonify({
            "loss_ledger": r["attribution"]["loss_ledger"],
            "per_flaw": r["attribution"]["per_flaw"],
            "baseline_summary": r["attribution"]["baseline"]["summary"],
            "ideal_summary": r["attribution"]["ideal"]["summary"],
            "single_gpu_summary":
                r["attribution"]["single_gpu"]["summary"],
            "big_cache_summary": r["attribution"]["big_cache"]["summary"],
            "flaw_catalog": r["ground_truth"]["flaw_catalog"],
        })

    @app.route("/api/scenarios")
    def api_scenarios():
        r = load_results()
        return jsonify({
            "scenarios": [
                {"id": s["scenario_id"], "title": s["title"],
                 "params": s["params"], "summary": s["summary"],
                 "gpu": s["gpu"]}
                for s in r["scenarios"]]
        })

    @app.route("/api/timeseries")
    def api_timeseries():
        r = load_results()
        scenario_id = request.args.get("scenario", "S0-baseline")
        s = next((x for x in r["scenarios"]
                  if x["scenario_id"] == scenario_id), r["scenarios"][0])
        return jsonify({"scenario_id": s["scenario_id"],
                        "timeseries": s["timeseries"]})

    @app.route("/api/segment/<caller_id>")
    def api_segment(caller_id):
        r = load_results()
        return jsonify(r["segment_views"].get(caller_id, {}))

    return app
