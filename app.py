# -*- coding: utf-8 -*-
"""
Web Application: 360-degree Node Portrait, Multi-hop Reasoning & GraphRAG Explorer
for Vietnamese Politicians Knowledge Graph.
Run: python app.py
"""
import os
import sys
from flask import Flask, render_template, request, jsonify

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.graph_engine import PoliticianGraphEngine
from src.llm_normalizer import DEFAULT_MODEL

app = Flask(__name__, template_folder=os.path.join(BASE_DIR, "templates"))
app.config["TEMPLATES_AUTO_RELOAD"] = True
engine = None


def get_engine():
    global engine
    if engine is None:
        engine = PoliticianGraphEngine()
    return engine


@app.route("/")
def index():
    return render_template("index.html", default_model=DEFAULT_MODEL)


@app.route("/passport/<path:pol_id>")
def passport(pol_id):
    return render_template("passport.html", pol_id=pol_id)


@app.route("/api/overview")
def api_overview():
    return jsonify(get_engine().get_overview())


@app.route("/api/global_graph")
def api_global_graph():
    full = request.args.get("full", "1") == "1"
    max_nodes = int(request.args.get("max_nodes", 55))
    return jsonify(get_engine().get_global_graph(full=full, max_nodes=max_nodes))


@app.route("/api/search")
def api_search():
    q = request.args.get("q", "")
    limit = int(request.args.get("limit", 20))
    return jsonify(get_engine().search_politicians(q, limit=limit))


@app.route("/api/portrait/<path:pol_id>")
def api_portrait(pol_id):
    hops = int(request.args.get("hops", 1))
    max_nodes = int(request.args.get("max_nodes", 28))
    include_cross = request.args.get("cross", "0") == "1"
    data = get_engine().get_node_portrait(
        pol_id, hops=hops, max_ego_nodes=max_nodes, include_cross=include_cross
    )
    if not data:
        return jsonify({"error": "Không tìm thấy chính khách."}), 404
    return jsonify(data)


@app.route("/api/passport/<path:pol_id>")
def api_passport(pol_id):
    try:
        hops = int(request.args.get("hops", 1))
        max_related = int(request.args.get("max_related", 50))
    except (TypeError, ValueError):
        return jsonify({"error": "hops và max_related phải là số nguyên."}), 400
    data = get_engine().get_career_passport(
        pol_id, hops=hops, max_related=max_related
    )
    if not data:
        return jsonify({"error": "Không tìm thấy chính khách."}), 404
    return jsonify(data)


@app.route("/api/multihop")
def api_multihop():
    source_id = request.args.get("source", "")
    target_id = request.args.get("target", "")
    mode = request.args.get("mode", "politician")
    return jsonify(get_engine().find_multihop_paths(source_id, target_id, mode=mode))


@app.route("/api/timeline_tiers")
def api_timeline_tiers():
    year = int(request.args.get("year", 2026))
    return jsonify(get_engine().get_timeline_tier_counts(year))


@app.route("/api/timeline")
def api_timeline():
    year = int(request.args.get("year", 2026))
    top_k = int(request.args.get("top_k", 90))
    rm_raw = request.args.get("remove", "")
    remove_ids = [x.strip() for x in rm_raw.split(",") if x.strip()] if rm_raw else None
    t_raw = request.args.get("tiers", "")
    tiers = [int(x) for x in t_raw.split(",") if x.strip().isdigit()] if t_raw else None
    return jsonify(get_engine().get_timeline_snapshot(year, top_k=top_k, remove_ids=remove_ids, tiers=tiers))


@app.route("/api/timeline_compare")
def api_timeline_compare():
    ya = int(request.args.get("year_a", 2016))
    yb = int(request.args.get("year_b", 2026))
    t_raw = request.args.get("tiers", "")
    tiers = [int(x) for x in t_raw.split(",") if x.strip().isdigit()] if t_raw else None
    return jsonify(get_engine().compare_timeline_years(ya, yb, tiers=tiers))


@app.route("/api/timeline_affinity")
def api_timeline_affinity():
    year = int(request.args.get("year", 2026))
    ids = [x.strip() for x in request.args.get("ids", "").split(",") if x.strip()]
    return jsonify(get_engine().get_timeline_affinity(year, ids))


@app.route("/api/analyze_group", methods=["GET", "POST"])
def api_analyze_group():
    body = request.get_json(silent=True) or {}
    raw_ids = body.get("ids") if isinstance(body.get("ids"), list) else None
    if raw_ids is None and request.args.get("ids"):
        raw_ids = [x.strip() for x in request.args.get("ids").split(",") if x.strip()]
    mode = body.get("mode") or request.args.get("mode", "politician")
    max_paths = int(body.get("max_paths") or request.args.get("max_paths", 5))
    max_hops = int(body.get("max_hops") or request.args.get("max_hops", 5))
    return jsonify(get_engine().analyze_group(raw_ids or [], mode=mode, max_paths=max_paths, max_hops=max_hops))


@app.route("/api/compare")
def api_compare():
    a = request.args.get("a", "")
    b = request.args.get("b", "")
    return jsonify(get_engine().compare_politicians(a, b))


@app.route("/api/simulate_removal", methods=["GET", "POST"])
def api_simulate_removal():
    body = request.get_json(silent=True) or {}
    if isinstance(body.get("strategies"), list):
        result = get_engine().simulate_removal_scenarios(body["strategies"])
        return jsonify(result), (200 if result.get("ok") else 400)

    raw_ids = body.get("ids") if isinstance(body.get("ids"), list) else None
    if raw_ids is None and request.args.get("ids"):
        raw_ids = [x.strip() for x in request.args.get("ids").split(",") if x.strip()]
    try:
        top_k = int(body.get("top_k") or request.args.get("top_k", 3))
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "top_k phải là số nguyên."}), 400
    metric = body.get("metric") or request.args.get("metric", "betweenness")
    result = get_engine().simulate_node_removal(ids=raw_ids, top_k=top_k, metric=metric)
    return jsonify(result), (200 if result.get("ok") else 400)


@app.route("/api/graphrag/portrait", methods=["POST"])
def api_graphrag_portrait():
    body = request.get_json(silent=True) or {}
    pol_id = body.get("pol_id", "")
    question = body.get("question")
    model = body.get("model", DEFAULT_MODEL)
    return jsonify(get_engine().graphrag_portrait(pol_id, question=question, model=model))


@app.route("/api/graphrag/multihop", methods=["POST"])
def api_graphrag_multihop():
    body = request.get_json(silent=True) or {}
    source_id = body.get("source_id", "")
    target_id = body.get("target_id", "")
    mode = body.get("mode", "politician")
    model = body.get("model", DEFAULT_MODEL)
    return jsonify(get_engine().graphrag_multihop(source_id, target_id, mode=mode, model=model))


@app.route("/api/graphrag/query", methods=["POST"])
def api_graphrag_query():
    body = request.get_json(silent=True) or {}
    query = body.get("query", "")
    pol_id = body.get("pol_id")
    source_id = body.get("source_id")
    target_id = body.get("target_id")
    multihop_space = body.get("multihop_space", "politician")
    history = body.get("history") or []
    model = body.get("model", DEFAULT_MODEL)
    return jsonify(
        get_engine().graphrag_dispatch(
            query_text=query,
            current_pol_id=pol_id,
            source_id=source_id,
            target_id=target_id,
            multihop_space=multihop_space,
            model=model,
            history=history,
        )
    )


if __name__ == "__main__":
    print("Đang nạp Đồ thị tri thức và tính chỉ số SNA...", flush=True)
    get_engine()
    print("Khởi động Web App tại http://127.0.0.1:5000", flush=True)
    app.run(host="127.0.0.1", port=5000, debug=False)
