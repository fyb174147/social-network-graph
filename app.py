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


@app.route("/api/multihop")
def api_multihop():
    source_id = request.args.get("source", "")
    target_id = request.args.get("target", "")
    mode = request.args.get("mode", "politician")
    return jsonify(get_engine().find_multihop_paths(source_id, target_id, mode=mode))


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
