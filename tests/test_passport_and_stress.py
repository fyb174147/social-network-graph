# -*- coding: utf-8 -*-
import networkx as nx
import pytest

from src.graph_engine import PoliticianGraphEngine


@pytest.fixture
def engine():
    graph = nx.MultiDiGraph()
    people = {
        "p1": "Nguyễn An",
        "p2": "Trần Bình",
        "p3": "Lê Cường",
        "p4": "Phạm Dũng",
        "p5": "Vũ Em",
    }
    for node_id, name in people.items():
        graph.add_node(node_id, label="Politician", name=name, hometown="Hà Nội")
    graph.add_node("loc-hn", label="Location", name="Hà Nội")
    graph.add_edge("p1", "loc-hn", type="NATIVE_OF")

    projected = nx.Graph()
    projected.add_nodes_from(people)
    projected.add_edges_from([
        ("p1", "p2"),
        ("p2", "p3"),
        ("p3", "p4"),
        ("p1", "p3"),
    ])

    instance = PoliticianGraphEngine.__new__(PoliticianGraphEngine)
    instance.G = graph
    instance.subG = projected
    instance.degree_scores = nx.degree_centrality(projected)
    instance.pagerank_scores = {node: 0.2 for node in projected.nodes}
    instance.betweenness_scores = nx.betweenness_centrality(projected)
    instance.degree_ranks = {}
    instance.pagerank_ranks = {}
    instance.betweenness_ranks = {}
    instance.node_community = {"p1": 1}
    instance.community_info = {1: {"size": 4, "hubs": []}}
    instance.wiki_titles = {"p1": "Nguyễn An"}

    portrait = {
        "profile": {
            "id": "p1",
            "name": "Nguyễn An",
            "birth_year": "1960",
            "death_year": "",
            "hometown": "Hà Nội",
            "education": "Đại học",
            "party": "1980",
            "wiki_url": "https://vi.wikipedia.org/wiki/Nguyễn_An",
        },
        "sna": {
            "pagerank": 0.2,
            "pagerank_rank": 2,
            "betweenness": 0.5,
            "betweenness_rank": 1,
            "degree_centrality": 0.75,
            "degree_rank": 1,
            "sub_degree": 3,
            "kg_degree": 4,
            "community_id": 1,
            "community_size": 4,
            "community_hubs": [],
        },
        "timeline": [
            {
                "year": 1980,
                "end_year": 1983,
                "type": "HELD_POSITION",
                "title": "Bí thư tỉnh ủy",
                "detail": "Giữ chức vụ",
                "evidence": "Nguồn mốc đầu tiên",
            },
            {
                "year": 1990,
                "end_year": 0,
                "type": "TRANSFERRED_TO",
                "title": "Luân chuyển tới Trung ương",
                "detail": "LOCAL_TO_CENTRAL",
                "evidence": "Nguồn điều động",
            },
            {
                "year": 1990,
                "end_year": 0,
                "type": "TRANSFERRED_TO",
                "title": "Luân chuyển tới Trung ương",
                "detail": "LOCAL_TO_CENTRAL",
                "evidence": "Nguồn điều động",
            },
            {
                "year": 1995,
                "end_year": 0,
                "type": "PROMOTED_TO_CENTRAL",
                "title": "Bộ trưởng",
                "detail": "Bổ nhiệm cấp Trung ương",
                "evidence": "Nguồn thăng tiến",
            },
        ],
        "positions": [
            {"id": "pos-1", "name": "Bí thư tỉnh ủy", "start_year": 1980, "end_year": 1983},
            {"id": "pos-2", "name": "Bộ trưởng", "start_year": 1995, "end_year": None},
        ],
        "organizations": [
            {"id": "org-1", "name": "Tỉnh ủy", "role": "Bí thư", "start_year": 1980, "end_year": 1983, "is_central": False}
        ],
    }
    instance.get_node_portrait = lambda pol_id, hops=1, max_ego_nodes=30, include_cross=False: portrait if pol_id == "p1" else None
    return instance


def test_career_passport_has_stable_groups_and_evidence(engine):
    result = engine.get_career_passport("p1", hops=2, max_related=3)

    assert set(result) == {
        "profile",
        "fingerprint",
        "career_journey",
        "positions",
        "organizations",
        "locations",
        "milestones",
        "related_people",
        "sources",
        "warnings",
    }
    assert len(result["career_journey"]) == 3
    assert result["career_journey"][0]["start_year"] == 1980
    assert result["career_journey"][1]["source_url"] == result["profile"]["wiki_url"]
    assert any(item["type"] == "promoted_to_central" for item in result["milestones"])
    assert result["locations"][0]["name"] == "Hà Nội"
    assert len(result["related_people"]) == 3
    assert result["related_people"][0]["distance"] == 1


def test_career_passport_unknown_person_returns_none(engine):
    assert engine.get_career_passport("missing") is None


def test_stress_lab_repeats_seed_and_compares_independent_scenarios(engine):
    result = engine.simulate_removal_scenarios([
        {"type": "random", "percentage": 20, "seed": 7},
        {"type": "betweenness", "top_k": 1},
        {"type": "selected", "ids": ["p2"]},
    ])

    assert result["ok"] is True
    assert result["baseline"]["nodes"] == 5
    assert len(result["scenarios"]) == 3
    random_scenario = result["scenarios"][0]
    assert random_scenario["removed_ids"] == ["p3"]
    assert random_scenario["after"]["edges_lost"] >= 1
    assert "new_bridges" in random_scenario
    assert result["scenarios"][1]["removed_ids"] != result["scenarios"][2]["removed_ids"]

    repeated = engine.simulate_removal_scenarios([
        {"type": "random", "percentage": 20, "seed": 7}
    ])
    assert repeated["scenarios"][0]["removed_ids"] == random_scenario["removed_ids"]


def test_stress_lab_rejects_invalid_strategy(engine):
    result = engine.simulate_removal_scenarios([{"type": "random", "percentage": 50, "seed": 1}])

    assert result["ok"] is False
    assert "25%" in result["error"]


def test_flask_routes_preserve_errors_and_expose_new_contract(engine, monkeypatch):
    import app as web_app

    monkeypatch.setattr(web_app, "engine", engine)
    client = web_app.app.test_client()

    missing = client.get("/api/passport/missing")
    assert missing.status_code == 404
    assert missing.get_json()["error"]

    passport = client.get("/api/passport/p1?hops=2&max_related=2")
    assert passport.status_code == 200
    assert len(passport.get_json()["related_people"]) == 2

    stress = client.post(
        "/api/simulate_removal",
        json={"strategies": [{"type": "selected", "ids": ["p2"]}]},
    )
    assert stress.status_code == 200
    assert stress.get_json()["scenarios"][0]["removed_ids"] == ["p2"]
