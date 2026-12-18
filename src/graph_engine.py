# -*- coding: utf-8 -*-
"""
Graph Engine for 360-degree Node Portrait, Multi-hop Reasoning, and GraphRAG.
Loads the exported Knowledge Graph (nodes.csv, edges.csv) and analytics summary
to power interactive exploration, shortest/multi-hop path discovery, and local LLM RAG.
"""
import os
import csv
import json
import requests
import networkx as nx
from collections import defaultdict
from networkx.algorithms.community import greedy_modularity_communities

from src.config import EXPORT_DIR, PROCESSED_DATA_DIR
from src.llm_normalizer import OLLAMA_CHAT_URL, DEFAULT_MODEL


NODE_COLORS = {
    "Politician": "#2563EB",   # Blue
    "Position": "#059669",     # Emerald
    "Organization": "#D97706", # Amber
    "Location": "#7C3AED",     # Violet
    "Term": "#DC2626",         # Red
}

DIRECT_POL_RELS = ("PREDECESSOR_OF", "SUCCESSOR_OF", "CO_LEADER", "DEPUTY_OF")


class PoliticianGraphEngine:
    """In-memory Knowledge Graph engine for node portraits, multi-hop paths, and GraphRAG."""

    def __init__(self, export_dir=EXPORT_DIR, processed_dir=PROCESSED_DATA_DIR):
        self.export_dir = export_dir
        self.processed_dir = processed_dir
        self.G = nx.MultiDiGraph()
        self.subG = nx.Graph()
        self.kg_undirected = nx.Graph()
        self.network_stats = {}

        # Precomputed SNA lookups for all politicians
        self.degree_scores = {}
        self.pagerank_scores = {}
        self.betweenness_scores = {}
        self.degree_ranks = {}
        self.pagerank_ranks = {}
        self.betweenness_ranks = {}
        self.node_community = {}
        self.community_info = {}
        self.wiki_titles = {}
        self.neo4j_driver = None
        self.data_backend = "csv"
        self.last_cypher_queries = []

        self._init_neo4j()
        self._load_graph()
        self._precompute_sna()

    def _init_neo4j(self):
        try:
            from neo4j import GraphDatabase
            uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
            user = os.getenv("NEO4J_USER", "neo4j")
            pwd = os.getenv("NEO4J_PASSWORD", "12345678")
            drv = GraphDatabase.driver(uri, auth=(user, pwd))
            with drv.session() as s:
                ok = s.run("RETURN 1 AS ok").single()
                if ok and ok["ok"] == 1:
                    self.neo4j_driver = drv
        except Exception:
            self.neo4j_driver = None

    def _run_cypher(self, query, **params):
        if not self.neo4j_driver:
            return []
        self.last_cypher_queries.append(query.strip())
        with self.neo4j_driver.session() as s:
            return [dict(r) for r in s.run(query, **params)]

    def _add_loaded_edge(self, u, v, rtype, e_attrs):
        if u not in self.G or v not in self.G:
            return
        w = float(e_attrs.get("weight") or 1.0)
        self.G.add_edge(u, v, **e_attrs)
        if u != v:
            if not self.kg_undirected.has_edge(u, v):
                self.kg_undirected.add_edge(u, v, relations=[rtype], weight=w)
            else:
                rels = self.kg_undirected[u][v]["relations"]
                if rtype not in rels:
                    rels.append(rtype)
                self.kg_undirected[u][v]["weight"] += w
        if rtype in DIRECT_POL_RELS and u in self.subG and v in self.subG and u != v:
            prev_w = self.subG[u][v]["weight"] if self.subG.has_edge(u, v) else 0.0
            self.subG.add_edge(u, v, weight=prev_w + w, relation=rtype)

    def _load_graph(self):
        nodes_path = os.path.join(self.export_dir, "nodes.csv")
        edges_path = os.path.join(self.export_dir, "edges.csv")
        stats_path = os.path.join(self.processed_dir, "network_stats.json")
        raw_path = os.path.join(os.path.dirname(self.export_dir), "raw", "raw_politicians_snowball.json")

        if os.path.exists(raw_path):
            try:
                with open(raw_path, "r", encoding="utf-8") as rf:
                    raw_data = json.load(rf)
                for title in raw_data.keys():
                    clean_t = title.split("|")[0].replace("[[", "").replace("]]", "").strip()
                    pol_key = f"pol_{clean_t.replace(' ', '_').lower()}"
                    self.wiki_titles[pol_key] = clean_t
            except Exception:
                pass

        if os.path.exists(stats_path):
            with open(stats_path, "r", encoding="utf-8") as f:
                self.network_stats = json.load(f)

        # Prefer loading directly from Neo4j DBMS when available
        if self.neo4j_driver:
            try:
                with self.neo4j_driver.session() as s:
                    cnt = s.run("MATCH (n) RETURN count(n) AS c").single()["c"]
                    if cnt and cnt > 0:
                        for rec in s.run("MATCH (n) RETURN n.id AS id, labels(n)[0] AS label, properties(n) AS props"):
                            nid = rec["id"]
                            label = rec["label"] or "Entity"
                            pr = rec["props"] or {}
                            attrs = {
                                "label": label,
                                "name": pr.get("name", nid),
                                "birth_year": str(pr.get("birth_year", "")),
                                "hometown": pr.get("hometown", ""),
                                "education": pr.get("education", ""),
                                "party": pr.get("party", ""),
                                "type": pr.get("type", ""),
                                "is_central": str(pr.get("is_central", "")),
                            }
                            self.G.add_node(nid, **attrs)
                            self.kg_undirected.add_node(nid, **attrs)
                            if label == "Politician":
                                self.subG.add_node(nid, **attrs)

                        for rec in s.run("MATCH (u)-[r]->(v) RETURN u.id AS u, v.id AS v, type(r) AS rtype, properties(r) AS props"):
                            pr = rec["props"] or {}
                            rtype = rec["rtype"]
                            e_attrs = {
                                "type": rtype,
                                "weight": float(pr.get("weight") or 1.0),
                                "start_year": str(pr.get("start_year", "")),
                                "end_year": str(pr.get("end_year", "")),
                                "term": pr.get("term", ""),
                                "role": pr.get("role", ""),
                                "direction": pr.get("direction", ""),
                                "evidence": pr.get("evidence", ""),
                            }
                            self._add_loaded_edge(rec["u"], rec["v"], rtype, e_attrs)

                        self.data_backend = "neo4j"
                        print(f"Loaded graph from Neo4j DBMS: {self.G.number_of_nodes()} nodes, {self.G.number_of_edges()} edges.", flush=True)
                        return
            except Exception as ex:
                print(f"Neo4j load fallback to CSV ({ex})", flush=True)

        with open(nodes_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                nid = row["id:ID"]
                label = row[":LABEL"]
                attrs = {
                    "label": label,
                    "name": row.get("name", nid),
                    "birth_year": row.get("birth_year", ""),
                    "hometown": row.get("hometown", ""),
                    "education": row.get("education", ""),
                    "party": row.get("party", ""),
                    "type": row.get("type", ""),
                    "is_central": row.get("is_central", ""),
                }
                self.G.add_node(nid, **attrs)
                self.kg_undirected.add_node(nid, **attrs)
                if label == "Politician":
                    self.subG.add_node(nid, **attrs)

        with open(edges_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                u = row[":START_ID"]
                v = row[":END_ID"]
                rtype = row[":TYPE"]
                w = float(row.get("weight") or 1.0)
                e_attrs = {
                    "type": rtype,
                    "weight": w,
                    "start_year": row.get("start_year", ""),
                    "end_year": row.get("end_year", ""),
                    "term": row.get("term", ""),
                    "role": row.get("role", ""),
                    "direction": row.get("direction", ""),
                    "evidence": row.get("evidence", ""),
                }
                self._add_loaded_edge(u, v, rtype, e_attrs)

    def _precompute_sna(self):
        if len(self.subG) == 0:
            return

        self.degree_scores = nx.degree_centrality(self.subG)
        try:
            self.pagerank_scores = nx.pagerank(self.subG, weight="weight")
        except Exception:
            self.pagerank_scores = dict(self.degree_scores)
        try:
            self.betweenness_scores = nx.betweenness_centrality(
                self.subG, weight="weight", k=min(200, len(self.subG)), seed=42
            )
        except Exception:
            self.betweenness_scores = dict(self.degree_scores)

        def _build_ranks(score_dict):
            ordered = sorted(score_dict.items(), key=lambda x: x[1], reverse=True)
            return {nid: idx + 1 for idx, (nid, _) in enumerate(ordered)}

        self.degree_ranks = _build_ranks(self.degree_scores)
        self.pagerank_ranks = _build_ranks(self.pagerank_scores)
        self.betweenness_ranks = _build_ranks(self.betweenness_scores)

        comms = list(greedy_modularity_communities(self.subG))
        comms.sort(key=len, reverse=True)
        for idx, comm in enumerate(comms):
            cid = idx + 1
            hubs = sorted(comm, key=lambda n: self.subG.degree[n], reverse=True)[:5]
            self.community_info[cid] = {
                "community_id": cid,
                "size": len(comm),
                "hubs": [
                    {"id": h, "name": self.G.nodes[h].get("name", h), "degree": self.subG.degree[h]}
                    for h in hubs
                ],
            }
            for nid in comm:
                self.node_community[nid] = cid

    def search_politicians(self, query="", limit=25):
        q = (query or "").strip().lower()
        matches = []
        for nid, d in self.G.nodes(data=True):
            if d.get("label") != "Politician":
                continue
            name = d.get("name", "")
            hometown = d.get("hometown", "")
            if not q or q in name.lower() or q in hometown.lower() or q in nid.lower():
                raw_by = str(d.get("birth_year", "")).strip()
                matches.append({
                    "id": nid,
                    "name": name,
                    "birth_year": "" if raw_by in ("0", "None") else raw_by,
                    "hometown": hometown,
                    "pagerank": round(self.pagerank_scores.get(nid, 0.0), 6),
                    "degree": self.subG.degree[nid] if nid in self.subG else 0,
                })
        matches.sort(key=lambda x: (x["pagerank"], x["degree"]), reverse=True)
        return matches[:limit]

    def get_overview(self):
        return {
            "data_backend": self.data_backend,
            "stats": self.network_stats.get("stats", {}),
            "small_world": self.network_stats.get("small_world", {}),
            "centralities": self.network_stats.get("centralities", {}),
            "communities": self.network_stats.get("communities", []),
            "mobility": self.network_stats.get("mobility", {}),
            "featured_politicians": self.search_politicians("", limit=12),
        }

    def _compute_clustered_global_layout(self):
        """
        Compute a deterministic, community-separated 2D layout for all nodes in self.G
        so the 8 communities appear as distinct clusters when zoomed out.
        """
        import math
        from collections import defaultdict

        # Place the 8 main communities (C1..C8) evenly around a large 360-degree circle
        comm_centers = {}
        main_cids = [c for c in sorted(set(self.node_community.values())) if 1 <= c <= 8]
        num_main = max(1, len(main_cids))
        ring_radius = 4800.0
        for idx, cid in enumerate(main_cids):
            angle = (2.0 * math.pi * idx) / num_main - math.pi / 2.0
            comm_centers[cid] = (ring_radius * math.cos(angle), ring_radius * math.sin(angle))

        # Place smaller/peripheral communities (cid > 8) on a distinct outer ring
        other_cids = [c for c in sorted(set(self.node_community.values())) if c and c > 8]
        if other_cids:
            outer_radius = 8800.0
            for idx, cid in enumerate(other_cids):
                angle = (2.0 * math.pi * idx) / len(other_cids)
                comm_centers[cid] = (outer_radius * math.cos(angle), outer_radius * math.sin(angle))
        comm_centers[0] = (0.0, 0.0)

        # Group politicians by community, sorted by PageRank descending (hubs at center)
        comm_pols = defaultdict(list)
        for nid, d in self.G.nodes(data=True):
            if d.get("label") == "Politician":
                cid = self.node_community.get(nid, 0)
                if cid not in comm_centers:
                    cid = 0
                comm_pols[cid].append((self.pagerank_scores.get(nid, 0.0), self.G.degree(nid), nid))

        coords = {}
        golden_angle = math.pi * (3.0 - math.sqrt(5.0))
        for cid, items in comm_pols.items():
            items.sort(reverse=True)
            cx, cy = comm_centers.get(cid, (0.0, 0.0))
            step = 115.0 if cid > 0 else 140.0
            for rank_i, (_, _, nid) in enumerate(items):
                r = step * math.sqrt(rank_i + 0.5)
                theta = rank_i * golden_angle
                coords[nid] = {
                    "x": round(cx + r * math.cos(theta), 1),
                    "y": round(cy + r * math.sin(theta), 1),
                }

        # Place Position / Organization / Location / Term near the centroid of their connected neighbors
        other_nodes = [
            (nid, d) for nid, d in self.G.nodes(data=True)
            if d.get("label") != "Politician"
        ]
        iso_idx = 0
        for idx, (nid, d) in enumerate(other_nodes):
            nbr_coords = [coords[nb] for nb in self.kg_undirected.neighbors(nid) if nb in coords]
            if nbr_coords:
                mx = sum(c["x"] for c in nbr_coords) / len(nbr_coords)
                my = sum(c["y"] for c in nbr_coords) / len(nbr_coords)
                jitter_r = 90.0 + (idx % 7) * 28.0
                theta = idx * golden_angle
                coords[nid] = {
                    "x": round(mx + jitter_r * math.cos(theta), 1),
                    "y": round(my + jitter_r * math.sin(theta), 1),
                }
            else:
                col = iso_idx % 25
                row = iso_idx // 25
                coords[nid] = {"x": round(-2200.0 + col * 180.0, 1), "y": round(5600.0 + row * 160.0, 1)}
                iso_idx += 1

        return coords

    def get_global_graph(self, full=True, max_nodes=55):
        """
        Return the global Knowledge Graph.
        - full=True: all nodes & unique connections using community-clustered layout coordinates.
        - full=False: sparse 54-node PageRank backbone across communities.
        """
        comm_palette = {
            1: "#2563EB", 2: "#059669", 3: "#D97706", 4: "#7C3AED",
            5: "#DC2626", 6: "#0891B2", 7: "#DB2777", 8: "#4F46E5",
        }
        if full:
            layout_path = os.path.join(self.processed_dir, "global_layout_cache.json")
            coords = {}
            if os.path.exists(layout_path):
                with open(layout_path, "r", encoding="utf-8") as f:
                    coords = json.load(f)
            if len(coords) < self.G.number_of_nodes() * 0.9:
                coords = self._compute_clustered_global_layout()
                os.makedirs(self.processed_dir, exist_ok=True)
                with open(layout_path, "w", encoding="utf-8") as f:
                    json.dump(coords, f)

            nodes_out = []
            for nid, d in self.G.nodes(data=True):
                label = d.get("label", "Entity")
                cid = self.node_community.get(nid, 0) if label == "Politician" else 0
                color = comm_palette.get(cid, NODE_COLORS.get(label, "#64748B")) if (label == "Politician" and cid in comm_palette) else NODE_COLORS.get(label, "#64748B")
                nodes_out.append({
                    "id": nid,
                    "name": d.get("name", nid),
                    "label": label,
                    "color": color,
                    "community_id": cid,
                    "is_focus": False,
                    "degree": self.G.degree(nid),
                    "position": coords.get(nid, {"x": 0.0, "y": 0.0}),
                })

            edges_out = []
            for idx, (u, v, ed) in enumerate(self.kg_undirected.edges(data=True)):
                rels = ed.get("relations") or ["CONNECTED"]
                edges_out.append({
                    "id": f"fg_{idx + 1}",
                    "source": u,
                    "target": v,
                    "label": rels[0],
                    "weight": float(ed.get("weight") or 1.0),
                    "detail": ", ".join(rels),
                })

            return {
                "full": True,
                "total_raw_edges": self.G.number_of_edges(),
                "nodes": nodes_out,
                "edges": edges_out,
            }

        if len(self.subG) == 0:
            return {"full": False, "nodes": [], "edges": []}

        # Pick top politicians by PageRank inside the LCC so all nodes are connected
        lcc_nodes = max(nx.connected_components(self.subG), key=len)
        ranked = sorted(
            ((nid, self.pagerank_scores.get(nid, 0.0)) for nid in lcc_nodes),
            key=lambda x: x[1],
            reverse=True,
        )
        selected = [nid for nid, _ in ranked[:max_nodes]]
        selected_set = set(selected)

        comm_palette = {
            1: "#2563EB", 2: "#059669", 3: "#D97706", 4: "#7C3AED",
            5: "#DC2626", 6: "#0891B2", 7: "#DB2777", 8: "#4F46E5",
        }

        # Collect induced edges among selected nodes
        induced = self.subG.subgraph(selected_set)
        # Ensure every node has at least 1 edge; drop any accidental isolates
        connected_ids = [nid for nid in selected if induced.degree(nid) > 0]
        connected_set = set(connected_ids)

        nodes_out = []
        for nid in connected_ids:
            d = self.G.nodes[nid]
            cid = self.node_community.get(nid, 0)
            nodes_out.append({
                "id": nid,
                "name": d.get("name", nid),
                "label": "Politician",
                "color": comm_palette.get(cid, "#64748B"),
                "is_focus": False,
                "community_id": cid,
                "degree": induced.degree(nid),
            })

        # Keep spanning-tree backbone + strongest edges so graph stays connected & uncluttered
        edges_out = []
        seen_pairs = set()
        # 1) Guaranteed 1 strongest edge per node (prevents any isolated node)
        for nid in connected_ids:
            nbrs = sorted(
                induced.edges(nid, data=True),
                key=lambda e: float(e[2].get("weight") or 1.0),
                reverse=True,
            )
            for u, v, ed in nbrs[:2]:
                pair = (min(u, v), max(u, v))
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    edges_out.append({
                        "id": f"ge_{len(edges_out) + 1}",
                        "source": u,
                        "target": v,
                        "label": ed.get("relation", "CO_LEADER"),
                        "weight": float(ed.get("weight") or 1.0),
                        "detail": "",
                    })

        # 2) Add remaining strong edges up to cap
        cand_edges = sorted(
            induced.edges(data=True),
            key=lambda e: float(e[2].get("weight") or 1.0),
            reverse=True,
        )
        for u, v, ed in cand_edges:
            if len(edges_out) >= 140:
                break
            pair = (min(u, v), max(u, v))
            if pair not in seen_pairs and u in connected_set and v in connected_set:
                seen_pairs.add(pair)
                edges_out.append({
                    "id": f"ge_{len(edges_out) + 1}",
                    "source": u,
                    "target": v,
                    "label": ed.get("relation", "CO_LEADER"),
                    "weight": float(ed.get("weight") or 1.0),
                    "detail": "",
                })

        return {"nodes": nodes_out, "edges": edges_out}

    def _safe_int_year(self, val):
        try:
            y = int(str(val).strip())
            return y if 1900 <= y <= 2030 else 0
        except Exception:
            return 0

    def _serialize_node(self, nid, focus_id=None):
        d = self.G.nodes[nid]
        label = d.get("label", "Entity")
        return {
            "id": nid,
            "name": d.get("name", nid),
            "label": label,
            "color": "#EF4444" if nid == focus_id else NODE_COLORS.get(label, "#64748B"),
            "is_focus": nid == focus_id,
            "birth_year": d.get("birth_year", ""),
            "hometown": d.get("hometown", ""),
            "degree": self.G.degree(nid),
        }

    def get_node_portrait(self, pol_id, hops=1, max_ego_nodes=30, include_cross=False):
        if pol_id not in self.G or self.G.nodes[pol_id].get("label") != "Politician":
            return None

        d = self.G.nodes[pol_id]
        total_pols = self.subG.number_of_nodes()
        cid = self.node_community.get(pol_id)
        comm_meta = self.community_info.get(cid, {})

        raw_by = str(d.get("birth_year", "")).strip()
        wiki_title = self.wiki_titles.get(pol_id, d.get("name", pol_id))
        from urllib.parse import quote
        wiki_url = f"https://vi.wikipedia.org/wiki/{quote(wiki_title.replace(' ', '_'))}"
        profile = {
            "id": pol_id,
            "name": d.get("name", pol_id),
            "birth_year": "" if raw_by in ("0", "None") else raw_by,
            "hometown": d.get("hometown", ""),
            "education": d.get("education", ""),
            "party": d.get("party", ""),
            "wiki_url": wiki_url,
        }

        sna = {
            "total_politicians": total_pols,
            "sub_degree": self.subG.degree[pol_id] if pol_id in self.subG else 0,
            "kg_degree": self.G.degree(pol_id),
            "degree_centrality": round(self.degree_scores.get(pol_id, 0.0), 5),
            "degree_rank": self.degree_ranks.get(pol_id),
            "pagerank": round(self.pagerank_scores.get(pol_id, 0.0), 6),
            "pagerank_rank": self.pagerank_ranks.get(pol_id),
            "betweenness": round(self.betweenness_scores.get(pol_id, 0.0), 5),
            "betweenness_rank": self.betweenness_ranks.get(pol_id),
            "community_id": cid,
            "community_size": comm_meta.get("size", 0),
            "community_hubs": comm_meta.get("hubs", []),
        }

        positions = []
        organizations = []
        delegations = []
        party_terms = []
        predecessors = []
        successors = []
        deputies = []
        superiors = []
        co_leaders_map = {}
        timeline = []

        # Outgoing edges from pol_id
        for _, target, ed in self.G.out_edges(pol_id, data=True):
            rtype = ed.get("type")
            t_name = self.G.nodes[target].get("name", target)
            s_yr = self._safe_int_year(ed.get("start_year"))
            e_yr = self._safe_int_year(ed.get("end_year"))

            if rtype == "HELD_POSITION":
                positions.append({"id": target, "name": t_name, "start_year": s_yr, "end_year": e_yr})
                timeline.append({
                    "year": s_yr,
                    "end_year": e_yr,
                    "type": "HELD_POSITION",
                    "title": t_name,
                    "detail": f"Giữ chức vụ ({s_yr or '?'} - {e_yr or 'nay'})" if s_yr else "Giữ chức vụ",
                    "evidence": "",
                })
            elif rtype == "BELONGS_TO_ORG":
                organizations.append({
                    "id": target,
                    "name": t_name,
                    "role": ed.get("role", ""),
                    "start_year": s_yr,
                    "end_year": e_yr,
                    "is_central": self.G.nodes[target].get("is_central", ""),
                })
            elif rtype == "DELEGATE_OF":
                delegations.append({"id": target, "province": t_name, "term": ed.get("term", "")})
            elif rtype == "CENTRAL_COMMITTEE_MEMBER":
                party_terms.append({"id": target, "term": t_name})
            elif rtype == "PREDECESSOR_OF":
                successors.append({"id": target, "name": t_name, "role": ed.get("role", "")})
            elif rtype == "SUCCESSOR_OF":
                predecessors.append({"id": target, "name": t_name, "role": ed.get("role", "")})
            elif rtype == "DEPUTY_OF":
                superiors.append({"id": target, "name": t_name, "role": ed.get("role", "")})
            elif rtype == "CO_LEADER":
                if target not in co_leaders_map:
                    co_leaders_map[target] = {
                        "id": target,
                        "name": t_name,
                        "terms": [],
                        "weight": 0.0,
                    }
                term_lbl = ed.get("term", "")
                if term_lbl and term_lbl not in co_leaders_map[target]["terms"]:
                    co_leaders_map[target]["terms"].append(term_lbl)
                co_leaders_map[target]["weight"] += float(ed.get("weight") or 1.0)
            elif rtype == "ROSE_FROM_GRASSROOTS":
                timeline.append({
                    "year": s_yr,
                    "end_year": 0,
                    "type": "ROSE_FROM_GRASSROOTS",
                    "title": f"Khởi nghiệp cơ sở: {t_name}",
                    "detail": ed.get("role", "Cán bộ cơ sở"),
                    "evidence": ed.get("evidence", ""),
                })
            elif rtype == "TRANSFERRED_TO":
                timeline.append({
                    "year": s_yr,
                    "end_year": 0,
                    "type": "TRANSFERRED_TO",
                    "title": f"Luân chuyển / Điều động tới {t_name}",
                    "detail": ed.get("direction", "TRANSFER"),
                    "evidence": ed.get("evidence", ""),
                })
            elif rtype == "PROMOTED_TO_CENTRAL":
                timeline.append({
                    "year": s_yr,
                    "end_year": 0,
                    "type": "PROMOTED_TO_CENTRAL",
                    "title": f"Thăng tiến lên Trung ương: {t_name}",
                    "detail": "Bổ nhiệm cấp Trung ương",
                    "evidence": ed.get("evidence", ""),
                })

        # Incoming DEPUTY_OF edges -> people who served as deputies under pol_id
        for src, _, ed in self.G.in_edges(pol_id, data=True):
            if ed.get("type") == "DEPUTY_OF":
                deputies.append({
                    "id": src,
                    "name": self.G.nodes[src].get("name", src),
                    "role": ed.get("role", ""),
                })

        # Deduplicate predecessor/successor lists by (id, role)
        def _dedup_rel_list(items):
            seen = set()
            out = []
            for it in items:
                k = (it["id"], it.get("role", ""))
                if k not in seen:
                    seen.add(k)
                    out.append(it)
            return out

        predecessors = _dedup_rel_list(predecessors)
        successors = _dedup_rel_list(successors)
        deputies = _dedup_rel_list(deputies)
        superiors = _dedup_rel_list(superiors)

        co_leaders = sorted(
            co_leaders_map.values(),
            key=lambda x: (x["weight"], len(x["terms"])),
            reverse=True,
        )[:25]

        timeline.sort(key=lambda x: (x["year"] == 0, x["year"]))
        positions.sort(key=lambda x: (x["start_year"] == 0, x["start_year"]))

        ego_graph = self._build_ego_graph(
            pol_id, hops=hops, max_nodes=max_ego_nodes, include_cross=include_cross
        )

        return {
            "profile": profile,
            "sna": sna,
            "positions": positions,
            "organizations": organizations,
            "delegations": delegations,
            "party_terms": party_terms,
            "relations": {
                "predecessors": predecessors,
                "successors": successors,
                "deputies": deputies,
                "superiors": superiors,
                "co_leaders": co_leaders,
            },
            "timeline": timeline,
            "ego_graph": ego_graph,
        }

    def _build_ego_graph(self, center_id, hops=1, max_nodes=30, include_cross=False):
        selected_nodes = {center_id}
        frontier = [center_id]

        # Prioritize meaningful connections when capping ego size
        def _edge_priority(u, v, ed):
            rtype = ed.get("type", "")
            base = {
                "PREDECESSOR_OF": 100,
                "SUCCESSOR_OF": 100,
                "DEPUTY_OF": 95,
                "PROMOTED_TO_CENTRAL": 92,
                "TRANSFERRED_TO": 88,
                "ROSE_FROM_GRASSROOTS": 85,
                "HELD_POSITION": 82,
                "BELONGS_TO_ORG": 76,
                "DELEGATE_OF": 68,
                "NATIVE_OF": 65,
                "CENTRAL_COMMITTEE_MEMBER": 60,
                "CO_LEADER": 35,
            }.get(rtype, 10)
            return base + float(ed.get("weight") or 1.0)

        for _ in range(max(1, min(hops, 2))):
            candidates = []
            for u in frontier:
                for _, v, ed in self.G.out_edges(u, data=True):
                    if v not in selected_nodes:
                        candidates.append((_edge_priority(u, v, ed), ed.get("type", ""), v))
                for v, _, ed in self.G.in_edges(u, data=True):
                    if v not in selected_nodes:
                        candidates.append((_edge_priority(v, u, ed), ed.get("type", ""), v))
            candidates.sort(key=lambda x: x[0], reverse=True)
            next_frontier = []
            coleader_cap = max(8, max_nodes // 3)
            coleader_added = 0
            for _, rtype, cand in candidates:
                if len(selected_nodes) >= max_nodes:
                    break
                if cand in selected_nodes:
                    continue
                if rtype == "CO_LEADER":
                    if coleader_added >= coleader_cap:
                        continue
                    coleader_added += 1
                selected_nodes.add(cand)
                next_frontier.append(cand)
            frontier = next_frontier
            if not frontier or len(selected_nodes) >= max_nodes:
                break

        nodes_out = [self._serialize_node(nid, focus_id=center_id) for nid in selected_nodes]
        edges_out = []
        seen_edges = set()
        for u in selected_nodes:
            for _, v, ed in self.G.out_edges(u, data=True):
                if v in selected_nodes and u != v:
                    if not include_cross and u != center_id and v != center_id:
                        continue
                    rtype = ed.get("type", "RELATED")
                    # Merge multiple CO_LEADER edges between the same pair into 1 clean edge
                    if rtype == "CO_LEADER":
                        ekey = (min(u, v), max(u, v), "CO_LEADER")
                    else:
                        ekey = (u, v, rtype, ed.get("role", ""), ed.get("term", ""))
                    if ekey in seen_edges:
                        continue
                    seen_edges.add(ekey)
                    edges_out.append({
                        "id": f"e_{len(edges_out) + 1}",
                        "source": u,
                        "target": v,
                        "label": rtype,
                        "weight": float(ed.get("weight") or 1.0),
                        "detail": ed.get("role") or ed.get("term") or ed.get("direction") or "",
                    })
        return {"nodes": nodes_out, "edges": edges_out}

    def find_multihop_paths(self, source_id, target_id, mode="politician", max_paths=5):
        if source_id not in self.G or target_id not in self.G:
            return {"found": False, "error": "Không tìm thấy nút nguồn hoặc đích."}
        if source_id == target_id:
            return {"found": False, "error": "Nút nguồn và nút đích đang trùng nhau."}

        graph_view = self.subG if mode == "politician" else self.kg_undirected
        if source_id not in graph_view or target_id not in graph_view:
            return {"found": False, "error": "Một trong hai nút không có kết nối trong chế độ đã chọn."}

        try:
            raw_paths = []
            for p in nx.all_shortest_paths(graph_view, source=source_id, target=target_id):
                raw_paths.append(p)
                if len(raw_paths) >= max_paths:
                    break
        except nx.NetworkXNoPath:
            return {
                "found": False,
                "source": self._serialize_node(source_id),
                "target": self._serialize_node(target_id),
                "error": "Không tồn tại đường đi kết nối giữa hai nhân vật này trong đồ thị.",
            }

        formatted_paths = []
        viz_nodes_set = set()
        viz_edges = []
        seen_viz_edges = set()

        for path in raw_paths:
            steps = []
            for nid in path:
                viz_nodes_set.add(nid)
            for i in range(len(path) - 1):
                u, v = path[i], path[i + 1]
                rels = self._describe_pair_relations(u, v)
                steps.append({
                    "hop": i + 1,
                    "from": {"id": u, "name": self.G.nodes[u].get("name", u), "label": self.G.nodes[u].get("label")},
                    "to": {"id": v, "name": self.G.nodes[v].get("name", v), "label": self.G.nodes[v].get("label")},
                    "relations": rels,
                })
                ekey = tuple(sorted((u, v)))
                if ekey not in seen_viz_edges:
                    seen_viz_edges.add(ekey)
                    primary_rel = rels[0]["type"] if rels else "CONNECTED"
                    detail = rels[0]["detail"] if rels else ""
                    viz_edges.append({
                        "id": f"mp_{len(viz_edges) + 1}",
                        "source": u,
                        "target": v,
                        "label": primary_rel,
                        "detail": detail,
                    })
            formatted_paths.append({
                "hops": len(path) - 1,
                "nodes": [self.G.nodes[n].get("name", n) for n in path],
                "steps": steps,
            })

        viz_nodes = []
        for nid in viz_nodes_set:
            nd = self._serialize_node(nid)
            if nid in (source_id, target_id):
                nd["color"] = "#EF4444"
                nd["is_focus"] = True
            viz_nodes.append(nd)

        return {
            "found": True,
            "mode": mode,
            "hop_count": len(raw_paths[0]) - 1,
            "path_count": len(formatted_paths),
            "source": self._serialize_node(source_id, focus_id=source_id),
            "target": self._serialize_node(target_id, focus_id=target_id),
            "paths": formatted_paths,
            "graph": {"nodes": viz_nodes, "edges": viz_edges},
        }

    def _describe_pair_relations(self, u, v):
        rels = []
        seen = set()
        for src, dst, direction in ((u, v, "->"), (v, u, "<-")):
            if self.G.has_edge(src, dst):
                for _, ed in self.G[src][dst].items():
                    rtype = ed.get("type", "RELATED")
                    detail = ed.get("role") or ed.get("term") or ed.get("direction") or ""
                    sig = (src, dst, rtype, detail)
                    if sig not in seen:
                        seen.add(sig)
                        rels.append({
                            "type": rtype,
                            "direction": direction,
                            "from_name": self.G.nodes[src].get("name", src),
                            "to_name": self.G.nodes[dst].get("name", dst),
                            "detail": detail,
                        })
        return rels[:6]

    def _build_reasoning_subgraph(self, edge_tuples, focus_ids=None, max_nodes=40):
        """
        Convert a list of evidence edges (u, v, rtype, detail) into a Cytoscape-ready
        reasoning subgraph and human-readable reasoning_chain triples.
        """
        focus_set = set(focus_ids or [])
        selected_nodes = set()
        kept_edges = []
        chain = []
        seen_e = set()

        for u, v, rtype, detail in edge_tuples:
            if u not in self.G or v not in self.G:
                continue
            if len(selected_nodes) >= max_nodes and (u not in selected_nodes or v not in selected_nodes):
                continue
            ekey = (u, v, rtype, detail)
            if ekey in seen_e:
                continue
            seen_e.add(ekey)
            selected_nodes.add(u)
            selected_nodes.add(v)
            u_name = self.G.nodes[u].get("name", u)
            v_name = self.G.nodes[v].get("name", v)
            lbl = f"{rtype} ({detail})" if detail else rtype
            kept_edges.append({
                "id": f"rg_{len(kept_edges) + 1}",
                "source": u,
                "target": v,
                "label": lbl,
                "weight": 1.5,
                "detail": detail,
            })
            chain.append(f"{u_name} --[{lbl}]--> {v_name}")
            if len(kept_edges) >= 45:
                break

        nodes_out = [self._serialize_node(nid, focus_id=nid if nid in focus_set else None) for nid in selected_nodes]
        return {"nodes": nodes_out, "edges": kept_edges}, chain[:15]

    def _call_ollama(self, prompt, model=DEFAULT_MODEL, timeout=90, history=None):
        messages = []
        if history:
            for msg in history[-4:]:
                role = msg.get("role")
                content = (msg.get("content") or "").strip()
                if role in ("user", "assistant") and content:
                    messages.append({"role": role, "content": content[:450]})
        safe_prompt = prompt if len(prompt) <= 8500 else (prompt[:7200] + "\n...\n" + prompt[-1200:])
        messages.append({"role": "user", "content": safe_prompt})
        payload = {
            "model": model,
            "messages": messages,
            "think": False,
            "stream": False,
            "options": {"temperature": 0.2, "num_ctx": 4096},
        }
        resp = requests.post(OLLAMA_CHAT_URL, json=payload, timeout=timeout)
        resp.raise_for_status()
        return resp.json().get("message", {}).get("content", "").strip()

    def graphrag_portrait(self, pol_id, question=None, model=DEFAULT_MODEL, history=None):
        portrait = self.get_node_portrait(pol_id, hops=1)
        if not portrait:
            return {"ok": False, "error": "Không tìm thấy chính khách."}

        p = portrait["profile"]
        s = portrait["sna"]
        r = portrait["relations"]

        pos_txt = "; ".join(
            f"{x['name']} ({x['start_year'] or '?'}-{x['end_year'] or 'nay'})"
            for x in portrait["positions"][:10]
        ) or "Không có dữ liệu Infobox"
        pred_txt = ", ".join(f"{x['name']} ({x['role']})" for x in r["predecessors"][:6]) or "Không rõ"
        succ_txt = ", ".join(f"{x['name']} ({x['role']})" for x in r["successors"][:6]) or "Không rõ"
        dep_txt = ", ".join(f"{x['name']} ({x['role']})" for x in r["deputies"][:6]) or "Không có"
        sup_txt = ", ".join(f"{x['name']} ({x['role']})" for x in r["superiors"][:6]) or "Không có"
        colead_txt = ", ".join(x["name"] for x in r["co_leaders"][:10]) or "Không có"
        tl_txt = "\n".join(
            f"- {ev['year'] or '?'}: {ev['title']} ({ev['detail']})"
            for ev in portrait["timeline"][:12]
        ) or "- Không có sự kiện luân chuyển/sự nghiệp bổ sung."

        context = (
            f"NHÂN VẬT: {p['name']} (Năm sinh: {p['birth_year'] or 'Không rõ'}, Quê quán: {p['hometown'] or 'Không rõ'})\n"
            f"CHỈ SỐ MẠNG XÃ HỘI (trên {s['total_politicians']} chính khách):\n"
            f"- PageRank: {s['pagerank']} (Hạng #{s['pagerank_rank']})\n"
            f"- Betweenness Centrality (vai trò cầu nối): {s['betweenness']} (Hạng #{s['betweenness_rank']})\n"
            f"- Degree Centrality: {s['degree_centrality']} (Hạng #{s['degree_rank']}, {s['sub_degree']} kết nối trực tiếp)\n"
            f"- Cộng đồng: Cụm C{s['community_id']} (quy mô {s['community_size']} người)\n"
            f"CHỨC VỤ ĐÃ NẮM GIỮ: {pos_txt}\n"
            f"TIỀN NHIỆM: {pred_txt}\n"
            f"KẾ NHIỆM: {succ_txt}\n"
            f"CẤP TRÊN: {sup_txt} | CẤP PHÓ: {dep_txt}\n"
            f"ĐỒNG LÃNH ĐẠO TIÊU BIỂU: {colead_txt}\n"
            f"DÒNG THỜI GIAN SỰ NGHIỆP:\n{tl_txt}"
        )

        if question and question.strip():
            prompt = (
                "Bạn là trợ lý phân tích Đồ thị Tri thức (GraphRAG) về mạng lưới chính trị gia Việt Nam.\n"
                "Hãy trả lời câu hỏi của người dùng CHỈ DỰA TRÊN ngữ cảnh đồ thị dưới đây bằng tiếng Việt súc tích, chính xác, tuyệt đối không bịa thêm thông tin ngoài ngữ cảnh.\n\n"
                f"=== NGỮ CẢNH ĐỒ THỊ ===\n{context}\n\n"
                f"=== CÂU HỎI ===\n{question.strip()}"
            )
        else:
            prompt = (
                "Bạn là chuyên gia Phân tích Mạng xã hội (SNA) & Đồ thị Tri thức (GraphRAG).\n"
                "Dựa hoàn toàn trên dữ liệu đồ thị dưới đây, hãy viết bản phân tích chân dung toàn cảnh ngắn gọn (3-4 đoạn gạch đầu dòng rõ ràng) về:\n"
                "1. Vị thế và mức độ ảnh hưởng trong mạng lưới (dựa vào thứ hạng PageRank, Betweenness, Degree và Cụm cộng đồng).\n"
                "2. Đặc điểm lộ trình công tác, chức vụ chủ chốt và sự luân chuyển (nếu có).\n"
                "3. Mạng lưới quan hệ nhân sự nổi bật (tiền nhiệm, kế nhiệm, đồng lãnh đạo).\n"
                "Không tự bịa thông tin không có trong dữ liệu.\n\n"
                f"=== NGỮ CẢNH ĐỒ THỊ ===\n{context}"
            )

        try:
            answer = self._call_ollama(prompt, model=model, history=history)
            ev_edges = []
            for u, v, ed in self.G.out_edges(pol_id, data=True):
                rtype = ed.get("type", "RELATED")
                if rtype == "CO_LEADER" and len(ev_edges) > 18:
                    continue
                detail = str(ed.get("start_year") or ed.get("role") or ed.get("term") or "")
                ev_edges.append((u, v, rtype, detail))
                if len(ev_edges) >= 28:
                    break
            rg, chain = self._build_reasoning_subgraph(ev_edges, focus_ids=[pol_id], max_nodes=30)
            return {
                "ok": True,
                "model": model,
                "answer": answer,
                "context_used": context,
                "reasoning_graph": rg,
                "reasoning_chain": chain,
            }
        except Exception as e:
            return {"ok": False, "error": f"Không thể kết nối Ollama ({model}): {e}", "context_used": context}

    def graphrag_multihop(self, source_id, target_id, mode="politician", model=DEFAULT_MODEL, history=None):
        res = self.find_multihop_paths(source_id, target_id, mode=mode, max_paths=3)
        if not res.get("found"):
            return {"ok": False, "error": res.get("error", "Không tìm thấy đường đi.")}

        lines = []
        for idx, p in enumerate(res["paths"], 1):
            step_txts = []
            for st in p["steps"]:
                rel_str = "; ".join(
                    f"{r['from_name']} -[{r['type']}{': ' + r['detail'] if r['detail'] else ''}]-> {r['to_name']}"
                    for r in st["relations"][:2]
                )
                step_txts.append(f"  + Bước {st['hop']}: {rel_str}")
            lines.append(f"Đường đi {idx} ({p['hops']} bước):\n" + "\n".join(step_txts))

        context = "\n".join(lines)
        prompt = (
            "Bạn là trợ lý suy luận Multi-hop trên Đồ thị Tri thức chính trị gia Việt Nam.\n"
            f"Hãy diễn giải ngắn gọn, mạch lạc mối liên hệ giữa '{res['source']['name']}' và '{res['target']['name']}' "
            "chỉ dựa trên các bước nhảy đồ thị dưới đây. Nêu rõ từng cầu nối trung gian và loại quan hệ.\n\n"
            f"{context}"
        )

        try:
            answer = self._call_ollama(prompt, model=model, history=history)
            chain = []
            for st in res["paths"][0]["steps"]:
                if st["relations"]:
                    r0 = st["relations"][0]
                    lbl = f"{r0['type']} ({r0['detail']})" if r0.get("detail") else r0["type"]
                    chain.append(f"{r0['from_name']} --[{lbl}]--> {r0['to_name']}")
            return {
                "ok": True,
                "model": model,
                "answer": answer,
                "multihop_data": res,
                "reasoning_graph": res.get("graph"),
                "reasoning_chain": chain,
            }
        except Exception as e:
            return {"ok": False, "error": f"Không thể kết nối Ollama ({model}): {e}", "multihop_data": res}

    def _resolve_pol_by_name(self, name_query):
        """Resolve a Politician node ID by exact or fuzzy Vietnamese name match."""
        q = (name_query or "").strip().lower()
        if len(q) < 3:
            return None
        exact_cands = []
        fuzzy_cands = []
        for nid, d in self.G.nodes(data=True):
            if d.get("label") == "Politician":
                nm = (d.get("name") or "").strip().lower()
                if nm == q:
                    exact_cands.append((self.pagerank_scores.get(nid, 0.0), nid))
                elif q in nm:
                    fuzzy_cands.append((self.pagerank_scores.get(nid, 0.0), nid))
        if exact_cands:
            exact_cands.sort(reverse=True)
            return exact_cands[0][1]
        if fuzzy_cands:
            fuzzy_cands.sort(reverse=True)
            return fuzzy_cands[0][1]
        return None

    def _plan_graph_queries(self, question, model=DEFAULT_MODEL, history=None):
        """Ask Qwen to translate question + conversation history into structured DB queries."""
        if not question or not question.strip():
            return []
        hist_lines = []
        if history:
            for msg in history[-2:]:
                role = "Người dùng" if msg.get("role") == "user" else "Trợ lý"
                txt = (msg.get("content") or "").strip().replace("\n", " ")[:300]
                if txt:
                    hist_lines.append(f"{role}: {txt}")
        hist_block = "\n".join(hist_lines) if hist_lines else "(Không có lịch sử)"

        planner_prompt = (
            "Bạn là bộ lập kế hoạch truy vấn cho Đồ thị Tri thức Chính trị gia Việt Nam.\n"
            "Hãy đọc lịch sử hội thoại và câu hỏi hiện tại (tự giải đại từ như 'ông', 'bà', 'chức vụ này' dựa theo lịch sử), "
            "rồi sinh tối đa 4 truy vấn JSON để lấy dữ liệu từ Graph DB.\n"
            "Các loại truy vấn hợp lệ:\n"
            '1. {"op": "person_profile", "name": "<tên chính khách>", "from_year": <năm hoặc null>}\n'
            '2. {"op": "office_holders", "office": "<tên chức vụ>", "year": <năm hoặc null>, "history": <true nếu hỏi các thời kỳ/nhiều đời, false nếu hỏi 1 năm/hiện nay>}\n'
            '3. {"op": "org_members", "org": "<tên cơ quan hoặc tỉnh>", "year": <năm hoặc null>}\n'
            '4. {"op": "year_events", "year": <năm>}\n'
            '5. {"op": "shortest_paths", "source": "<tên chính khách A>", "target": "<tên chính khách B>"}\n\n'
            "Chỉ trả về JSON: {\"queries\": [...]}. Nếu câu hỏi chỉ hỏi thống kê tổng quan toàn mạng, trả về {\"queries\": []}.\n\n"
            f"Lịch sử gần đây:\n{hist_block}\n\n"
            f"Câu hỏi hiện tại: {question.strip()}"
        )
        try:
            resp = requests.post(
                OLLAMA_CHAT_URL,
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": planner_prompt}],
                    "stream": False,
                    "think": False,
                    "format": "json",
                    "options": {"temperature": 0.0, "num_ctx": 1536, "num_predict": 220},
                },
                timeout=35,
            )
            if resp.status_code != 200:
                return []
            data = json.loads(resp.json().get("message", {}).get("content", "") or "{}")
            queries = data.get("queries")
            return queries[:4] if isinstance(queries, list) else []
        except Exception:
            return []

    def _execute_planned_queries(self, queries):
        """Execute structured DB queries (via Neo4j Cypher when connected, with NetworkX fallback)."""
        import re
        self.last_cypher_queries = []
        blocks = []
        evidence_edges = []
        focus_ids = []
        covered_pols = set()
        covered_offices = set()

        for q in queries:
            if not isinstance(q, dict):
                continue
            op = (q.get("op") or "").strip().lower()

            if op == "person_profile":
                raw_pname = (q.get("name") or "").strip()
                if any(raw_pname.lower().startswith(ot) for ot in ("tổng bí thư", "chủ tịch nước", "thủ tướng", "chủ tịch quốc hội", "bộ trưởng", "bí thư tỉnh ủy", "bí thư thành ủy")):
                    op = "office_holders"
                    q = {"op": "office_holders", "office": raw_pname, "year": q.get("from_year"), "history": False}
                else:
                    nid = self._resolve_pol_by_name(raw_pname)
                    if not nid or nid in covered_pols:
                        continue
                    covered_pols.add(nid)
                    if nid not in focus_ids:
                        focus_ids.append(nid)
                    nm = self.G.nodes[nid].get("name", nid)
                    min_yr = self._safe_int_year(q.get("from_year"))
                    if self.neo4j_driver:
                        self._run_cypher(
                            "MATCH (p:Politician {id: $pid})-[r]->(m) "
                            "RETURN type(r) AS rt, m.id AS tid, m.name AS tname, r.start_year AS sy, r.end_year AS ey, r.role AS role",
                            pid=nid,
                        )
                    for _, tv, ted in self.G.out_edges(nid, data=True):
                        if ted.get("type") in ("HELD_POSITION", "PROMOTED_TO_CENTRAL", "PREDECESSOR_OF", "SUCCESSOR_OF", "DEPUTY_OF", "ROSE_FROM_GRASSROOTS", "TRANSFERRED_TO"):
                            evidence_edges.append((nid, tv, ted.get("type"), str(ted.get("start_year") or "")))
                    pt = self.get_node_portrait(nid, hops=1, max_ego_nodes=25)
                    if pt:
                        pos_strs = [f"{x['name']} ({x.get('start_year') or '?'}-{x.get('end_year') or 'nay'})" for x in pt.get("positions", [])[:15]]
                        tl_strs = []
                        for ev in pt.get("timeline", []):
                            sy = int(ev.get("year") or 0)
                            ey = int(ev.get("end_year") or 0)
                            if min_yr and sy and sy < min_yr and (not ey or ey < min_yr):
                                continue
                            yr_lbl = f"{sy}-{ey or 'nay'}" if sy else "không rõ năm"
                            tl_strs.append(f"[{yr_lbl}] {ev.get('title')} ({ev.get('type')})")
                        if not tl_strs:
                            tl_strs = pos_strs
                        rels = pt.get("relations") or {}
                        rel_parts = []
                        for rkey, rlabel in (
                            ("predecessors", "Tiền nhiệm"),
                            ("successors", "Kế nhiệm"),
                            ("superiors", "Cấp trên"),
                            ("deputies", "Cấp phó/phụ tá"),
                            ("co_leaders", "Đồng lãnh đạo nổi bật"),
                        ):
                            items = rels.get(rkey) or []
                            if items:
                                names_s = ", ".join(
                                    f"{it.get('name')} ({it.get('role') or it.get('type') or ''})".strip(" ()")
                                    for it in items[:8]
                                )
                                rel_parts.append(f"{rlabel}: {names_s}")
                        terms_s = ", ".join(t.get("term", "") for t in pt.get("party_terms", []) if t.get("term"))
                        blocks.append(
                            f"[DB Query -> Hồ sơ {nm}]: Sinh {pt['profile']['birth_year'] or '?'}, Quê {pt['profile']['hometown'] or '?'}, "
                            f"PageRank #{pt['sna'].get('pagerank_rank', '?')}, Betweenness #{pt['sna'].get('betweenness_rank', '?')}, "
                            f"Cụm C{pt['sna']['community_id']}" + (f", Khóa Đảng: {terms_s}" if terms_s else "") + ".\n"
                            f"  - Các chức vụ chính thức: {'; '.join(pos_strs)}\n"
                            f"  - Diễn biến sự nghiệp theo năm: {'; '.join(tl_strs[:25])}\n"
                            f"  - Mạng lưới nhân sự: {(' | '.join(rel_parts)) if rel_parts else 'không có'}"
                        )

            if op == "office_holders":
                off_q = (q.get("office") or "").strip().lower()
                if len(off_q) < 3:
                    continue
                off_variants = [off_q]
                if "thành phố hồ chí minh" in off_q:
                    off_variants.append(off_q.replace("thành phố hồ chí minh", "hồ chí minh"))
                stripped_loc = re.sub(r"\b(?:thành phố|tỉnh)\s+", "", off_q).strip()
                if stripped_loc != off_q and len(stripped_loc) >= 5:
                    off_variants.append(stripped_loc)
                covered_offices.add(off_q)
                qy = self._safe_int_year(q.get("year"))
                asks_hist = bool(q.get("history"))
                if self.neo4j_driver:
                    self._run_cypher(
                        "MATCH (p:Politician)-[r:HELD_POSITION]->(pos:Position) "
                        "WHERE any(v IN $variants WHERE toLower(pos.name) CONTAINS v) "
                        "RETURN p.id AS pid, p.name AS pname, pos.id AS pos_id, pos.name AS pos_name, r.start_year AS sy, r.end_year AS ey",
                        variants=off_variants,
                    )
                rows = []
                ym_lines = []
                for pos_id, pd in self.G.nodes(data=True):
                    if pd.get("label") != "Position":
                        continue
                    p_name = pd.get("name", "")
                    p_low = p_name.lower()
                    if not any(ov in p_low for ov in off_variants):
                        continue
                    if "phó " not in off_q and p_low.startswith("phó "):
                        continue
                    if "quyền " not in off_q and p_low.startswith("quyền "):
                        continue
                    if not any(s in off_q for s in ("trợ lý", "thư ký", "cố vấn", "nhóm nghiên cứu", "văn phòng")):
                        if any(s in p_low for s in ("trợ lý", "thư ký", "cố vấn", "nhóm nghiên cứu")):
                            continue
                    holders = []
                    for pol_id, _, ed in self.G.in_edges(pos_id, data=True):
                        if ed.get("type") != "HELD_POSITION" or self.G.nodes[pol_id].get("label") != "Politician":
                            continue
                        s_yr = int(ed.get("start_year") or 0)
                        e_yr = int(ed.get("end_year") or 0)
                        is_inc = 1 if (e_yr == 0 and s_yr >= 2021) else 0
                        eff_end = e_yr if e_yr > 0 else (9999 if s_yr >= 2021 else s_yr)
                        pr = self.pagerank_scores.get(pol_id, 0.0)
                        holders.append((is_inc, eff_end, s_yr, pr, pol_id, s_yr, e_yr))
                        if qy and s_yr > 0 and s_yr <= qy and ((e_yr > 0 and qy <= e_yr) or (e_yr == 0 and (qy - s_yr <= 10 or s_yr >= 2021))):
                            pol_name = self.G.nodes[pol_id].get("name", pol_id)
                            yr_str = f"{s_yr}-{'nay' if (e_yr == 0 and s_yr >= 2021) else (e_yr or '?')}"
                            ym_lines.append((len(p_name), f"- [{qy}] {p_name}: {pol_name} ({yr_str})", pol_id, pos_id, yr_str))
                    if holders:
                        if asks_hist:
                            holders.sort(key=lambda x: (x[5] or 9999, x[6] or 9999))
                            cap = 25
                        else:
                            holders.sort(reverse=True)
                            cap = 10
                        rows.append((max(h[0] for h in holders), max(h[1] for h in holders), p_name, pos_id, holders[:cap]))
                if ym_lines:
                    ym_lines.sort(key=lambda x: x[0])
                    strs = []
                    for _, ls, pol_id, pos_id, yr_str in ym_lines[:10]:
                        if ls not in strs:
                            strs.append(ls)
                            evidence_edges.append((pol_id, pos_id, "HELD_POSITION", yr_str))
                            if pol_id not in focus_ids:
                                focus_ids.append(pol_id)
                    blocks.append(f"[DB Query -> Chức vụ '{q.get('office')}' năm {qy}]:\n" + "\n".join(strs))
                if rows:
                    rows.sort(key=lambda x: (x[0], x[1], len(x[4])), reverse=True)
                    olines = []
                    for _, _, p_name, pos_id, top_h in rows[:8]:
                        hs = []
                        for _, _, _, _, pol_id, s_yr, e_yr in top_h:
                            pol_name = self.G.nodes[pol_id].get("name", pol_id)
                            yr_str = f"{s_yr}-{'nay' if (e_yr == 0 and s_yr >= 2021) else (e_yr or '?')}" if s_yr else "không rõ năm"
                            hs.append(f"{pol_name} ({yr_str})")
                            evidence_edges.append((pol_id, pos_id, "HELD_POSITION", yr_str))
                            if pol_id not in focus_ids:
                                focus_ids.append(pol_id)
                        olines.append(f"- {p_name}: " + "; ".join(hs))
                    blocks.append(f"[DB Query -> Lịch sử chức vụ '{q.get('office')}']:\n" + "\n".join(olines))

            elif op == "org_members":
                org_q = (q.get("org") or "").strip().lower()
                if len(org_q) < 3:
                    continue
                org_core = re.sub(r"^(?:tỉnh ủy|thành ủy|ủy ban nhân dân|ubnd|hội đồng nhân dân|hđnd)\s+", "", org_q).strip()
                org_variants = [org_q] + ([org_core] if len(org_core) >= 3 and org_core != org_q else [])
                qy = self._safe_int_year(q.get("year"))
                if self.neo4j_driver:
                    self._run_cypher(
                        "MATCH (p:Politician)-[r:BELONGS_TO_ORG]->(o:Organization) "
                        "WHERE any(v IN $variants WHERE toLower(o.name) CONTAINS v) "
                        "RETURN p.id AS pid, p.name AS pname, o.id AS oid, o.name AS oname, r.role AS role, r.start_year AS sy, r.end_year AS ey LIMIT 50",
                        variants=org_variants,
                    )
                org_lines = []
                for org_id, od in self.G.nodes(data=True):
                    od_low = (od.get("name") or "").lower()
                    if od.get("label") == "Organization" and any(ov in od_low for ov in org_variants):
                        mems = []
                        for pol_id, _, ed in self.G.in_edges(org_id, data=True):
                            if ed.get("type") != "BELONGS_TO_ORG":
                                continue
                            s_yr = self._safe_int_year(ed.get("start_year"))
                            e_yr = self._safe_int_year(ed.get("end_year"))
                            if qy and s_yr and (s_yr > qy or (e_yr and qy > e_yr)):
                                continue
                            pol_name = self.G.nodes[pol_id].get("name", pol_id)
                            role = ed.get("role") or ""
                            yr_str = f"{s_yr}-{e_yr or 'nay'}" if s_yr else "?"
                            mems.append((self.pagerank_scores.get(pol_id, 0.0), f"{pol_name} ({role}, {yr_str})", pol_id, yr_str))
                        mems.sort(reverse=True)
                        for _, ms, pol_id, yr_str in mems[:15]:
                            org_lines.append(f"- {od.get('name')}: {ms}")
                            evidence_edges.append((pol_id, org_id, "BELONGS_TO_ORG", yr_str))
                            if pol_id not in focus_ids:
                                focus_ids.append(pol_id)
                        if len(org_lines) >= 20:
                            break
                if org_lines:
                    blocks.append(f"[DB Query -> Nhân sự cơ quan '{q.get('org')}']:\n" + "\n".join(org_lines[:20]))

            elif op == "year_events":
                yr = self._safe_int_year(q.get("year"))
                if not yr:
                    continue
                if self.neo4j_driver:
                    self._run_cypher(
                        "MATCH (u)-[r]->(v) WHERE toInteger(r.start_year) = $yr "
                        "AND type(r) IN ['PROMOTED_TO_CENTRAL','TRANSFERRED_TO','HELD_POSITION'] "
                        "RETURN u.id AS uid, u.name AS unm, v.id AS vid, v.name AS vnm, type(r) AS rt LIMIT 50",
                        yr=yr,
                    )
                ev_lines = []
                for u, v, ed in self.G.edges(data=True):
                    if self._safe_int_year(ed.get("start_year")) == yr and ed.get("type") in ("PROMOTED_TO_CENTRAL", "TRANSFERRED_TO", "HELD_POSITION"):
                        rt = ed.get("type")
                        u_nm = self.G.nodes[u].get("name", u)
                        v_nm = self.G.nodes[v].get("name", v)
                        ev_lines.append((self.pagerank_scores.get(u, 0.0), f"- [{rt}] {u_nm} -> {v_nm}", u, v, rt))
                ev_lines.sort(reverse=True)
                if ev_lines:
                    for _, _, u, v, rt in ev_lines[:20]:
                        evidence_edges.append((u, v, rt, str(yr)))
                        if u not in focus_ids:
                            focus_ids.append(u)
                    blocks.append(f"[DB Query -> Sự kiện năm {yr}]:\n" + "\n".join(x[1] for x in ev_lines[:25]))

            elif op == "shortest_paths":
                s_id = self._resolve_pol_by_name(q.get("source"))
                t_id = self._resolve_pol_by_name(q.get("target"))
                if s_id and t_id and s_id != t_id:
                    if self.neo4j_driver:
                        self._run_cypher(
                            "MATCH path = shortestPath((a:Politician {id: $src})-[*..4]-(b:Politician {id: $dst})) "
                            "RETURN [n IN nodes(path) | n.name] AS names, [r IN relationships(path) | type(r)] AS rels",
                            src=s_id, dst=t_id,
                        )
                    res = self.find_multihop_paths(s_id, t_id, mode="kg", max_paths=3)
                    if res.get("ok") and res.get("paths"):
                        p_strs = []
                        for idx, p in enumerate(res["paths"][:3], 1):
                            steps = []
                            for seg in p.get("segments", []):
                                steps.append(f"{seg['from_name']} -[{seg['relation']}]-> {seg['to_name']}")
                                evidence_edges.append((seg["from_id"], seg["to_id"], seg["relation"], seg.get("year") or ""))
                            p_strs.append(f"Lộ trình {idx}: " + " | ".join(steps))
                        focus_ids.extend([s_id, t_id])
                        blocks.append(f"[DB Query -> Đường đi {self.G.nodes[s_id]['name']} <-> {self.G.nodes[t_id]['name']}]:\n" + "\n".join(p_strs))

        return blocks, evidence_edges, focus_ids, covered_pols

    def graphrag_global(self, question=None, model=DEFAULT_MODEL, history=None):
        """Global Search across the full Knowledge Graph, Small-World metrics, communities, and mobility."""
        st = self.network_stats.get("stats", {})
        sw = self.network_stats.get("small_world", {})
        cent = self.network_stats.get("centralities", {})
        comms = self.network_stats.get("communities", [])
        mob = self.network_stats.get("mobility", {})

        top_pr = ", ".join(f"{x['name']} ({x['score']})" for x in cent.get("top_pagerank", [])[:8])
        top_bc = ", ".join(f"{x['name']} ({x['score']})" for x in cent.get("top_betweenness", [])[:8])
        top_deg = ", ".join(f"{x['name']} ({x['score']})" for x in cent.get("top_degree", [])[:8])

        comm_lines = []
        for c in comms[:8]:
            figs = ", ".join(c.get("key_figures", [])[:5])
            comm_lines.append(f"- Cộng đồng C{c.get('community_id')}: {c.get('size')} người (Hạt nhân: {figs})")

        tb = mob.get("transfer_breakdown", {})
        rels = st.get("relation_types", {})
        rels_txt = ", ".join(f"{k}: {v}" for k, v in sorted(rels.items(), key=lambda x: x[1], reverse=True))

        context = (
            f"TỔNG QUAN ĐỒ THỊ TRI THỨC TOÀN MẠNG:\n"
            f"- Tổng nút: {st.get('total_nodes')} ({st.get('node_labels')})\n"
            f"- Tổng cạnh: {st.get('total_edges')} ({rels_txt})\n"
            f"- Bậc trung bình: {st.get('avg_degree')}, Bậc cực đại: {st.get('max_degree')}, Mật độ: {st.get('density')}\n"
            f"- Số thành phần liên thông trên mạng chính khách: {st.get('politician_components')}, LCC = {st.get('largest_connected_component_size')} người\n"
            f"TÍNH CHẤT THẾ GIỚI NHỎ (SMALL-WORLD trên LCC {sw.get('lcc_nodes')} nút, {sw.get('lcc_edges')} cạnh):\n"
            f"- Độ dài đường đi ngắn nhất TB (L): {sw.get('avg_shortest_path_length')} (Đường kính: {sw.get('diameter')}), L_random = {sw.get('random_baseline', {}).get('l_rand_empirical')}\n"
            f"- Hệ số tập trung cụm (C): {sw.get('avg_clustering')} (gấp {sw.get('small_world_gamma')} lần ngẫu nhiên C_rand = {sw.get('random_baseline', {}).get('c_rand_empirical')})\n"
            f"- Chỉ số Thế giới nhỏ sigma = {sw.get('small_world_sigma')} (>> 1 => Đạt chuẩn Small-World)\n"
            f"XẾP HẠNG TRUNG TÂM:\n"
            f"- Top PageRank (ảnh hưởng): {top_pr}\n"
            f"- Top Betweenness (cầu nối): {top_bc}\n"
            f"- Top Degree (kết nối): {top_deg}\n"
            f"8 CỘNG ĐỒNG LỚN NHẤT (Clauset-Newman-Moore):\n" + "\n".join(comm_lines) + "\n"
            f"ĐỘNG HỌC LUÂN CHUYỂN CÁN BỘ:\n"
            f"- Trưởng thành từ cơ sở: {mob.get('grassroots_count')} lượt\n"
            f"- Điều động/luân chuyển: Trung ương->Địa phương {tb.get('CENTRAL_TO_LOCAL', 0)}, Địa phương ngang {tb.get('LOCAL_TRANSFER', 0)}, Địa phương->TW {tb.get('LOCAL_TO_CENTRAL', 0)}, TW ngang {tb.get('CENTRAL_TRANSFER', 0)}\n"
            f"- Thăng tiến từ lãnh đạo tỉnh lên TW: {mob.get('promotions_to_central')} lượt"
        )

        # Build search context: current question + recent user & assistant turns (so pronouns like "ông/bà" resolve to the person in the previous reply)
        evidence_edges = []
        focus_ids = []
        planned_queries = []
        covered_pols = set()

        if question and question.strip():
            planned_queries = self._plan_graph_queries(question, model=model, history=history)
            if planned_queries:
                p_blocks, p_edges, p_focus, covered_pols = self._execute_planned_queries(planned_queries)
                if p_blocks:
                    context = "=== DỮ LIỆU TRUY VẤN TRỰC TIẾP TỪ GRAPH DB (ƯU TIÊN CAO NHẤT) ===\n" + "\n\n".join(p_blocks) + "\n\n" + context
                evidence_edges.extend(p_edges)
                for fid in p_focus:
                    if fid not in focus_ids:
                        focus_ids.append(fid)

        search_text_for_ctx = question or ""
        person_search_texts = [question or ""]
        if history:
            recent_user_msgs = " ".join(m.get("content", "") for m in history[-4:] if m.get("role") == "user")
            recent_asst_msgs = " ".join(m.get("content", "") for m in reversed(history[-4:]) if m.get("role") == "assistant")
            search_text_for_ctx = f"{recent_user_msgs} {search_text_for_ctx}".strip()
            if recent_asst_msgs:
                person_search_texts.append(recent_asst_msgs)
            if recent_user_msgs:
                person_search_texts.append(recent_user_msgs)
        if search_text_for_ctx:
            import re
            years_mentioned = sorted(set(re.findall(r'\b(19\d{2}|20\d{2})\b', search_text_for_ctx)))
            temporal_blocks = []
            for yr in years_mentioned[:2]:
                yr_int = int(yr)
                promoted_list = []
                transfer_list = []
                held_list = []
                for u, v, ed in self.G.edges(data=True):
                    if self._safe_int_year(ed.get("start_year")) != yr_int:
                        continue
                    rtype = ed.get("type")
                    u_name = self.G.nodes[u].get("name", u)
                    v_name = self.G.nodes[v].get("name", v)
                    if rtype == "PROMOTED_TO_CENTRAL":
                        promoted_list.append(f"{u_name} -> {v_name}")
                        evidence_edges.append((u, v, rtype, yr))
                        focus_ids.append(u)
                    elif rtype == "TRANSFERRED_TO":
                        dir_txt = ed.get("direction", "")
                        transfer_list.append(f"{u_name} -> {v_name} ({dir_txt})")
                        evidence_edges.append((u, v, rtype, f"{yr}, {dir_txt}" if dir_txt else yr))
                    elif rtype == "HELD_POSITION" and self.G.nodes[u].get("label") == "Politician":
                        # Rank by politician pagerank so prominent appointments appear first
                        pr = self.pagerank_scores.get(u, 0.0)
                        held_list.append((pr, f"{u_name}: {v_name}", u, v))

                held_list.sort(key=lambda x: x[0], reverse=True)
                for _, _, hu, hv in held_list[:18]:
                    evidence_edges.append((hu, hv, "HELD_POSITION", yr))
                block = [f"SỰ KIỆN BỔ NHIỆM / THĂNG CHỨC / LUÂN CHUYỂN NĂM {yr}:"]
                if promoted_list:
                    block.append(f"- Thăng tiến từ địa phương lên Trung ương ({len(promoted_list)}): " + "; ".join(promoted_list[:20]))
                if transfer_list:
                    block.append(f"- Điều động / Luân chuyển ({len(transfer_list)}): " + "; ".join(transfer_list[:20]))
                if held_list:
                    block.append(
                        f"- Bổ nhiệm / Nhậm chức vụ mới ({len(held_list)} lượt, trích tiêu biểu): "
                        + "; ".join(x[1] for x in held_list[:35])
                    )
                if len(block) > 1:
                    temporal_blocks.append("\n".join(block))
            if temporal_blocks:
                context += "\n\n" + "\n\n".join(temporal_blocks)

        # Office & Current/Latest Holder Retriever (fixes queries like "Chủ tịch nước hiện nay là ai")
        if search_text_for_ctx:
            q_low = search_text_for_ctx.lower()
            office_triggers = [
                "chủ tịch nước", "thủ tướng chính phủ", "thủ tướng", "tổng bí thư",
                "chủ tịch quốc hội", "phó thủ tướng", "bộ trưởng", "thứ trưởng",
                "trưởng ban", "viện trưởng", "chánh án", "thống đốc",
                "tổng kiểm toán", "chủ nhiệm", "bí thư", "chủ tịch ủy ban nhân dân", "chủ tịch ubnd",
            ]
            matched_triggers = [t for t in office_triggers if t in q_low]
            if "tổng bí thư" in matched_triggers:
                matched_triggers = [t for t in matched_triggers if t != "bí thư"]
            if "chủ tịch nước" in matched_triggers or "chủ tịch quốc hội" in matched_triggers:
                pass
            asks_current = any(k in q_low for k in ("hiện nay", "đương nhiệm", "hiện tại", "mới nhất", "bây giờ", "đang giữ"))
            if not matched_triggers and asks_current:
                matched_triggers = ["chủ tịch nước", "thủ tướng chính phủ", "tổng bí thư", "chủ tịch quốc hội"]

            if matched_triggers:
                asks_history = any(k in q_low for k in (
                    "qua các thời kỳ", "qua các thời kì", "lịch sử", "các đời",
                    "thay đổi", "từ trước", "tất cả", "danh sách", "qua từng giai đoạn",
                ))
                queried_years = [int(y) for y in re.findall(r"\b(19\d{2}|20\d{2})\b", q_low)]
                office_rows = []
                year_matched_lines = []
                for pos_id, pd in self.G.nodes(data=True):
                    if pd.get("label") != "Position":
                        continue
                    p_name = pd.get("name", "")
                    p_low = p_name.lower()
                    if any(trig in p_low for trig in matched_triggers):
                        if "phó " not in q_low and p_low.startswith("phó "):
                            continue
                        if "quyền " not in q_low and p_low.startswith("quyền "):
                            continue
                        holders = []
                        for pol_id, _, ed in self.G.in_edges(pos_id, data=True):
                            if ed.get("type") != "HELD_POSITION":
                                continue
                            if self.G.nodes[pol_id].get("label") != "Politician":
                                continue
                            s_yr = int(ed.get("start_year") or 0)
                            e_yr = int(ed.get("end_year") or 0)
                            is_incumbent = 1 if (e_yr == 0 and s_yr >= 2021) else 0
                            eff_end = e_yr if e_yr > 0 else (9999 if s_yr >= 2021 else s_yr)
                            pr = self.pagerank_scores.get(pol_id, 0.0)
                            holders.append((is_incumbent, eff_end, s_yr, pr, pol_id, s_yr, e_yr))

                            for qy in queried_years:
                                active_in_qy = (
                                    s_yr > 0 and s_yr <= qy
                                    and ((e_yr > 0 and qy <= e_yr) or (e_yr == 0 and (qy - s_yr <= 10 or s_yr >= 2021)))
                                )
                                if active_in_qy:
                                    pol_name = self.G.nodes[pol_id].get("name", pol_id)
                                    yr_str = f"{s_yr}-{'nay' if (e_yr == 0 and s_yr >= 2021) else (e_yr or '?')}"
                                    year_matched_lines.append((len(p_name), qy, f"- [{qy}] {p_name}: {pol_name} ({yr_str})", pol_id, pos_id, yr_str))

                        if holders:
                            if asks_history:
                                holders.sort(key=lambda x: (x[5] or 9999, x[6] or 9999))
                                cap = 25
                            else:
                                holders.sort(reverse=True)
                                cap = 10
                            max_inc = max(h[0] for h in holders)
                            max_end = max(h[1] for h in holders)
                            max_start = max(h[2] for h in holders)
                            office_rows.append((max_inc, max_end, max_start, p_name, pos_id, holders[:cap]))

                if year_matched_lines:
                    year_matched_lines.sort(key=lambda x: x[0])
                    ym_strs = []
                    seen_ym = set()
                    for _, _, line_s, pol_id, pos_id, yr_str in year_matched_lines[:15]:
                        if line_s not in seen_ym:
                            seen_ym.add(line_s)
                            ym_strs.append(line_s)
                            evidence_edges.append((pol_id, pos_id, "HELD_POSITION", yr_str))
                            if pol_id not in focus_ids:
                                focus_ids.append(pol_id)
                    context += "\n\nNGƯỜI GIỮ CHỨC VỤ ĐÚNG VÀO NĂM ĐƯỢC HỎI:\n" + "\n".join(ym_strs)

                if office_rows:
                    office_rows.sort(key=lambda x: (x[0], x[1], x[2], len(x[5])), reverse=True)
                    off_lines = []
                    for _, _, _, p_name, pos_id, top_holders in office_rows[:12]:
                        h_strs = []
                        for _, _, _, _, pol_id, s_yr, e_yr in top_holders:
                            pol_name = self.G.nodes[pol_id].get("name", pol_id)
                            yr_str = f"{s_yr}-{'nay' if (e_yr == 0 and s_yr >= 2021) else (e_yr or '?')}" if s_yr else "không rõ năm"
                            h_strs.append(f"{pol_name} ({yr_str})")
                            evidence_edges.append((pol_id, pos_id, "HELD_POSITION", yr_str))
                            if pol_id not in focus_ids:
                                focus_ids.append(pol_id)
                        off_lines.append(f"- {p_name}: " + "; ".join(h_strs))
                    context += "\n\nTRA CỨU CHỨC VỤ & LỊCH SỬ NGƯỜI NẮM GIỮ:\n" + "\n".join(off_lines)

        # If question or recent context (including assistant's last answer) mentions any specific politician name,
        # enrich with their full Node Portrait: career timeline ("Chức danh, sự nghiệp") & staff network ("Mạng lưới nhân sự")
        matched_pol_ids = []
        for seg_txt in person_search_texts:
            seg_low = (seg_txt or "").lower()
            if not seg_low:
                continue
            for nid, d in self.G.nodes(data=True):
                if d.get("label") == "Politician" and nid not in matched_pol_ids:
                    nm = d.get("name", "")
                    if len(nm) >= 5 and nm.lower() in seg_low:
                        matched_pol_ids.append(nid)
                        if len(matched_pol_ids) >= 3:
                            break
            if matched_pol_ids:
                break

        if matched_pol_ids:
            q_low = (search_text_for_ctx or "").lower()
            min_yr = 0
            m_from = re.search(r"từ năm\s+(19\d{2}|20\d{2})", q_low)
            if m_from:
                min_yr = int(m_from.group(1))
            extra_profiles = []
            for nid in matched_pol_ids[:2]:
                if nid in covered_pols:
                    continue
                nm = self.G.nodes[nid].get("name", nid)
                if nid not in focus_ids:
                    focus_ids.append(nid)
                for _, tv, ted in self.G.out_edges(nid, data=True):
                    if ted.get("type") in ("HELD_POSITION", "PROMOTED_TO_CENTRAL", "PREDECESSOR_OF", "SUCCESSOR_OF", "DEPUTY_OF", "ROSE_FROM_GRASSROOTS", "TRANSFERRED_TO"):
                        evidence_edges.append((nid, tv, ted.get("type"), str(ted.get("start_year") or "")))
                pt = self.get_node_portrait(nid, hops=1, max_ego_nodes=25)
                if pt:
                    # 1. Career timeline ("Chức danh, sự nghiệp")
                    tl_strs = []
                    for ev in pt.get("timeline", []):
                        sy = int(ev.get("year") or 0)
                        ey = int(ev.get("end_year") or 0)
                        if min_yr and sy and sy < min_yr and (not ey or ey < min_yr):
                            continue
                        yr_lbl = f"{sy}-{ey or 'nay'}" if sy else "không rõ năm"
                        tl_strs.append(f"[{yr_lbl}] {ev.get('title')} ({ev.get('type')})")
                    if not tl_strs:
                        tl_strs = [f"{x['name']} ({x.get('start_year') or '?'}-{x.get('end_year') or 'nay'})" for x in pt.get("positions", [])[:12]]

                    # 2. Staff & leadership network ("Mạng lưới nhân sự")
                    rels = pt.get("relations") or {}
                    rel_parts = []
                    for rkey, rlabel in (
                        ("predecessors", "Tiền nhiệm"),
                        ("successors", "Kế nhiệm"),
                        ("superiors", "Cấp trên"),
                        ("deputies", "Cấp phó/phụ tá"),
                        ("co_leaders", "Đồng lãnh đạo nổi bật"),
                    ):
                        items = rels.get(rkey) or []
                        if items:
                            names_s = ", ".join(
                                f"{it.get('name')} ({it.get('role') or it.get('type') or ''})".strip(" ()")
                                for it in items[:8]
                            )
                            rel_parts.append(f"{rlabel}: {names_s}")
                    terms_s = ", ".join(t.get("term", "") for t in pt.get("party_terms", []) if t.get("term"))
                    extra_profiles.append(
                        f"[Hồ sơ chân dung {nm}]: Sinh {pt['profile']['birth_year'] or '?'}, Quê {pt['profile']['hometown'] or '?'}, "
                        f"PageRank #{pt['sna'].get('pagerank_rank', '?')}, Betweenness #{pt['sna'].get('betweenness_rank', '?')}, "
                        f"Cụm C{pt['sna']['community_id']}" + (f", Khóa Đảng: {terms_s}" if terms_s else "") + ".\n"
                        f"  - Chức danh & sự nghiệp thăng tiến (theo thời gian): {'; '.join(tl_strs[:25])}\n"
                        f"  - Mạng lưới nhân sự: {(' | '.join(rel_parts)) if rel_parts else 'không có'}"
                    )
            if extra_profiles:
                context += "\n\nTHÔNG TIN CHÂN DUNG, SỰ NGHIỆP & MẠNG LƯỚI NHÂN SỰ:\n" + "\n".join(extra_profiles)

        if question and question.strip():
            prompt = (
                "Bạn là chuyên gia GraphRAG Global Search cho Đồ thị Tri thức Chính trị gia Việt Nam.\n"
                "Hãy trả lời câu hỏi của người dùng bằng tiếng Việt súc tích, chính xác, CHỈ DỰA TRÊN số liệu toàn mạng dưới đây (tuyệt đối không bịa thêm số liệu).\n\n"
                f"=== TỔNG HỢP TRI THỨC TOÀN MẠNG ===\n{context}\n\n"
                f"=== CÂU HỎI ===\n{question.strip()}"
            )
        else:
            prompt = (
                "Bạn là chuyên gia GraphRAG Global Search cho Đồ thị Tri thức Chính trị gia Việt Nam.\n"
                "Hãy viết bản tóm tắt tổng quan toàn mạng lưới (4 gạch đầu dòng súc tích) từ dữ liệu dưới đây: "
                "(1) Quy mô & cấu trúc Thế giới nhỏ, (2) Các nhân vật trung tâm & cầu nối nổi bật, (3) Phân bố 8 cộng đồng chính, (4) Xu hướng luân chuyển cán bộ.\n\n"
                f"=== TỔNG HỢP TRI THỨC TOÀN MẠNG ===\n{context}"
            )

        try:
            answer = self._call_ollama(prompt, model=model, history=history)
            # If no specific year/person evidence edges were matched, build a core backbone reasoning subgraph
            if not evidence_edges:
                top_hubs = [nid for nid, _ in sorted(self.pagerank_scores.items(), key=lambda x: x[1], reverse=True)[:18]]
                hub_set = set(top_hubs)
                for u, v, ed in self.subG.edges(data=True):
                    if u in hub_set and v in hub_set:
                        evidence_edges.append((u, v, ed.get("relation", "CO_LEADER"), ""))
                        if len(evidence_edges) >= 30:
                            break
                focus_ids = top_hubs[:3]
            rg, chain = self._build_reasoning_subgraph(evidence_edges, focus_ids=focus_ids, max_nodes=35)
            return {
                "ok": True,
                "mode": "global",
                "data_backend": self.data_backend,
                "model": model,
                "answer": answer,
                "planned_queries": planned_queries,
                "cypher_queries": list(self.last_cypher_queries),
                "reasoning_graph": rg,
                "reasoning_chain": chain,
            }
        except Exception as e:
            return {"ok": False, "mode": "global", "error": f"Không thể kết nối Ollama ({model}): {e}"}

    def graphrag_dispatch(self, query_text, current_pol_id=None, source_id=None, target_id=None, multihop_space="politician", model=DEFAULT_MODEL, history=None):
        """
        Route GraphRAG query using slash commands:
        - Default (no slash): Global Search across the entire network.
        - /focus [question] or /node [question]: Local Search on current_pol_id.
        - /path [A -> B] or /multihop [A -> B]: Multi-hop path search + explanation.
        - /global [question]: Explicit Global Search.
        """
        raw = (query_text or "").strip()
        low = raw.lower()

        if low.startswith("/focus") or low.startswith("/node"):
            q = raw.split(None, 1)[1].strip() if len(raw.split(None, 1)) > 1 else None
            if not current_pol_id:
                return {"ok": False, "mode": "focus", "error": "Chưa có node nào đang được chọn để chạy /focus."}
            res = self.graphrag_portrait(current_pol_id, question=q, model=model, history=history)
            res["mode"] = "focus"
            return res

        if low.startswith("/path") or low.startswith("/multihop"):
            rest = raw.split(None, 1)[1].strip() if len(raw.split(None, 1)) > 1 else ""
            s_id, t_id = source_id, target_id
            if rest:
                import re
                parts = [p.strip() for p in re.split(r'->|=>|\||,', rest, maxsplit=1) if p.strip()]
                if len(parts) == 2:
                    m1 = self.search_politicians(parts[0], limit=1)
                    m2 = self.search_politicians(parts[1], limit=1)
                    if m1 and m2:
                        s_id, t_id = m1[0]["id"], m2[0]["id"]
                    else:
                        return {"ok": False, "mode": "multihop", "error": f"Không tìm thấy nhân vật trong '{rest}'. Hãy thử: /path Phạm Minh Chính -> Võ Trọng Việt"}
            if not s_id or not t_id:
                return {"ok": False, "mode": "multihop", "error": "Vui lòng nhập dạng: /path Tên A -> Tên B (hoặc chọn 2 người ở mục Multi-hop)."}
            res = self.graphrag_multihop(s_id, t_id, mode=multihop_space, model=model, history=history)
            res["mode"] = "multihop"
            return res

        if low.startswith("/global"):
            q = raw.split(None, 1)[1].strip() if len(raw.split(None, 1)) > 1 else None
            return self.graphrag_global(question=q, model=model, history=history)

        # Default: Global Search
        return self.graphrag_global(question=raw or None, model=model, history=history)
