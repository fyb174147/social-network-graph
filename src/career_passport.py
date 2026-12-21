# -*- coding: utf-8 -*-
"""Build evidence-backed Political Career Passport responses.

This module keeps Passport-specific normalization and milestone rules behind one
small interface so Flask callers and tests do not need to know graph internals.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import deque


class CareerPassportBuilder:
    """Build a stable Passport response from a loaded graph engine."""

    MAX_RELATED = 50
    MAX_HOPS = 2
    _LOCAL_LEADERSHIP = re.compile(
        r"\b(?:bí thư tỉnh ủy|bí thư thành ủy|chủ tịch ubnd|phó bí thư tỉnh|"
        r"phó bí thư thành|chủ tịch hđnd|tỉnh ủy viên)\b",
        re.IGNORECASE,
    )

    def __init__(self, engine):
        self.engine = engine

    def build(self, pol_id, hops=1, max_related=50):
        """Return a stable Passport response or ``None`` for an unknown person."""
        if not self._is_politician(pol_id):
            return None

        hops = self._normalize_hops(hops)
        max_related = self._normalize_related_limit(max_related)
        portrait = self.engine.get_node_portrait(
            pol_id, hops=1, max_ego_nodes=max_related, include_cross=False
        )
        if not portrait:
            return None

        profile = portrait.get("profile", {})
        timeline = self._normalize_timeline(portrait.get("timeline", []), profile)
        positions = self._normalize_positions(portrait.get("positions", []), profile)
        organizations = self._normalize_organizations(portrait.get("organizations", []))
        locations = self._locations(pol_id, portrait)
        milestones = self._milestones(timeline, positions)
        related = self._related_people(pol_id, hops, max_related)
        sources = self._sources(profile, timeline)
        warnings = self._warnings(timeline, positions, organizations, locations, sources)

        return {
            "profile": profile,
            "fingerprint": self._fingerprint(portrait.get("sna", {})),
            "career_journey": timeline,
            "positions": positions,
            "organizations": organizations,
            "locations": locations,
            "milestones": milestones,
            "related_people": related,
            "sources": sources,
            "warnings": warnings,
        }

    def _is_politician(self, pol_id):
        return bool(
            pol_id
            and pol_id in self.engine.G
            and self.engine.G.nodes[pol_id].get("label") == "Politician"
        )

    @staticmethod
    def _normalize_hops(hops):
        try:
            value = int(hops)
        except (TypeError, ValueError):
            value = 1
        return max(1, min(CareerPassportBuilder.MAX_HOPS, value))

    @staticmethod
    def _normalize_related_limit(limit):
        try:
            value = int(limit)
        except (TypeError, ValueError):
            value = CareerPassportBuilder.MAX_RELATED
        return max(1, min(CareerPassportBuilder.MAX_RELATED, value))

    @staticmethod
    def _event_id(event):
        stable = {
            key: event.get(key)
            for key in (
                "type",
                "start_year",
                "end_year",
                "position",
                "organization",
                "location",
                "label",
                "evidence",
            )
        }
        digest = hashlib.sha1(
            json.dumps(stable, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
        return f"career-{digest}"

    def _normalize_timeline(self, events, profile):
        output = []
        seen = set()
        source_url = profile.get("wiki_url")
        for raw in events or []:
            event = dict(raw or {})
            start_year = event.get("start_year", event.get("year"))
            end_year = event.get("end_year")
            start_year = self._year_or_none(start_year)
            end_year = self._year_or_none(end_year)
            if end_year == 0:
                end_year = None
            event_type = str(event.get("type") or "UNKNOWN").lower()
            title = event.get("title") or event.get("label") or "Sự kiện nghề nghiệp"
            detail = event.get("detail") or ""
            evidence = str(event.get("evidence") or "").strip()
            normalized = {
                "type": event_type,
                "label": title,
                "start_year": start_year,
                "end_year": end_year,
                "position": event.get("position"),
                "organization": event.get("organization"),
                "location": event.get("location"),
                "detail": detail,
                "evidence": evidence,
                "source_url": source_url,
            }
            key = tuple(normalized.get(k) for k in normalized if k != "source_url")
            if key in seen:
                continue
            seen.add(key)
            normalized["id"] = self._event_id(normalized)
            output.append(normalized)
        output.sort(
            key=lambda item: (
                item["start_year"] is None,
                item["start_year"] if item["start_year"] is not None else 9999,
                item["id"],
            )
        )
        return output

    @staticmethod
    def _year_or_none(value):
        try:
            year = int(value)
        except (TypeError, ValueError):
            return None
        return year if year > 0 else None

    @staticmethod
    def _normalize_positions(positions, profile):
        output = []
        for position in positions or []:
            item = dict(position or {})
            item.setdefault("start_year", None)
            item.setdefault("end_year", None)
            item.setdefault("organization", None)
            item.setdefault("location", None)
            item["source_url"] = profile.get("wiki_url")
            output.append(item)
        output.sort(
            key=lambda item: (
                item.get("start_year") is None,
                item.get("start_year") or 9999,
                item.get("name", ""),
            )
        )
        return output

    @staticmethod
    def _normalize_organizations(organizations):
        output = []
        for organization in organizations or []:
            item = dict(organization or {})
            item.setdefault("role", "")
            item.setdefault("start_year", None)
            item.setdefault("end_year", None)
            item.setdefault("is_central", False)
            output.append(item)
        output.sort(key=lambda item: (item.get("start_year") is None, item.get("start_year") or 9999, item.get("name", "")))
        return output

    def _locations(self, pol_id, portrait):
        locations = []
        seen = set()
        graph = self.engine.G
        for _, target, edge in graph.out_edges(pol_id, data=True):
            relation = edge.get("type")
            if relation == "NATIVE_OF":
                item = {"id": target, "name": graph.nodes[target].get("name", target), "type": "native", "source_url": portrait.get("profile", {}).get("wiki_url")}
            elif relation == "DELEGATE_OF":
                item = {"id": target, "name": graph.nodes[target].get("name", target), "type": "delegation", "term": edge.get("term", ""), "source_url": portrait.get("profile", {}).get("wiki_url")}
            else:
                continue
            key = (item["id"], item["type"], item.get("term", ""))
            if key not in seen:
                seen.add(key)
                locations.append(item)
        locations.sort(key=lambda item: (item["type"], item.get("name", "")))
        return locations

    def _fingerprint(self, sna):
        return {
            "pagerank": sna.get("pagerank", 0),
            "pagerank_rank": sna.get("pagerank_rank"),
            "betweenness": sna.get("betweenness", 0),
            "betweenness_rank": sna.get("betweenness_rank"),
            "degree_centrality": sna.get("degree_centrality", 0),
            "degree_rank": sna.get("degree_rank"),
            "sub_degree": sna.get("sub_degree", 0),
            "kg_degree": sna.get("kg_degree", 0),
            "community_id": sna.get("community_id"),
            "community_size": sna.get("community_size", 0),
            "community_hubs": sna.get("community_hubs", []),
        }

    def _milestones(self, timeline, positions):
        milestones = []

        def add(kind, label, source):
            if not source:
                return
            milestones.append({
                "id": f"milestone-{kind}-{source['id']}",
                "type": kind,
                "label": label,
                "event_id": source["id"],
                "start_year": source.get("start_year"),
                "evidence": source.get("evidence", ""),
                "source_url": source.get("source_url"),
            })

        ordered_positions = sorted(
            positions,
            key=lambda item: (item.get("start_year") is None, item.get("start_year") or 9999),
        )
        if ordered_positions:
            first = ordered_positions[0]
            add(
                "first_position",
                f"Chức vụ đầu tiên: {first.get('name', 'Chưa rõ')}",
                self._position_as_event(first),
            )

        for event_type, label in (
            ("ROSE_FROM_GRASSROOTS", "Bắt đầu từ cơ sở"),
            ("TRANSFERRED_TO", "Mốc luân chuyển hoặc điều động"),
            ("PROMOTED_TO_CENTRAL", "Mốc thăng tiến lên Trung ương"),
        ):
            match = next((event for event in timeline if event["type"].upper() == event_type), None)
            add(event_type.lower(), label, match)

        local = next(
            (
                event
                for event in timeline
                if event["type"].upper() == "HELD_POSITION"
                and self._LOCAL_LEADERSHIP.search(
                    f"{event.get('label', '')} {event.get('detail', '')}"
                )
            ),
            None,
        )
        add("first_local_leadership", "Lần đầu giữ vai trò lãnh đạo địa phương", local)

        if ordered_positions:
            latest = max(
                ordered_positions,
                key=lambda item: (item.get("end_year") or item.get("start_year") or 0, item.get("start_year") or 0),
            )
            add("latest_position", f"Chức vụ gần nhất: {latest.get('name', 'Chưa rõ')}", self._position_as_event(latest))

        return milestones

    @staticmethod
    def _position_as_event(position):
        position_id = position.get("id") or position.get("name") or "position"
        event = {
            "id": f"position-{position_id}",
            "start_year": position.get("start_year"),
            "end_year": position.get("end_year"),
            "evidence": "",
            "source_url": position.get("source_url"),
            "label": position.get("name", "Chức vụ"),
        }
        return event

    def _related_people(self, pol_id, hops, max_related):
        graph = self.engine.subG
        if pol_id not in graph:
            return []
        distances = {pol_id: 0}
        queue = deque([pol_id])
        while queue:
            current = queue.popleft()
            if distances[current] >= hops:
                continue
            for neighbor in sorted(graph.neighbors(current)):
                if neighbor not in distances:
                    distances[neighbor] = distances[current] + 1
                    queue.append(neighbor)

        related = []
        for node_id, distance in distances.items():
            if node_id == pol_id:
                continue
            name = self.engine.G.nodes[node_id].get("name")
            if not name or name == node_id:
                continue
            relation_types = self._relation_types(pol_id, node_id)
            related.append({
                "id": node_id,
                "name": name,
                "distance": distance,
                "relation_types": relation_types,
                "degree": int(graph.degree(node_id)),
                "pagerank": round(self.engine.pagerank_scores.get(node_id, 0.0), 6),
            })
        related.sort(key=lambda item: (item["distance"], -item["pagerank"], item["id"]))
        return related[:max_related]

    def _relation_types(self, source_id, target_id):
        values = set()
        graph = self.engine.G
        for _, target, edge in graph.out_edges(source_id, data=True):
            if target == target_id:
                values.add(edge.get("type", "RELATED"))
        for _, target, edge in graph.out_edges(target_id, data=True):
            if target == source_id:
                values.add(edge.get("type", "RELATED"))
        return sorted(values) or ["RELATED"]

    @staticmethod
    def _sources(profile, timeline):
        sources = []
        seen = set()
        for event in timeline:
            url = event.get("source_url")
            if url and url not in seen:
                seen.add(url)
                sources.append({"url": url, "label": "Wikipedia tiếng Việt"})
        if profile.get("wiki_url") and profile["wiki_url"] not in seen:
            sources.append({"url": profile["wiki_url"], "label": "Wikipedia tiếng Việt"})
        return sources

    @staticmethod
    def _warnings(timeline, positions, organizations, locations, sources):
        warnings = []
        if not timeline:
            warnings.append({"code": "missing_career_journey", "message": "Chưa có sự kiện nghề nghiệp được trích xuất."})
        if not positions:
            warnings.append({"code": "missing_positions", "message": "Chưa có chức vụ được trích xuất."})
        if not organizations:
            warnings.append({"code": "missing_organizations", "message": "Chưa có tổ chức được trích xuất."})
        if not locations:
            warnings.append({"code": "missing_locations", "message": "Chưa có địa phương được trích xuất."})
        if not sources:
            warnings.append({"code": "missing_sources", "message": "Chưa có URL nguồn cho hồ sơ."})
        if timeline and all(event.get("start_year") is None for event in timeline):
            warnings.append({"code": "missing_event_years", "message": "Các sự kiện nghề nghiệp chưa có năm xác định."})
        return warnings
