from __future__ import annotations

import heapq
import math
import random
import threading
import time
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
import networkx as nx
from pydantic import BaseModel
import uvicorn

from src.algorithms.dstar_lite import IncrementalRoutePlanner
from src.algorithms.search import SearchResult, _path_cost, astar_search, bfs, dfs
from src.core.graph import DynamicTrafficState, edge_travel_time, haversine_m, max_speed_mps
from src.core.osm_loader import load_quito_buildings, load_quito_graph
from src.core.traffic_events import TrafficScheduler

ALGORITHMS = [
    "BFS",
    "DFS",
    "Dijkstra",
    "UCS",
    "GBFS (Voraz)",
    "A* (Haversine)",
    "Weighted A* (ε=1.5)",
    "Weighted A* (ε=2.0)",
    "D* Lite (Replan)",
]


class CoordRequest(BaseModel):
    lat: float
    lon: float


class AlgoRequest(BaseModel):
    algorithm: str


class ConfigRequest(BaseModel):
    paused: bool | None = None
    auto_traffic: bool | None = None
    auto_blocks: bool | None = None
    speed: float | None = None


def gbfs_search(
    G: nx.MultiDiGraph,
    start: int,
    goal: int,
    state: DynamicTrafficState | None = None,
) -> SearchResult:
    t0 = time.perf_counter()
    v_max = max_speed_mps(G)
    g_lat, g_lon = float(G.nodes[goal]["y"]), float(G.nodes[goal]["x"])

    def h(node: int) -> float:
        nd = G.nodes[node]
        return haversine_m(float(nd["y"]), float(nd["x"]), g_lat, g_lon) / v_max

    pq: list[tuple[float, int]] = [(h(start), start)]
    parent: dict[int, int] = {}
    visited: set[int] = set()
    expanded = 0

    while pq:
        _, curr = heapq.heappop(pq)
        if curr in visited:
            continue
        visited.add(curr)
        expanded += 1
        if curr == goal:
            break
        for _, nbr, key in G.out_edges(curr, keys=True):
            if math.isinf(edge_travel_time(G, curr, nbr, key, state)):
                continue
            if nbr not in visited:
                parent[nbr] = curr
                heapq.heappush(pq, (h(nbr), nbr))

    path: list[int] = []
    if goal == start:
        path = [start]
    elif goal in parent:
        curr = goal
        path = [goal]
        while curr != start:
            curr = parent[curr]
            path.append(curr)
        path.reverse()

    cost = _path_cost(G, path, state) if path else math.inf
    return SearchResult("GBFS (Voraz)", path, cost, expanded, (time.perf_counter() - t0) * 1000)


class RoutePulseState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.G: nx.MultiDiGraph = load_quito_graph()
        self.state = DynamicTrafficState()
        self.scheduler = TrafficScheduler(seed=42)
        self.nodes = [int(n) for n in self.G.nodes()]

        lats = [float(self.G.nodes[n]["y"]) for n in self.nodes]
        lons = [float(self.G.nodes[n]["x"]) for n in self.nodes]
        self.lat0 = sum(lats) / max(1, len(lats))
        self.lon0 = sum(lons) / max(1, len(lons))
        self.cos_lat0 = math.cos(math.radians(self.lat0))

        self.node_xy: dict[int, tuple[float, float]] = {}
        xs, ys = [], []
        for n in self.nodes:
            xy = self._project(float(self.G.nodes[n]["y"]), float(self.G.nodes[n]["x"]))
            self.node_xy[n] = xy
            xs.append(xy[0])
            ys.append(xy[1])

        self.bounds = {
            "minX": (min(xs) if xs else -600.0) - 180.0,
            "maxX": (max(xs) if xs else 600.0) + 180.0,
            "minY": (min(ys) if ys else -600.0) - 180.0,
            "maxY": (max(ys) if ys else 600.0) + 180.0,
        }

        raw_buildings = load_quito_buildings()
        self.buildings_xy: list[list[list[float]]] = [
            [[self._project(lat, lon)[0], self._project(lat, lon)[1]] for lat, lon in poly]
            for poly in raw_buildings
            if len(poly) >= 3
        ]

        self.edges_meta: list[dict[str, Any]] = []
        self.outgoing_edges: dict[int, list[int]] = {}
        for u, v, key, data in self.G.edges(keys=True, data=True):
            u_i, v_i, k_i = int(u), int(v), int(key)
            lat1, lon1 = float(self.G.nodes[u_i]["y"]), float(self.G.nodes[u_i]["x"])
            lat2, lon2 = float(self.G.nodes[v_i]["y"]), float(self.G.nodes[v_i]["x"])
            geom = data.get("geometry")
            if geom is not None and hasattr(geom, "coords"):
                pts = [self._project(float(lat), float(lon)) for lon, lat in geom.coords]
            else:
                pts = [self._project(lat1, lon1), self._project(lat2, lon2)]

            cum_dist = [0.0]
            for i in range(1, len(pts)):
                cum_dist.append(cum_dist[-1] + math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]))
            total_len = max(1.0, cum_dist[-1])

            highway = data.get("highway", "residential")
            if isinstance(highway, list):
                highway = highway[0]
            lanes = 2 if highway in {"primary", "secondary", "trunk", "tertiary"} else 1
            name = data.get("name")
            if isinstance(name, list):
                name = name[0]

            idx = len(self.edges_meta)
            self.edges_meta.append(
                {
                    "u": u_i,
                    "v": v_i,
                    "key": k_i,
                    "pts": pts,
                    "cum_dist": cum_dist,
                    "total_len": total_len,
                    "lanes": lanes,
                    "name": str(name) if name else "",
                    "mid": ((lat1 + lat2) / 2.0, (lon1 + lon2) / 2.0),
                }
            )
            self.outgoing_edges.setdefault(u_i, []).append(idx)

        self.edge_lookup: dict[tuple[int, int], int] = {(e["u"], e["v"]): i for i, e in enumerate(self.edges_meta)}

        rng = random.Random(42)
        self.bg_cars: list[dict[str, Any]] = []
        if self.edges_meta:
            for i in range(min(44, len(self.edges_meta))):
                e_idx = rng.randrange(len(self.edges_meta))
                e = self.edges_meta[e_idx]
                self.bg_cars.append(
                    {
                        "id": i,
                        "edge_idx": e_idx,
                        "dist": rng.uniform(0.0, e["total_len"]),
                        "speed_mps": rng.uniform(6.5, 11.0),
                        "color": rng.choice(["#94a3b8", "#cbd5e1", "#64748b", "#a3e635"]),
                        "queue": False,
                    }
                )

        self.algorithm = "A* (Haversine)"
        self.paused = False
        self.auto_traffic = True
        self.auto_blocks = True
        self.speed = 0.65
        self.tick = 0
        self.replans = 0
        self.last_replan_ms = 0.0
        self.last_nodes_expanded = 0
        self.last_cost_s = 0.0
        self.events_log: list[str] = ["Depósito fijo listo. Elige Recogida y Entrega en el mapa."]
        self.manual_blocked_pairs: set[tuple[int, int]] = set()

        # Auditoría acumulada por modelo
        self.audit_runs: list[dict[str, Any]] = []
        self.audit_summary: dict[str, dict[str, Any]] = {}
        self._dstar_planner: IncrementalRoutePlanner | None = None

        n_total = len(self.nodes)
        self.depot = self.nodes[0]
        self.pickup = self.nodes[max(1, n_total // 4)]
        self.dropoff = self.nodes[max(2, (3 * n_total) // 4)]

        self.truck_node = self.depot
        self.prev_node = self.depot
        self.seg_progress = 0.0
        self.has_package = False
        self.delivered = False
        self.active_path: list[int] = []
        self.path_idx = 0

        self._recompute_route(count_replan=False, record_audit=True)

    def _project(self, lat: float, lon: float) -> tuple[float, float]:
        r = 6_371_000.0
        return (math.radians(lon - self.lon0) * r * self.cos_lat0, -math.radians(lat - self.lat0) * r)

    def _nearest_node(self, lat: float, lon: float) -> int:
        best_n = self.nodes[0]
        best_d = math.inf
        for n in self.nodes:
            d = haversine_m(lat, lon, float(self.G.nodes[n]["y"]), float(self.G.nodes[n]["x"]))
            if d < best_d:
                best_d = d
                best_n = n
        return best_n

    def _run_algorithm(self, algo_name: str, start: int, goal: int, is_replan: bool = False) -> SearchResult:
        if start == goal:
            return SearchResult(algo_name, [start], 0.0, 0, 0.01)
        if algo_name == "BFS":
            return bfs(self.G, start, goal, self.state)
        if algo_name == "DFS":
            return dfs(self.G, start, goal, self.state)
        if algo_name == "Dijkstra":
            res = astar_search(self.G, start, goal, mode="ucs", state=self.state)
            res.algorithm = "Dijkstra"
            return res
        if algo_name == "UCS":
            return astar_search(self.G, start, goal, mode="ucs", state=self.state)
        if algo_name == "GBFS (Voraz)":
            return gbfs_search(self.G, start, goal, self.state)
        if algo_name == "Weighted A* (ε=1.5)":
            return astar_search(self.G, start, goal, mode="weighted_astar", epsilon=1.5, state=self.state)
        if algo_name == "Weighted A* (ε=2.0)":
            return astar_search(self.G, start, goal, mode="weighted_astar", epsilon=2.0, state=self.state)
        if algo_name == "D* Lite (Replan)":
            if self._dstar_planner is None or self._dstar_planner.goal != goal or not is_replan:
                self._dstar_planner = IncrementalRoutePlanner.create(self.G, start, goal, self.state)
                return self._dstar_planner.compute_initial_route()
            return self._dstar_planner.replan(current_node=start)
        return astar_search(self.G, start, goal, mode="astar_haversine", state=self.state)

    def _record_audit(self, res: SearchResult, kind: str) -> None:
        entry = {
            "tick": self.tick,
            "kind": kind,
            "algorithm": res.algorithm,
            "cost_s": round(res.cost_s, 2) if math.isfinite(res.cost_s) else None,
            "nodes_expanded": res.nodes_expanded,
            "elapsed_ms": round(res.elapsed_ms, 3),
        }
        self.audit_runs.insert(0, entry)
        self.audit_runs = self.audit_runs[:120]

        agg = self.audit_summary.setdefault(
            res.algorithm,
            {"algorithm": res.algorithm, "runs": 0, "total_ms": 0.0, "max_ms": 0.0, "total_exp": 0, "last_cost_s": None},
        )
        agg["runs"] += 1
        agg["total_ms"] = round(agg["total_ms"] + res.elapsed_ms, 3)
        agg["max_ms"] = round(max(agg["max_ms"], res.elapsed_ms), 3)
        agg["avg_ms"] = round(agg["total_ms"] / agg["runs"], 3)
        agg["total_exp"] += res.nodes_expanded
        agg["last_cost_s"] = round(res.cost_s, 2) if math.isfinite(res.cost_s) else None

    def _recompute_route(self, count_replan: bool = True, record_audit: bool = True) -> None:
        if self.delivered:
            self.active_path = [self.truck_node]
            self.path_idx = 0
            self.seg_progress = 0.0
            return
        goal = self.dropoff if self.has_package else self.pickup
        res = self._run_algorithm(self.algorithm, self.truck_node, goal, is_replan=count_replan)
        self.active_path = res.path if res.path else [self.truck_node]
        self.path_idx = 0
        self.seg_progress = 0.0
        self.last_replan_ms = res.elapsed_ms
        self.last_nodes_expanded = res.nodes_expanded
        self.last_cost_s = res.cost_s if math.isfinite(res.cost_s) else -1.0
        if count_replan:
            self.replans += 1
        if record_audit:
            self._record_audit(res, "replan" if count_replan else "ruta")

    def benchmark_all_models(self) -> dict[str, Any]:
        with self.lock:
            goal = self.dropoff if self.has_package else self.pickup
            rows = []
            for algo in ALGORITHMS:
                res = self._run_algorithm(algo, self.truck_node, goal, is_replan=False)
                self._record_audit(res, "benchmark")
                rows.append(
                    {
                        "algorithm": res.algorithm,
                        "cost_s": round(res.cost_s, 2) if math.isfinite(res.cost_s) else None,
                        "nodes_expanded": res.nodes_expanded,
                        "elapsed_ms": round(res.elapsed_ms, 3),
                        "path_len": len(res.path),
                    }
                )
            rows.sort(key=lambda r: r["elapsed_ms"], reverse=True)
            return {"rows": rows, "slowest": rows[0]["algorithm"] if rows else None}

    def _path_valid(self) -> bool:
        if len(self.active_path) < 2 or self.path_idx >= len(self.active_path) - 1:
            return True
        for u, v in zip(self.active_path[self.path_idx : -1], self.active_path[self.path_idx + 1 :]):
            if not self.G.has_edge(u, v):
                return False
            for key in self.G[u][v]:
                if (u, v, key) not in self.state.blocked_edges:
                    break
            else:
                return False
        return True

    def _set_bidirectional_block(self, u: int, v: int, block: bool) -> None:
        for a, b in ((u, v), (v, u)):
            if self.G.has_edge(a, b):
                for key in self.G[a][b]:
                    if block:
                        self.state.block_edge(a, b, key)
                        if self._dstar_planner:
                            self._dstar_planner.notify_edge_change(a, b, key, blocked=True)
                    else:
                        self.state.unblock_edge(a, b, key)
                        if self._dstar_planner:
                            self._dstar_planner.notify_edge_change(a, b, key, blocked=False)

    def set_pickup(self, lat: float, lon: float) -> dict[str, Any]:
        with self.lock:
            self.pickup = self._nearest_node(lat, lon)
            self.truck_node = self.depot
            self.prev_node = self.depot
            self.seg_progress = 0.0
            self.has_package = False
            self.delivered = False
            self.replans = 0
            self._dstar_planner = None
            self.events_log.insert(0, f"t={self.tick}: Recogida fijada en nodo {self.pickup}.")
            self.events_log = self.events_log[:10]
            self._recompute_route(count_replan=False)
            return {"ok": True, "message": f"Recogida asignada (nodo {self.pickup})."}

    def set_dropoff(self, lat: float, lon: float) -> dict[str, Any]:
        with self.lock:
            self.dropoff = self._nearest_node(lat, lon)
            self.delivered = False
            self._dstar_planner = None
            if self.has_package:
                self._recompute_route(count_replan=True)
            else:
                self.truck_node = self.depot
                self.prev_node = self.depot
                self.seg_progress = 0.0
                self._recompute_route(count_replan=False)
            self.events_log.insert(0, f"t={self.tick}: Entrega fijada en nodo {self.dropoff}.")
            self.events_log = self.events_log[:10]
            return {"ok": True, "message": f"Entrega asignada (nodo {self.dropoff})."}

    def toggle_block_near(self, lat: float, lon: float) -> dict[str, Any]:
        with self.lock:
            best_edge, best_dist = None, math.inf
            for e in self.edges_meta:
                elat, elon = e["mid"]
                d = haversine_m(lat, lon, elat, elon)
                if d < best_dist:
                    best_dist, best_edge = d, e
            if best_edge is None or best_dist > 220.0:
                return {"ok": False, "message": "Acércate más a una calle para bloquearla."}

            u, v = best_edge["u"], best_edge["v"]
            pair = tuple(sorted((u, v)))
            street = best_edge["name"] or f"{u}↔{v}"
            if pair in self.manual_blocked_pairs:
                self.manual_blocked_pairs.remove(pair)
                self._set_bidirectional_block(u, v, False)
                msg = f"Reabierta: {street}"
            else:
                self.manual_blocked_pairs.add(pair)
                self._set_bidirectional_block(u, v, True)
                msg = f"Bloqueada (ambos sentidos): {street}"

            self.events_log.insert(0, f"t={self.tick}: {msg}")
            self.events_log = self.events_log[:10]
            if not self._path_valid():
                self._recompute_route(count_replan=True)
            return {"ok": True, "message": msg}

    @staticmethod
    def _sample_polyline(pts: list[tuple[float, float]], cum_dist: list[float], dist: float) -> tuple[float, float, float]:
        if len(pts) == 1:
            return pts[0][0], pts[0][1], 0.0
        clamped = max(0.0, min(dist, cum_dist[-1]))
        for i in range(1, len(cum_dist)):
            if cum_dist[i] >= clamped:
                d0, d1 = cum_dist[i - 1], cum_dist[i]
                t = (clamped - d0) / max(1e-6, d1 - d0)
                x0, y0 = pts[i - 1]
                x1, y1 = pts[i]
                return x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, math.atan2(y1 - y0, x1 - x0)
        x0, y0 = pts[-2]
        x1, y1 = pts[-1]
        return x1, y1, math.atan2(y1 - y0, x1 - x0)

    def _sync_congestion_queues(self) -> None:
        congested_indices = [
            idx
            for idx, e in enumerate(self.edges_meta)
            if (e["u"], e["v"], e["key"]) in self.state.congestion_multiplier
            and (e["u"], e["v"], e["key"]) not in self.state.blocked_edges
        ]
        existing_queue = [c for c in self.bg_cars if c.get("queue")]
        desired = min(36, len(congested_indices) * 4)
        if len(existing_queue) < desired and congested_indices:
            for k in range(desired - len(existing_queue)):
                e_idx = congested_indices[k % len(congested_indices)]
                e = self.edges_meta[e_idx]
                self.bg_cars.append(
                    {
                        "id": 10_000 + self.tick * 100 + k,
                        "edge_idx": e_idx,
                        "dist": ((k % 4) / 4.0) * e["total_len"],
                        "speed_mps": 2.0,
                        "color": "#f97316",
                        "queue": True,
                    }
                )
        elif len(existing_queue) > desired:
            remove_n = len(existing_queue) - desired
            kept, removed = [], 0
            for c in self.bg_cars:
                if c.get("queue") and removed < remove_n:
                    removed += 1
                    continue
                kept.append(c)
            self.bg_cars = kept

    def step_simulation(self) -> None:
        with self.lock:
            if self.paused:
                return
            self.tick += 1
            dt = 0.22 * self.speed

            events = self.scheduler.step(
                tick=self.tick,
                G=self.G,
                state=self.state,
                auto_traffic=self.auto_traffic,
                auto_blocks=self.auto_blocks,
            )
            for ev in events:
                self.events_log.insert(0, ev)
            self.events_log = self.events_log[:10]

            if events:
                self._sync_congestion_queues()
                if not self._path_valid():
                    self._recompute_route(count_replan=True)

            for car in self.bg_cars:
                e = self.edges_meta[car["edge_idx"]]
                edge_key = (e["u"], e["v"], e["key"])
                if edge_key in self.state.blocked_edges:
                    continue
                factor = self.state.congestion_multiplier.get(edge_key, 1.0)
                car["dist"] += (car["speed_mps"] / (1.0 + 0.65 * max(0.0, factor - 1.0))) * dt
                if car["dist"] >= e["total_len"]:
                    car["dist"] = 0.0
                    open_nxt = [
                        i
                        for i in self.outgoing_edges.get(e["v"], [])
                        if (self.edges_meta[i]["u"], self.edges_meta[i]["v"], self.edges_meta[i]["key"])
                        not in self.state.blocked_edges
                    ]
                    if open_nxt:
                        car["edge_idx"] = open_nxt[self.tick % len(open_nxt)]

            if not self.delivered:
                if not self.active_path or not self._path_valid():
                    self._recompute_route(count_replan=True)
                if self.path_idx < len(self.active_path) - 1:
                    self.seg_progress += 0.30 * self.speed
                    if self.seg_progress >= 1.0:
                        self.seg_progress = 0.0
                        self.prev_node = self.truck_node
                        self.path_idx += 1
                        self.truck_node = self.active_path[self.path_idx]
                else:
                    if not self.has_package and self.truck_node == self.pickup:
                        self.has_package = True
                        self.events_log.insert(0, f"t={self.tick}: Paquete recogido → rumbo a entrega.")
                        self.events_log = self.events_log[:10]
                        self._recompute_route(count_replan=False)
                    elif self.has_package and self.truck_node == self.dropoff:
                        self.delivered = True
                        self.events_log.insert(0, f"t={self.tick}: ¡Entrega completada!")
                        self.events_log = self.events_log[:10]

    def reset_events(self) -> None:
        with self.lock:
            self.scheduler.reset(self.state)
            for u, v in list(self.manual_blocked_pairs):
                self._set_bidirectional_block(u, v, False)
            self.manual_blocked_pairs.clear()
            self.bg_cars = [c for c in self.bg_cars if not c.get("queue")]
            self.events_log.insert(0, f"t={self.tick}: Eventos limpiados.")
            self.events_log = self.events_log[:10]
            self._recompute_route(count_replan=True)

    def restart_from_depot(self) -> None:
        with self.lock:
            self.truck_node = self.depot
            self.prev_node = self.depot
            self.seg_progress = 0.0
            self.has_package = False
            self.delivered = False
            self.replans = 0
            self._dstar_planner = None
            self.events_log.insert(0, f"t={self.tick}: Camión reiniciado en el depósito.")
            self.events_log = self.events_log[:10]
            self._recompute_route(count_replan=False)

    def static_map(self) -> dict[str, Any]:
        with self.lock:
            return {
                "bounds": self.bounds,
                "buildings": self.buildings_xy,
                "edges": [{"pts": e["pts"], "lanes": e["lanes"]} for e in self.edges_meta],
                "proj": {"lat0": self.lat0, "lon0": self.lon0, "cos_lat0": self.cos_lat0},
            }

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            blocked_indices, blocked_points = [], []
            for idx, e in enumerate(self.edges_meta):
                if (e["u"], e["v"], e["key"]) in self.state.blocked_edges:
                    blocked_indices.append(idx)
                    pts = e["pts"]
                    blocked_points.append(list(pts[len(pts) // 2]))

            if len(self.active_path) > 1 and self.path_idx < len(self.active_path) - 1:
                u, v = self.active_path[self.path_idx], self.active_path[self.path_idx + 1]
                e_idx = self.edge_lookup.get((u, v))
                if e_idx is not None:
                    e = self.edges_meta[e_idx]
                    tx, ty, heading = self._sample_polyline(e["pts"], e["cum_dist"], self.seg_progress * e["total_len"])
                else:
                    ux, uy = self.node_xy[u]
                    vx, vy = self.node_xy[v]
                    tx = ux + (vx - ux) * self.seg_progress
                    ty = uy + (vy - uy) * self.seg_progress
                    heading = math.atan2(vy - uy, vx - ux)
            else:
                tx, ty = self.node_xy[self.truck_node]
                heading = 0.0

            route_pts = [list(self.node_xy[n]) for n in self.active_path[self.path_idx :]]
            if route_pts:
                route_pts[0] = [tx, ty]

            cars_out = []
            for car in self.bg_cars:
                e = self.edges_meta[car["edge_idx"]]
                x, y, ang = self._sample_polyline(e["pts"], e["cum_dist"], car["dist"])
                cars_out.append({"x": x, "y": y, "ang": ang, "color": car["color"], "queue": bool(car.get("queue"))})

            summary_list = sorted(self.audit_summary.values(), key=lambda x: x["total_ms"], reverse=True)
            slowest_model = summary_list[0]["algorithm"] if summary_list else None
            fastest_model = min(summary_list, key=lambda x: x["avg_ms"])["algorithm"] if summary_list else None

            fase = "ENTREGADO" if self.delivered else ("LLEVANDO PAQUETE" if self.has_package else "A RECOGER")
            return {
                "tick": self.tick,
                "fase": fase,
                "algorithm": self.algorithm,
                "paused": self.paused,
                "auto_traffic": self.auto_traffic,
                "auto_blocks": self.auto_blocks,
                "speed": self.speed,
                "has_package": self.has_package,
                "delivered": self.delivered,
                "replans": self.replans,
                "replan_ms": round(self.last_replan_ms, 2),
                "nodes_expanded": self.last_nodes_expanded,
                "cost_s": round(self.last_cost_s, 1) if self.last_cost_s >= 0 else None,
                "depot": list(self.node_xy[self.depot]),
                "pickup": list(self.node_xy[self.pickup]),
                "dropoff": list(self.node_xy[self.dropoff]),
                "truck": {"x": tx, "y": ty, "ang": heading},
                "route": route_pts,
                "blocked_indices": blocked_indices,
                "blocked_points": blocked_points,
                "cars": cars_out,
                "events": self.events_log[:6],
                "audit_summary": summary_list,
                "audit_runs": self.audit_runs[:30],
                "slowest_model": slowest_model,
                "fastest_model": fastest_model,
            }


HTML_PAGE = """<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8" />
  <title>RoutePulse — Simulador Urbano 2D</title>
  <style>
    * { box-sizing: border-box; font-family: Inter, Segoe UI, system-ui, sans-serif; }
    body { margin: 0; display: flex; height: 100vh; background: #0f172a; color: #e2e8f0; overflow: hidden; }
    #wrap { flex: 1; position: relative; background: #1a2433; }
    canvas { width: 100%; height: 100%; display: block; cursor: grab; }
    canvas.grabbing { cursor: grabbing; }
    aside {
      width: 345px; padding: 15px; background: #0b1220; border-left: 1px solid #1e293b;
      display: flex; flex-direction: column; gap: 10px; overflow-y: auto;
    }
    h1 { margin: 0; font-size: 18px; }
    .sub { font-size: 12px; color: #94a3b8; }
    .card { background: #131e33; border: 1px solid #243554; border-radius: 10px; padding: 10px; }
    .mode-btns { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 6px; }
    button, select, input[type=range] {
      width: 100%; border-radius: 8px; border: 1px solid #334155;
      background: #1e293b; color: #f8fafc; font-size: 12px; padding: 7px; cursor: pointer;
    }
    button.active { background: #0284c7; border-color: #38bdf8; font-weight: 600; }
    .row { display: flex; gap: 7px; }
    .checks { display: flex; gap: 12px; font-size: 12px; }
    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 7px; font-size: 12px; }
    .metric strong { display: block; font-size: 14px; color: #38bdf8; }
    .events { font-size: 11px; color: #cbd5e1; display: flex; flex-direction: column; gap: 4px; }
    .hud-hint {
      position: absolute; left: 14px; bottom: 14px; background: rgba(11,18,32,0.88);
      border: 1px solid #334155; border-radius: 8px; padding: 7px 11px; font-size: 12px; color: #cbd5e1;
      pointer-events: none;
    }
    .modal-bg {
      display: none; position: fixed; inset: 0; background: rgba(2,6,23,0.78);
      align-items: center; justify-content: center; z-index: 50;
    }
    .modal-bg.open { display: flex; }
    .modal {
      width: min(880px, 92vw); max-height: 84vh; overflow: auto; background: #0f172a;
      border: 1px solid #334155; border-radius: 14px; padding: 18px; display: flex; flex-direction: column; gap: 12px;
    }
    table { width: 100%; border-collapse: collapse; font-size: 12px; }
    th, td { padding: 7px 8px; border-bottom: 1px solid #1e293b; text-align: left; }
    th { color: #94a3b8; font-weight: 600; }
    .badge { display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 600; }
    .slow { background: rgba(239,68,68,0.2); color: #fca5a5; }
    .fast { background: rgba(34,197,94,0.2); color: #86efac; }
  </style>
</head>
<body>
  <div id="wrap">
    <canvas id="c"></canvas>
    <div class="hud-hint">Rueda: zoom · Arrastrar: mover X/Y · Clic: acción activa</div>
  </div>
  <aside>
    <div>
      <h1>RoutePulse Urban 2D</h1>
      <div class="sub">San Rafael · Auditoría de modelos en vivo</div>
    </div>

    <div class="card">
      <div class="sub" style="margin-bottom:5px;">Acción al hacer clic</div>
      <div class="mode-btns">
        <button id="mBlock" class="active">🚫 Bloquear</button>
        <button id="mPickup">📦 Recogida</button>
        <button id="mDropoff">🏁 Entrega</button>
      </div>
    </div>

    <div class="card">
      <div class="sub" style="margin-bottom:5px;">Modelo / Algoritmo</div>
      <select id="algo">
        <option>BFS</option>
        <option>DFS</option>
        <option>Dijkstra</option>
        <option>UCS</option>
        <option>GBFS (Voraz)</option>
        <option selected>A* (Haversine)</option>
        <option>Weighted A* (ε=1.5)</option>
        <option>Weighted A* (ε=2.0)</option>
        <option>D* Lite (Replan)</option>
      </select>
    </div>

    <div class="card">
      <div class="sub" style="margin-bottom:4px;">Velocidad: <span id="spVal">0.65x</span></div>
      <input id="speed" type="range" min="0.2" max="2.2" step="0.05" value="0.65" />
      <div class="checks" style="margin-top:7px;">
        <label><input type="checkbox" id="chkTraffic" checked /> Tráfico auto</label>
        <label><input type="checkbox" id="chkBlocks" checked /> Bloqueos auto</label>
      </div>
    </div>

    <div class="row">
      <button id="btnPause" class="active">Pausar</button>
      <button id="btnRestart">Depósito</button>
      <button id="btnClear">Limpiar</button>
    </div>
    <button id="btnAudit" class="active">📊 Auditoría de modelos</button>

    <div class="card grid">
      <div class="metric"><span class="sub">Fase</span><strong id="mFase">-</strong></div>
      <div class="metric"><span class="sub">Tick</span><strong id="mTick">0</strong></div>
      <div class="metric"><span class="sub">Costo tramo</span><strong id="mCost">-</strong></div>
      <div class="metric"><span class="sub">Replanif.</span><strong id="mReplan">0</strong></div>
      <div class="metric"><span class="sub">Expandidos</span><strong id="mExp">0</strong></div>
      <div class="metric"><span class="sub">Latencia</span><strong id="mLat">0 ms</strong></div>
    </div>

    <div class="card">
      <div class="sub" style="margin-bottom:5px;">Bitácora</div>
      <div id="events" class="events"></div>
    </div>
    <div id="toast" class="sub"></div>
  </aside>

  <div id="auditModal" class="modal-bg">
    <div class="modal">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <div>
          <h2 style="margin:0;font-size:17px;">Auditoría de Modelos de Búsqueda</h2>
          <div id="auditBadges" class="sub" style="margin-top:3px;"></div>
        </div>
        <div class="row" style="width:auto;">
          <button id="btnBench" class="active">⚡ Comparar todos ahora</button>
          <a href="/api/audit/export" download="auditoria_routepulse.json" style="text-decoration:none;">
            <button type="button">⬇ Exportar JSON</button>
          </a>
          <button id="btnCloseAudit">✕</button>
        </div>
      </div>
      <table>
        <thead>
          <tr>
            <th>Modelo</th><th>Corridas</th><th>Tiempo total (ms)</th>
            <th>Promedio (ms)</th><th>Máximo (ms)</th><th>Nodos exp.</th><th>Último costo</th>
          </tr>
        </thead>
        <tbody id="auditBody"></tbody>
      </table>
      <div class="sub">Últimas ejecuciones registradas</div>
      <table>
        <thead>
          <tr><th>Tick</th><th>Tipo</th><th>Modelo</th><th>Costo (s)</th><th>Expandidos</th><th>Latencia (ms)</th></tr>
        </thead>
        <tbody id="runsBody"></tbody>
      </table>
    </div>
  </div>

  <script>
    const canvas = document.getElementById('c');
    const ctx = canvas.getContext('2d');
    let mode = 'block';
    let mapData = null;
    let state = null;
    let prevTruck = null, targetTruck = null, lastSnapTime = performance.now();
    let cam = { x: 0, y: 0, scale: 0.72, initialized: false };
    let dragging = false, dragStart = { x: 0, y: 0 }, downPos = { x: 0, y: 0 }, moved = false;

    function resize() {
      const rect = canvas.getBoundingClientRect();
      canvas.width = rect.width * devicePixelRatio;
      canvas.height = rect.height * devicePixelRatio;
      ctx.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0);
    }
    window.addEventListener('resize', resize);
    resize();

    function clampCam() {
      if (!mapData || !mapData.bounds) return;
      cam.x = Math.max(mapData.bounds.minX, Math.min(mapData.bounds.maxX, cam.x));
      cam.y = Math.max(mapData.bounds.minY, Math.min(mapData.bounds.maxY, cam.y));
    }
    function screenToWorld(sx, sy) {
      const w = canvas.clientWidth, h = canvas.clientHeight;
      return { x: (sx - w / 2) / cam.scale + cam.x, y: (sy - h / 2) / cam.scale + cam.y };
    }
    function worldToLatLon(wx, wy, proj) {
      const r = 6371000.0;
      return { lon: proj.lon0 + (wx / (r * proj.cos_lat0)) * (180 / Math.PI), lat: proj.lat0 - (wy / r) * (180 / Math.PI) };
    }

    canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const sx = e.clientX - rect.left, sy = e.clientY - rect.top;
      const before = screenToWorld(sx, sy);
      cam.scale = Math.max(0.42, Math.min(2.8, cam.scale * (e.deltaY < 0 ? 1.15 : 0.87)));
      const after = screenToWorld(sx, sy);
      cam.x += before.x - after.x;
      cam.y += before.y - after.y;
      clampCam();
    }, { passive: false });

    canvas.addEventListener('contextmenu', e => e.preventDefault());
    canvas.addEventListener('mousedown', (e) => {
      const rect = canvas.getBoundingClientRect();
      downPos = { x: e.clientX - rect.left, y: e.clientY - rect.top };
      dragStart = { x: e.clientX, y: e.clientY };
      dragging = true; moved = false;
      canvas.classList.add('grabbing');
    });
    window.addEventListener('mousemove', (e) => {
      if (!dragging) return;
      const dx = e.clientX - dragStart.x, dy = e.clientY - dragStart.y;
      if (Math.hypot(dx, dy) > 4) moved = true;
      cam.x -= dx / cam.scale; cam.y -= dy / cam.scale;
      clampCam();
      dragStart = { x: e.clientX, y: e.clientY };
    });
    window.addEventListener('mouseup', async (e) => {
      if (!dragging) return;
      dragging = false; canvas.classList.remove('grabbing');
      if (moved || !mapData || e.button !== 0) return;
      const rect = canvas.getBoundingClientRect();
      const w = screenToWorld(e.clientX - rect.left, e.clientY - rect.top);
      const ll = worldToLatLon(w.x, w.y, mapData.proj);
      const endpoint = mode === 'pickup' ? '/api/pickup' : (mode === 'dropoff' ? '/api/dropoff' : '/api/block');
      const r = await fetch(endpoint, { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(ll) });
      const data = await r.json();
      document.getElementById('toast').textContent = data.message || '';
      fetchState();
    });

    function setMode(m, id) {
      mode = m;
      ['mBlock', 'mPickup', 'mDropoff'].forEach(k => document.getElementById(k).classList.remove('active'));
      document.getElementById(id).classList.add('active');
    }
    document.getElementById('mBlock').onclick = () => setMode('block', 'mBlock');
    document.getElementById('mPickup').onclick = () => setMode('pickup', 'mPickup');
    document.getElementById('mDropoff').onclick = () => setMode('dropoff', 'mDropoff');

    document.getElementById('algo').onchange = async (e) => {
      await fetch('/api/algo', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({algorithm: e.target.value}) });
      fetchState();
    };
    document.getElementById('speed').oninput = async (e) => {
      const val = parseFloat(e.target.value);
      document.getElementById('spVal').textContent = `${val.toFixed(2)}x`;
      await fetch('/api/config', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({speed: val}) });
    };
    async function syncConfig(extra = {}) {
      await fetch('/api/config', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ auto_traffic: document.getElementById('chkTraffic').checked, auto_blocks: document.getElementById('chkBlocks').checked, ...extra })
      });
    }
    document.getElementById('chkTraffic').onchange = () => syncConfig();
    document.getElementById('chkBlocks').onchange = () => syncConfig();
    let paused = false;
    document.getElementById('btnPause').onclick = async () => {
      paused = !paused;
      document.getElementById('btnPause').textContent = paused ? 'Reanudar' : 'Pausar';
      await syncConfig({paused});
    };
    document.getElementById('btnRestart').onclick = async () => { await fetch('/api/restart', {method: 'POST'}); fetchState(); };
    document.getElementById('btnClear').onclick = async () => { await fetch('/api/reset', {method: 'POST'}); fetchState(); };

    const modal = document.getElementById('auditModal');
    document.getElementById('btnAudit').onclick = () => { modal.classList.add('open'); renderAudit(); };
    document.getElementById('btnCloseAudit').onclick = () => modal.classList.remove('open');
    document.getElementById('btnBench').onclick = async () => {
      await fetch('/api/benchmark', {method: 'POST'});
      await fetchState();
      renderAudit();
    };

    function renderAudit() {
      if (!state) return;
      document.getElementById('auditBadges').innerHTML =
        `Más lento (acumulado): <span class="badge slow">${state.slowest_model || '-'}</span> · ` +
        `Más rápido (promedio): <span class="badge fast">${state.fastest_model || '-'}</span>`;
      document.getElementById('auditBody').innerHTML = (state.audit_summary || []).map(r => `
        <tr>
          <td><b>${r.algorithm}</b></td><td>${r.runs}</td><td>${r.total_ms}</td>
          <td>${r.avg_ms}</td><td>${r.max_ms}</td><td>${r.total_exp}</td>
          <td>${r.last_cost_s !== null ? r.last_cost_s + ' s' : '—'}</td>
        </tr>`).join('');
      document.getElementById('runsBody').innerHTML = (state.audit_runs || []).slice(0, 15).map(r => `
        <tr>
          <td>${r.tick}</td><td>${r.kind}</td><td>${r.algorithm}</td>
          <td>${r.cost_s !== null ? r.cost_s : '—'}</td><td>${r.nodes_expanded}</td><td>${r.elapsed_ms}</td>
        </tr>`).join('');
    }

    function drawCar(x, y, ang, color, isQueue) {
      ctx.save(); ctx.translate(x, y); ctx.rotate(ang);
      ctx.fillStyle = color; ctx.strokeStyle = '#0f172a'; ctx.lineWidth = 1.1;
      ctx.beginPath(); ctx.roundRect(-6.5, -3.5, 13, 7, 2); ctx.fill(); ctx.stroke();
      if (isQueue) { ctx.fillStyle = '#ef4444'; ctx.fillRect(-7.5, -2.5, 2, 5); }
      ctx.restore();
    }
    function drawTruck(x, y, ang, hasPkg) {
      ctx.save(); ctx.translate(x, y); ctx.rotate(ang);
      ctx.fillStyle = 'rgba(0,0,0,0.4)'; ctx.beginPath(); ctx.roundRect(-13, -6, 28, 15, 3); ctx.fill();
      ctx.fillStyle = hasPkg ? '#f59e0b' : '#38bdf8'; ctx.strokeStyle = '#0f172a'; ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.roundRect(-14, -7.5, 19, 15, 2.5); ctx.fill(); ctx.stroke();
      ctx.fillStyle = '#f8fafc'; ctx.beginPath(); ctx.roundRect(5, -6.5, 9, 13, 2); ctx.fill(); ctx.stroke();
      ctx.restore();
    }
    function drawPin(x, y, color, label) {
      ctx.save(); ctx.fillStyle = color; ctx.strokeStyle = '#0f172a'; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(x, y, 8, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      ctx.font = 'bold 12px Inter, sans-serif'; ctx.fillStyle = '#f8fafc'; ctx.fillText(label, x + 11, y + 4);
      ctx.restore();
    }

    function render(now) {
      const w = canvas.clientWidth, h = canvas.clientHeight;
      ctx.fillStyle = '#1b2636'; ctx.fillRect(0, 0, w, h);

      if (mapData && state) {
        if (!cam.initialized && state.depot) { cam.x = state.depot[0]; cam.y = state.depot[1]; cam.initialized = true; }
        ctx.save(); ctx.translate(w / 2, h / 2); ctx.scale(cam.scale, cam.scale); ctx.translate(-cam.x, -cam.y);

        for (const poly of mapData.buildings || []) {
          ctx.beginPath();
          poly.forEach((p, i) => i === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1]));
          ctx.closePath(); ctx.fillStyle = '#273549'; ctx.strokeStyle = '#3b4e68'; ctx.lineWidth = 0.8;
          ctx.fill(); ctx.stroke();
        }

        const blockedSet = new Set(state.blocked_indices || []);
        for (let i = 0; i < mapData.edges.length; i++) {
          const e = mapData.edges[i];
          ctx.beginPath();
          e.pts.forEach((p, idx) => idx === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1]));
          ctx.strokeStyle = '#0d131d'; ctx.lineWidth = e.lanes > 1 ? 11 : 7.5; ctx.lineCap = 'round'; ctx.stroke();
          ctx.strokeStyle = blockedSet.has(i) ? '#991b1b' : (e.lanes > 1 ? '#526075' : '#3d4a5c');
          ctx.lineWidth = e.lanes > 1 ? 7 : 4.5; ctx.stroke();
        }

        for (const bp of state.blocked_points || []) {
          ctx.fillStyle = '#ef4444'; ctx.strokeStyle = '#fef2f2'; ctx.lineWidth = 1.6;
          ctx.beginPath(); ctx.arc(bp[0], bp[1], 6.5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        }

        if (state.route && state.route.length > 1) {
          ctx.beginPath();
          state.route.forEach((p, idx) => idx === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1]));
          ctx.strokeStyle = state.has_package ? '#2dd4bf' : '#38bdf8'; ctx.lineWidth = 5.5; ctx.lineCap = 'round'; ctx.stroke();
        }

        for (const car of state.cars || []) drawCar(car.x, car.y, car.ang, car.color, car.queue);
        if (state.depot) drawPin(state.depot[0], state.depot[1], '#6366f1', 'Depósito');
        if (state.pickup && !state.has_package) drawPin(state.pickup[0], state.pickup[1], '#facc15', 'Recogida');
        if (state.dropoff) drawPin(state.dropoff[0], state.dropoff[1], '#22c55e', 'Entrega');

        if (targetTruck) {
          const alpha = paused ? 1 : Math.min(1, (now - lastSnapTime) / 220);
          const x = prevTruck ? prevTruck.x + (targetTruck.x - prevTruck.x) * alpha : targetTruck.x;
          const y = prevTruck ? prevTruck.y + (targetTruck.y - prevTruck.y) * alpha : targetTruck.y;
          drawTruck(x, y, targetTruck.ang, state.has_package);
        }
        ctx.restore();
      }
      requestAnimationFrame(render);
    }

    async function initMap() { mapData = await (await fetch('/api/map')).json(); }
    async function fetchState() {
      const nextState = await (await fetch('/api/state')).json();
      if (targetTruck) prevTruck = { ...targetTruck };
      targetTruck = nextState.truck;
      lastSnapTime = performance.now();
      state = nextState;

      document.getElementById('algo').value = state.algorithm;
      document.getElementById('mFase').textContent = state.fase;
      document.getElementById('mTick').textContent = state.tick;
      document.getElementById('mCost').textContent = state.cost_s !== null ? `${state.cost_s} s` : 'Sin ruta';
      document.getElementById('mReplan').textContent = state.replans;
      document.getElementById('mExp').textContent = state.nodes_expanded;
      document.getElementById('mLat').textContent = `${state.replan_ms} ms`;
      document.getElementById('events').innerHTML = (state.events || []).map(ev => `<div>• ${ev}</div>`).join('');
      if (modal.classList.contains('open')) renderAudit();
    }

    initMap().then(fetchState);
    setInterval(fetchState, 220);
    requestAnimationFrame(render);
  </script>
</body>
</html>
"""


def create_app() -> FastAPI:
    sim = RoutePulseState()
    stop_event = threading.Event()

    def loop() -> None:
        while not stop_event.is_set():
            sim.step_simulation()
            time.sleep(0.22)

    threading.Thread(target=loop, daemon=True).start()
    app = FastAPI(title="RoutePulse Urban 2D")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return HTML_PAGE

    @app.get("/api/map")
    def get_map() -> dict[str, Any]:
        return sim.static_map()

    @app.get("/api/state")
    def get_state() -> dict[str, Any]:
        return sim.snapshot()

    @app.post("/api/benchmark")
    def benchmark() -> dict[str, Any]:
        return sim.benchmark_all_models()

    @app.get("/api/audit/export")
    def export_audit() -> JSONResponse:
        with sim.lock:
            payload = {"summary": list(sim.audit_summary.values()), "runs": sim.audit_runs}
        return JSONResponse(payload)

    @app.post("/api/block")
    def block_edge(req: CoordRequest) -> dict[str, Any]:
        return sim.toggle_block_near(req.lat, req.lon)

    @app.post("/api/pickup")
    def set_pickup(req: CoordRequest) -> dict[str, Any]:
        return sim.set_pickup(req.lat, req.lon)

    @app.post("/api/dropoff")
    def set_dropoff(req: CoordRequest) -> dict[str, Any]:
        return sim.set_dropoff(req.lat, req.lon)

    @app.post("/api/algo")
    def set_algo(req: AlgoRequest) -> dict[str, Any]:
        with sim.lock:
            sim.algorithm = req.algorithm
            sim._recompute_route(count_replan=True)
        return {"ok": True}

    @app.post("/api/config")
    def config(req: ConfigRequest) -> dict[str, Any]:
        with sim.lock:
            if req.paused is not None:
                sim.paused = req.paused
            if req.auto_traffic is not None:
                sim.auto_traffic = req.auto_traffic
            if req.auto_blocks is not None:
                sim.auto_blocks = req.auto_blocks
            if req.speed is not None:
                sim.speed = max(0.1, min(3.0, float(req.speed)))
        return {"ok": True}

    @app.post("/api/reset")
    def reset() -> dict[str, Any]:
        sim.reset_events()
        return {"ok": True}

    @app.post("/api/restart")
    def restart() -> dict[str, Any]:
        sim.restart_from_depot()
        return {"ok": True}

    return app


app = create_app()


def main() -> None:
    uvicorn.run("src.ui.web_app:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()