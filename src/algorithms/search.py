from collections import deque
from dataclasses import dataclass
import heapq
import math
import time
import networkx as nx

from src.core.graph import DynamicTrafficState, edge_travel_time, haversine_m, max_speed_mps


@dataclass
class SearchResult:
    algorithm: str
    path: list[int]
    cost_s: float
    nodes_expanded: int
    elapsed_ms: float


def _reconstruct_path(parent: dict[int, int], start: int, goal: int) -> list[int]:
    if goal not in parent and start != goal:
        return []
    path = [goal]
    curr = goal
    while curr != start:
        curr = parent[curr]
        path.append(curr)
    path.reverse()
    return path


def _path_cost(G: nx.MultiDiGraph, path: list[int], state: DynamicTrafficState | None) -> float:
    if len(path) < 2:
        return 0.0 if len(path) == 1 else math.inf
    total = 0.0
    for u, v in zip(path[:-1], path[1:]):
        best = math.inf
        for key in G[u][v]:
            w = edge_travel_time(G, u, v, key, state)
            if w < best:
                best = w
        if math.isinf(best):
            return math.inf
        total += best
    return total


def bfs(G: nx.MultiDiGraph, start: int, goal: int, state: DynamicTrafficState | None = None) -> SearchResult:
    t0 = time.perf_counter()
    queue = deque([start])
    visited = {start}
    parent: dict[int, int] = {}
    expanded = 0

    while queue:
        curr = queue.popleft()
        expanded += 1
        if curr == goal:
            break
        for _, nbr, key in G.out_edges(curr, keys=True):
            if math.isinf(edge_travel_time(G, curr, nbr, key, state)):
                continue
            if nbr not in visited:
                visited.add(nbr)
                parent[nbr] = curr
                queue.append(nbr)

    path = _reconstruct_path(parent, start, goal)
    return SearchResult("BFS", path, _path_cost(G, path, state), expanded, (time.perf_counter() - t0) * 1000)


def dfs(G: nx.MultiDiGraph, start: int, goal: int, state: DynamicTrafficState | None = None) -> SearchResult:
    t0 = time.perf_counter()
    stack = [start]
    visited = set()
    parent: dict[int, int] = {}
    expanded = 0

    while stack:
        curr = stack.pop()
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
                stack.append(nbr)

    path = _reconstruct_path(parent, start, goal)
    return SearchResult("DFS", path, _path_cost(G, path, state), expanded, (time.perf_counter() - t0) * 1000)


def astar_search(
    G: nx.MultiDiGraph,
    start: int,
    goal: int,
    mode: str = "astar_haversine",
    epsilon: float = 1.5,
    state: DynamicTrafficState | None = None,
) -> SearchResult:
    t0 = time.perf_counter()
    v_max = max_speed_mps(G)
    goal_lat = G.nodes[goal]["y"]
    goal_lon = G.nodes[goal]["x"]

    def h(node: int) -> float:
        if mode == "ucs":
            return 0.0
        n_data = G.nodes[node]
        dist = haversine_m(n_data["y"], n_data["x"], goal_lat, goal_lon)
        base_h = dist / v_max
        if mode == "weighted_astar":
            return epsilon * base_h
        return base_h

    pq: list[tuple[float, int]] = [(h(start), start)]
    g_score: dict[int, float] = {start: 0.0}
    parent: dict[int, int] = {}
    closed: set[int] = set()
    expanded = 0

    while pq:
        _, curr = heapq.heappop(pq)
        if curr in closed:
            continue
        closed.add(curr)
        expanded += 1
        if curr == goal:
            break

        for _, nbr, key in G.out_edges(curr, keys=True):
            w = edge_travel_time(G, curr, nbr, key, state)
            if math.isinf(w):
                continue
            tentative_g = g_score[curr] + w
            if tentative_g < g_score.get(nbr, math.inf):
                g_score[nbr] = tentative_g
                parent[nbr] = curr
                heapq.heappush(pq, (tentative_g + h(nbr), nbr))

    path = _reconstruct_path(parent, start, goal)
    label = {
        "ucs": "UCS",
        "astar_haversine": "A* (Haversine)",
        "weighted_astar": f"Weighted A* (eps={epsilon})",
    }.get(mode, mode)
    cost = g_score[goal] if goal in g_score and path else math.inf
    return SearchResult(label, path, cost, expanded, (time.perf_counter() - t0) * 1000)