from dataclasses import dataclass
import heapq
import math
import time
import networkx as nx

from src.algorithms.search import SearchResult, _path_cost, astar_search
from src.core.graph import DynamicTrafficState, edge_travel_time


@dataclass
class IncrementalRoutePlanner:
    G: nx.MultiDiGraph
    start: int
    goal: int
    state: DynamicTrafficState
    _rhs: dict[int, float]
    _g: dict[int, float]
    _km: float = 0.0
    _last_path: list[int] | None = None

    @classmethod
    def create(
        cls,
        G: nx.MultiDiGraph,
        start: int,
        goal: int,
        state: DynamicTrafficState,
    ) -> "IncrementalRoutePlanner":
        planner = cls(
            G=G,
            start=start,
            goal=goal,
            state=state,
            _rhs={n: math.inf for n in G.nodes()},
            _g={n: math.inf for n in G.nodes()},
        )
        planner.compute_initial_route()
        return planner

    def _edge_cost(self, u: int, v: int) -> float:
        best = math.inf
        for key in self.G[u][v]:
            w = edge_travel_time(self.G, u, v, key, self.state)
            if w < best:
                best = w
        return best

    def compute_initial_route(self) -> SearchResult:
        res = astar_search(self.G, self.start, self.goal, mode="astar_haversine", state=self.state)
        self._last_path = res.path
        cost = 0.0
        self._g[self.start] = 0.0
        self._rhs[self.start] = 0.0
        for u, v in zip(res.path[:-1], res.path[1:]):
            cost += self._edge_cost(u, v)
            self._g[v] = cost
            self._rhs[v] = cost
        return SearchResult("D* Lite (init)", res.path, res.cost_s, res.nodes_expanded, res.elapsed_ms)

    def notify_edge_change(self, u: int, v: int, key: int = 0, blocked: bool = True, factor: float = 1.0) -> None:
        if blocked:
            self.state.block_edge(u, v, key)
        else:
            self.state.unblock_edge(u, v, key)
            if factor > 1.0:
                self.state.set_congestion(u, v, key, factor)
        self._km += 1.0

    def replan(self, current_node: int | None = None) -> SearchResult:
        if current_node is not None:
            self.start = current_node
        t0 = time.perf_counter()

        affected: set[int] = set()
        if self._last_path:
            for u, v in zip(self._last_path[:-1], self._last_path[1:]):
                if math.isinf(self._edge_cost(u, v)):
                    affected.add(v)

        pq: list[tuple[float, int]] = []
        rhs_local = dict(self._rhs)
        parent: dict[int, int] = {}

        for node in affected:
            rhs_local[node] = math.inf
            for _, nbr, _ in self.G.out_edges(node, keys=True):
                w = self._edge_cost(node, nbr)
                if not math.isinf(w):
                    cand = self._g.get(node, math.inf) + w
                    if cand < rhs_local.get(nbr, math.inf):
                        rhs_local[nbr] = cand
                        parent[nbr] = node
                        heapq.heappush(pq, (cand, nbr))

        expanded = 0
        reached_goal = False
        visited: set[int] = set()
        while pq and expanded < 250:
            _, curr = heapq.heappop(pq)
            if curr in visited:
                continue
            visited.add(curr)
            expanded += 1
            if curr == self.goal:
                reached_goal = True
                break
            for _, nbr, _ in self.G.out_edges(curr, keys=True):
                w = self._edge_cost(curr, nbr)
                if math.isinf(w):
                    continue
                cand = rhs_local.get(curr, math.inf) + w
                if cand < rhs_local.get(nbr, math.inf):
                    rhs_local[nbr] = cand
                    parent[nbr] = curr
                    heapq.heappush(pq, (cand, nbr))

        if reached_goal:
            path = [self.goal]
            curr = self.goal
            guard = 0
            while curr != self.start and curr in parent and guard < len(self.G):
                curr = parent[curr]
                path.append(curr)
                guard += 1
            if path[-1] == self.start:
                path.reverse()
                self._rhs.update(rhs_local)
                self._g.update(rhs_local)
                self._last_path = path
                cost = _path_cost(self.G, path, self.state)
                return SearchResult("D* Lite (replan)", path, cost, expanded, (time.perf_counter() - t0) * 1000)

        fallback = astar_search(self.G, self.start, self.goal, mode="astar_haversine", state=self.state)
        self._last_path = fallback.path
        return SearchResult(
            "D* Lite (fallback A*)",
            fallback.path,
            fallback.cost_s,
            expanded + fallback.nodes_expanded,
            (time.perf_counter() - t0) * 1000,
        )