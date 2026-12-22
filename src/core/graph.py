from dataclasses import dataclass, field
import math
import networkx as nx


@dataclass
class DynamicTrafficState:
    congestion_multiplier: dict[tuple[int, int, int], float] = field(default_factory=dict)
    blocked_edges: set[tuple[int, int, int]] = field(default_factory=set)

    def block_edge(self, u: int, v: int, key: int = 0) -> None:
        self.blocked_edges.add((u, v, key))

    def unblock_edge(self, u: int, v: int, key: int = 0) -> None:
        self.blocked_edges.discard((u, v, key))

    def set_congestion(self, u: int, v: int, key: int, factor: float) -> None:
        self.congestion_multiplier[(u, v, key)] = max(1.0, float(factor))


def edge_travel_time(
    G: nx.MultiDiGraph,
    u: int,
    v: int,
    key: int,
    state: DynamicTrafficState | None = None,
) -> float:
    if state and (u, v, key) in state.blocked_edges:
        return math.inf

    data = G.edges[u, v, key]
    base_time = float(data.get("travel_time", data.get("length", 1.0) / 10.0))
    factor = state.congestion_multiplier.get((u, v, key), 1.0) if state else 1.0
    return base_time * factor


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6_371_000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def max_speed_mps(G: nx.MultiDiGraph) -> float:
    speeds = []
    for _, _, _, data in G.edges(keys=True, data=True):
        spd = data.get("speed_kph")
        if isinstance(spd, (int, float)) and spd > 0:
            speeds.append(float(spd) / 3.6)
    return max(speeds) if speeds else 13.89