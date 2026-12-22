from dataclasses import dataclass
import random
import networkx as nx

from src.core.graph import DynamicTrafficState


@dataclass
class TrafficScheduler:
    seed: int = 42
    congestion_interval_ticks: int = 12
    block_interval_ticks: int = 25
    congestion_factor_range: tuple[float, float] = (1.8, 3.5)
    max_auto_congestion: int = 12
    max_auto_blocks: int = 4

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)
        self._auto_congested: list[tuple[int, int, int]] = []
        self._auto_blocked: list[tuple[int, int, int]] = []

    def reset(self, state: DynamicTrafficState) -> None:
        for edge in self._auto_congested:
            state.congestion_multiplier.pop(edge, None)
        for edge in self._auto_blocked:
            state.blocked_edges.discard(edge)
        self._auto_congested.clear()
        self._auto_blocked.clear()
        self._rng = random.Random(self.seed)

    def step(
        self,
        tick: int,
        G: nx.MultiDiGraph,
        state: DynamicTrafficState,
        protected_edges: set[tuple[int, int, int]] | None = None,
        auto_traffic: bool = True,
        auto_blocks: bool = True,
    ) -> list[str]:
        events: list[str] = []
        protected = protected_edges or set()
        edges = [e for e in G.edges(keys=True) if e not in protected]
        if not edges:
            return events

        if auto_traffic and tick > 0 and tick % self.congestion_interval_ticks == 0:
            edge = self._rng.choice(edges)
            factor = round(self._rng.uniform(*self.congestion_factor_range), 2)
            state.set_congestion(edge[0], edge[1], edge[2], factor)
            self._auto_congested.append(edge)
            events.append(f"t={tick}: tráfico x{factor} en {edge[0]}->{edge[1]}")

            if len(self._auto_congested) > self.max_auto_congestion:
                old = self._auto_congested.pop(0)
                if old not in state.blocked_edges:
                    state.congestion_multiplier.pop(old, None)

        if auto_blocks and tick > 0 and tick % self.block_interval_ticks == 0:
            edge = self._rng.choice(edges)
            state.block_edge(edge[0], edge[1], edge[2])
            self._auto_blocked.append(edge)
            events.append(f"t={tick}: cierre vial en {edge[0]}->{edge[1]}")

            if len(self._auto_blocked) > self.max_auto_blocks:
                old = self._auto_blocked.pop(0)
                state.unblock_edge(old[0], old[1], old[2])

        return events