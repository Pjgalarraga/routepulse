import math
from matplotlib.animation import FuncAnimation
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, CheckButtons, RadioButtons
import networkx as nx

from src.algorithms.search import astar_search, bfs, dfs
from src.core.graph import DynamicTrafficState
from src.core.osm_loader import load_quito_graph
from src.core.traffic_events import TrafficScheduler


class RoutePulseViewer:
    def __init__(self) -> None:
        self.G = load_quito_graph()
        self.state = DynamicTrafficState()
        self.scheduler = TrafficScheduler(seed=42)

        self.nodes = list(self.G.nodes())
        self._init_mission(base_idx=0)

        self.algorithm = "A* (Haversine)"
        self.paused = False
        self.auto_traffic = True
        self.auto_blocks = True
        self.tick = 0
        self.replans = 0
        self.last_event = "Listo"
        self.manual_blocks: set[tuple[int, int, int]] = set()

        self.edges_geom = []
        for u, v, key in self.G.edges(keys=True):
            x1, y1 = self.G.nodes[u]["x"], self.G.nodes[u]["y"]
            x2, y2 = self.G.nodes[v]["x"], self.G.nodes[v]["y"]
            mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            self.edges_geom.append((u, v, key, x1, y1, x2, y2, mx, my))

        self.fig, self.ax = plt.subplots(figsize=(11.5, 7.5))
        plt.subplots_adjust(left=0.04, right=0.75, top=0.92, bottom=0.08)
        self.fig.canvas.manager.set_window_title("RoutePulse — Camión, Tráfico Dinámico y Bloqueos")

        # Controles laterales
        ax_radio = plt.axes([0.77, 0.62, 0.21, 0.27])
        self.radio = RadioButtons(
            ax_radio,
            ("BFS", "DFS", "UCS", "A* (Haversine)", "Weighted A*"),
            active=3,
        )
        self.radio.on_clicked(self._on_algo_change)

        ax_check = plt.axes([0.77, 0.48, 0.21, 0.11])
        self.checks = CheckButtons(ax_check, ("Tráfico auto", "Bloqueos auto"), (True, True))
        self.checks.on_clicked(self._on_check_change)

        ax_play = plt.axes([0.77, 0.40, 0.21, 0.06])
        self.btn_play = Button(ax_play, "Pausar / Reanudar")
        self.btn_play.on_clicked(self._on_toggle_pause)

        ax_reset = plt.axes([0.77, 0.32, 0.21, 0.06])
        self.btn_reset = Button(ax_reset, "Limpiar eventos")
        self.btn_reset.on_clicked(self._on_reset)

        ax_mission = plt.axes([0.77, 0.24, 0.21, 0.06])
        self.btn_mission = Button(ax_mission, "Nueva misión")
        self.btn_mission.on_clicked(self._on_new_mission)

        self.info_text = self.fig.text(0.77, 0.04, "", fontsize=8.8, va="bottom", family="monospace")

        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        self._compute_route(count_replan=False)
        self._draw_scene()

        self.anim = FuncAnimation(self.fig, self._on_tick, interval=260, blit=False)

    def _init_mission(self, base_idx: int) -> None:
        n = len(self.nodes)
        self.depot = self.nodes[base_idx % n]
        self.pickup = self.nodes[(base_idx + max(1, n // 4)) % n]
        self.dropoff = self.nodes[(base_idx + max(2, (3 * n) // 4)) % n]
        self.truck_node = self.depot
        self.has_package = False
        self.delivered = False
        self.path_idx = 0
        self.active_path: list[int] = []
        self.last_result = None
        self.mission_offset = base_idx

    def _current_goal(self) -> int:
        return self.dropoff if self.has_package else self.pickup

    def _run_search(self, start: int, goal: int):
        if start == goal:
            return astar_search(self.G, start, goal, mode="astar_haversine", state=self.state)
        if self.algorithm == "BFS":
            return bfs(self.G, start, goal, self.state)
        if self.algorithm == "DFS":
            return dfs(self.G, start, goal, self.state)
        if self.algorithm == "UCS":
            return astar_search(self.G, start, goal, mode="ucs", state=self.state)
        if self.algorithm == "Weighted A*":
            return astar_search(self.G, start, goal, mode="weighted_astar", epsilon=1.5, state=self.state)
        return astar_search(self.G, start, goal, mode="astar_haversine", state=self.state)

    def _compute_route(self, count_replan: bool = True) -> None:
        if self.delivered:
            self.active_path = [self.truck_node]
            return
        goal = self._current_goal()
        res = self._run_search(self.truck_node, goal)
        self.last_result = res
        self.active_path = res.path if res.path else [self.truck_node]
        self.path_idx = 0
        if count_replan:
            self.replans += 1

    def _path_still_valid(self) -> bool:
        if len(self.active_path) < 2 or self.path_idx >= len(self.active_path) - 1:
            return True
        for u, v in zip(self.active_path[self.path_idx : -1], self.active_path[self.path_idx + 1 :]):
            for key in self.G[u][v]:
                if (u, v, key) in self.state.blocked_edges:
                    return False
        return True

    def _on_algo_change(self, label: str) -> None:
        self.algorithm = label
        self._compute_route(count_replan=True)
        self._draw_scene()

    def _on_check_change(self, label: str) -> None:
        if label == "Tráfico auto":
            self.auto_traffic = not self.auto_traffic
        elif label == "Bloqueos auto":
            self.auto_blocks = not self.auto_blocks

    def _on_toggle_pause(self, _event) -> None:
        self.paused = not self.paused

    def _on_reset(self, _event) -> None:
        self.scheduler.reset(self.state)
        for edge in list(self.manual_blocks):
            self.state.unblock_edge(*edge)
        self.manual_blocks.clear()
        self.last_event = "Eventos limpiados"
        self._compute_route(count_replan=True)
        self._draw_scene()

    def _on_new_mission(self, _event) -> None:
        self._init_mission(self.mission_offset + 37)
        self.delivered = False
        self.last_event = "Nueva misión asignada"
        self._compute_route(count_replan=False)
        self._draw_scene()

    def _on_click(self, event) -> None:
        if event.inaxes != self.ax or event.xdata is None or event.ydata is None:
            return
        cx, cy = event.xdata, event.ydata
        best = None
        best_dist = math.inf
        for u, v, key, _, _, _, _, mx, my in self.edges_geom:
            d = (mx - cx) ** 2 + (my - cy) ** 2
            if d < best_dist:
                best_dist = d
                best = (u, v, key)
        if best is None:
            return

        u, v, key = best
        if (u, v, key) in self.state.blocked_edges:
            self.state.unblock_edge(u, v, key)
            self.manual_blocks.discard((u, v, key))
            self.last_event = f"Reabierta {u}->{v}"
        else:
            self.state.block_edge(u, v, key)
            self.manual_blocks.add((u, v, key))
            self.last_event = f"Bloqueo manual {u}->{v}"

        if not self._path_still_valid():
            self._compute_route(count_replan=True)
        self._draw_scene()

    def _on_tick(self, _frame) -> None:
        if self.paused:
            return

        self.tick += 1
        protected = {
            (self.depot, self.pickup, 0),
            (self.pickup, self.dropoff, 0),
        }
        events = self.scheduler.step(
            tick=self.tick,
            G=self.G,
            state=self.state,
            protected_edges=protected,
            auto_traffic=self.auto_traffic,
            auto_blocks=self.auto_blocks,
        )
        if events:
            self.last_event = events[-1]
            if not self._path_still_valid():
                self._compute_route(count_replan=True)

        if not self.delivered:
            if not self.active_path or not self._path_still_valid():
                self._compute_route(count_replan=True)

            if self.path_idx < len(self.active_path) - 1:
                self.path_idx += 1
                self.truck_node = self.active_path[self.path_idx]
            else:
                if not self.has_package and self.truck_node == self.pickup:
                    self.has_package = True
                    self.last_event = "Paquete recogido -> rumbo a entrega"
                    self._compute_route(count_replan=False)
                elif self.has_package and self.truck_node == self.dropoff:
                    self.delivered = True
                    self.last_event = "¡Pedido entregado!"

        self._draw_scene()

    def _draw_scene(self) -> None:
        self.ax.clear()

        # Red vial: gris = normal, ámbar = tráfico, rojo = bloqueada
        for u, v, key, x1, y1, x2, y2, _, _ in self.edges_geom:
            edge = (u, v, key)
            if edge in self.state.blocked_edges:
                self.ax.plot([x1, x2], [y1, y2], color="#EF4444", linewidth=2.8, zorder=3)
            elif edge in self.state.congestion_multiplier:
                self.ax.plot([x1, x2], [y1, y2], color="#F59E0B", linewidth=2.2, zorder=2)
            else:
                self.ax.plot([x1, x2], [y1, y2], color="#CBD5E1", linewidth=0.85, zorder=1)

        # Ruta activa
        if len(self.active_path) > 1:
            xs = [self.G.nodes[n]["x"] for n in self.active_path]
            ys = [self.G.nodes[n]["y"] for n in self.active_path]
            color = "#2563EB" if not self.has_package else "#0D9488"
            self.ax.plot(xs, ys, color=color, linewidth=3.0, zorder=4, label="Ruta activa")

        # Puntos clave
        px, py = self.G.nodes[self.pickup]["x"], self.G.nodes[self.pickup]["y"]
        dx, dy = self.G.nodes[self.dropoff]["x"], self.G.nodes[self.dropoff]["y"]
        tx, ty = self.G.nodes[self.truck_node]["x"], self.G.nodes[self.truck_node]["y"]

        if not self.has_package:
            self.ax.scatter(px, py, marker="s", s=130, c="#FACC15", edgecolors="#1E293B", zorder=6, label="Paquete (recogida)")
        self.ax.scatter(dx, dy, marker="*", s=180, c="#16A34A", edgecolors="#1E293B", zorder=6, label="Destino")

        # Camión (cuadrado grande/rectángulo visual + paquete encima si ya lo cargó)
        self.ax.scatter(tx, ty, marker="s", s=190, c="#1D4ED8", edgecolors="#FFFFFF", linewidths=1.4, zorder=7, label="Camión")
        if self.has_package and not self.delivered:
            self.ax.scatter(tx, ty + 0.00025, marker="s", s=70, c="#F97316", edgecolors="#1E293B", zorder=8, label="Carga")

        fase = "ENTREGADO" if self.delivered else ("LLEVANDO PAQUETE" if self.has_package else "YENDO A RECOGER")
        self.ax.set_title(f"RoutePulse 2D — {fase} (clic en calle = bloquear)", fontsize=11)
        self.ax.set_aspect("equal", adjustable="datalim")
        self.ax.axis("off")
        self.ax.legend(loc="upper left", fontsize=7.8)

        res = self.last_result
        cost_txt = f"{res.cost_s:.1f} s" if res and math.isfinite(res.cost_s) else "—"
        exp_txt = str(res.nodes_expanded) if res else "—"
        lat_txt = f"{res.elapsed_ms:.2f} ms" if res else "—"

        self.info_text.set_text(
            f"Tick: {self.tick:3d} | Estado: {'PAUSA' if self.paused else 'ACTIVO'}\n"
            f"Fase: {fase}\n"
            f"Algoritmo: {self.algorithm}\n"
            f"Costo tramo: {cost_txt}\n"
            f"Expandidos: {exp_txt}\n"
            f"Latencia: {lat_txt}\n"
            f"Replanif.: {self.replans}\n"
            f"Tráfico: {len(self.state.congestion_multiplier)} | Bloq: {len(self.state.blocked_edges)}\n"
            f"Evento: {self.last_event[:28]}"
        )
        self.fig.canvas.draw_idle()


def main() -> None:
    viewer = RoutePulseViewer()
    plt.show()
    # Evita que el objeto de animación se recolecte antes de cerrar
    _ = viewer.anim


if __name__ == "__main__":
    main()