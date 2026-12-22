from src.algorithms.search import astar_search, bfs, dfs
from src.core.graph import DynamicTrafficState
from src.core.osm_loader import load_quito_graph
from src.telemetry.tb_logger import TensorBoardScalarLogger


def main() -> None:
    G = load_quito_graph()
    nodes = list(G.nodes())
    start, goal = nodes[0], nodes[-1]
    state = DynamicTrafficState()

    results = [
        bfs(G, start, goal, state),
        dfs(G, start, goal, state),
        astar_search(G, start, goal, mode="ucs", state=state),
        astar_search(G, start, goal, mode="astar_haversine", state=state),
        astar_search(G, start, goal, mode="weighted_astar", epsilon=1.5, state=state),
    ]

    logger = TensorBoardScalarLogger("runs/smoke_1")
    for idx, r in enumerate(results):
        print(
            f"{r.algorithm:22s} | nodos={len(r.path):3d} | "
            f"costo={r.cost_s:8.2f}s | exp={r.nodes_expanded:5d} | {r.elapsed_ms:.2f} ms"
        )
        slug = r.algorithm.lower().replace(" ", "_").replace("*", "star")
        logger.log_scalar(f"{slug}/cost_s", r.cost_s, step=idx)
        logger.log_scalar(f"{slug}/nodes_expanded", r.nodes_expanded, step=idx)
        logger.log_scalar(f"{slug}/elapsed_ms", r.elapsed_ms, step=idx)
    logger.close()


if __name__ == "__main__":
    main()