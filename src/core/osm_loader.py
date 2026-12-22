from pathlib import Path
import json
import osmnx as ox


def load_quito_graph(
    center_lat: float = -0.3125,
    center_lon: float = -78.4545,
    dist_m: int = 1000,
    cache_path: str = "data/cache/san_rafael.graphml",
):
    path = Path(cache_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        return ox.load_graphml(path)

    G = ox.graph_from_point(
        (center_lat, center_lon),
        dist=dist_m,
        network_type="drive",
        simplify=True,
    )
    G = ox.add_edge_speeds(G)
    G = ox.add_edge_travel_times(G)
    ox.save_graphml(G, path)
    return G


def load_quito_buildings(
    center_lat: float = -0.3125,
    center_lon: float = -78.4545,
    dist_m: int = 900,
    cache_json: str = "data/cache/san_rafael_buildings.json",
) -> list[list[list[float]]]:
    """Devuelve polígonos [[lat, lon], ...] cacheados para renderizar edificios."""
    path = Path(cache_json)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))

    polys: list[list[list[float]]] = []
    try:
        gdf = ox.features_from_point((center_lat, center_lon), tags={"building": True}, dist=dist_m)
        for geom in gdf.geometry:
            if geom is None or geom.is_empty:
                continue
            geoms = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
            for g in geoms:
                coords = [[float(y), float(x)] for x, y in list(g.exterior.coords)[:-1]]
                if len(coords) >= 3:
                    polys.append(coords)
                if len(polys) >= 1800:
                    break
            if len(polys) >= 1800:
                break
    except Exception:
        polys = []

    path.write_text(json.dumps(polys), encoding="utf-8")
    return polys