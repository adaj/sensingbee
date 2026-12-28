"""Geospatial projection, metric grid generation, and urban context feature extraction.

All spatial distances, grids, buffers, and urban proximity features are computed in an
automatically estimated projected metric CRS (UTM). Geometries are converted back to
EPSG:4326 solely for GeoJSON/UI output.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import CRS
from scipy.spatial import cKDTree
import shapely
from shapely.geometry import Point

logger = logging.getLogger(__name__)

_METRE_UNIT_NAMES: frozenset[str] = frozenset({"metre", "meter", "metres", "meters"})


URBAN_FEATURE_COLUMNS: tuple[str, ...] = (
    "dist_city_center_m",
    "dist_city_boundary_m",
    "urban_core_density",
    "road_arterial_proxy",
    "green_space_proxy",
    "river_valley_proxy",
)


def _fallback_utm_crs(lon: float, lat: float) -> CRS:
    """Compute a standard WGS84 UTM CRS from longitude/latitude coordinates."""
    if not (math.isfinite(lon) and math.isfinite(lat)):
        lon, lat = -1.6178, 54.9783
    lon_clamped = max(-180.0, min(180.0, float(lon)))
    lat_clamped = max(-80.0, min(84.0, float(lat)))
    zone = int(math.floor((lon_clamped + 180.0) / 6.0)) + 1
    zone = max(1, min(60, zone))
    epsg = (32600 if lat_clamped >= 0.0 else 32700) + zone
    return CRS.from_epsg(epsg)


def _is_true_metric_projected_crs(crs_obj: CRS) -> bool:
    """Return True only for genuine metre-based projected CRSs (excluding Web Mercator)."""
    if not crs_obj.is_projected:
        return False
    if crs_obj.to_epsg() == 3857:
        return False
    axes = getattr(crs_obj, "axis_info", None)
    if not axes or len(axes) < 2:
        return False
    for axis in axes[:2]:
        unit_name = str(getattr(axis, "unit_name", "")).strip().lower()
        conv = getattr(axis, "unit_conversion_factor", None)
        if unit_name not in _METRE_UNIT_NAMES:
            return False
        if conv is None or abs(float(conv) - 1.0) > 1e-6:
            return False
    return True


def ensure_metric_crs(gdf: gpd.GeoDataFrame) -> tuple[gpd.GeoDataFrame, str]:
    """Ensure a GeoDataFrame uses a true projected metric CRS (metres, non-Mercator).

    Non-metric projected CRSs (e.g., feet such as ``EPSG:2263``) and severely area-distorted
    Web Mercator (``EPSG:3857``) are automatically reprojected via WGS84 to local UTM.
    """
    if gdf.crs is None:
        working = gdf.set_crs("EPSG:4326", allow_override=True)
    else:
        working = gdf.copy()

    crs_obj = CRS.from_user_input(working.crs)
    if _is_true_metric_projected_crs(crs_obj):
        return working, crs_obj.to_string()

    wgs84 = working.to_crs("EPSG:4326")
    utm_crs: CRS | None = None
    try:
        utm_crs = wgs84.estimate_utm_crs()
    except (RuntimeError, ValueError) as exc:
        logger.debug("estimate_utm_crs() failed (%s); falling back to centroid UTM.", exc)
        utm_crs = None

    if utm_crs is None:
        if len(wgs84) > 0 and not wgs84.geometry.is_empty.all():
            minx, miny, maxx, maxy = wgs84.total_bounds
            lon_c = 0.5 * (float(minx) + float(maxx))
            lat_c = 0.5 * (float(miny) + float(maxy))
        else:
            lon_c, lat_c = -1.6178, 54.9783
        utm_crs = _fallback_utm_crs(lon_c, lat_c)

    projected = wgs84.to_crs(utm_crs)
    return projected, utm_crs.to_string()


def build_metric_grid(
    city_gdf: gpd.GeoDataFrame,
    resolution_m: float = 500.0,
    max_cells: int = 25_000,
) -> gpd.GeoDataFrame:
    """Generate a regular metric grid of point centroids covering ``city_gdf``.

    Parameters
    ----------
    city_gdf:
        GeoDataFrame containing the city boundary polygon(s).
    resolution_m:
        Grid cell spacing in meters.
    max_cells:
        Safety cap on candidate grid cells before allocating the meshgrid.

    Returns
    -------
    gpd.GeoDataFrame
        GeoDataFrame in metric CRS with columns
        ``["cell_id", "x", "y", "lon", "lat", "geometry"]``.
    """
    if not math.isfinite(float(resolution_m)) or resolution_m <= 0:
        raise ValueError(f"resolution_m must be finite and positive, got {resolution_m}.")
    if len(city_gdf) == 0:
        raise ValueError("city_gdf must contain at least one geometry.")

    city_metric, crs_metric = ensure_metric_crs(city_gdf)
    city_poly = city_metric.geometry.union_all()
    if city_poly.is_empty:
        raise ValueError("city_gdf geometry is empty.")

    minx, miny, maxx, maxy = city_poly.bounds
    step = float(resolution_m)

    nx = max(1, int(math.floor(max(maxx - minx - 0.5 * step, 0.0) / step)) + 1)
    ny = max(1, int(math.floor(max(maxy - miny - 0.5 * step, 0.0) / step)) + 1)
    est_cells = nx * ny
    if est_cells > int(max_cells):
        raise ValueError(
            f"Requested grid ({est_cells:,} cells at resolution_m={step:.1f} m) exceeds "
            f"safety limit max_cells={max_cells:,}. Increase grid_resolution_m or reduce study area."
        )

    xs = np.arange(minx + 0.5 * step, maxx, step, dtype=float)
    ys = np.arange(miny + 0.5 * step, maxy, step, dtype=float)
    if xs.size == 0:
        xs = np.array([0.5 * (minx + maxx)], dtype=float)
    if ys.size == 0:
        ys = np.array([0.5 * (miny + maxy)], dtype=float)

    grid_x, grid_y = np.meshgrid(xs, ys)
    flat_x = grid_x.ravel()
    flat_y = grid_y.ravel()

    pts = shapely.points(flat_x, flat_y)
    inside_mask = shapely.covers(city_poly, pts)

    if not np.any(inside_mask):
        rep = city_poly.representative_point()
        sel_x = np.array([float(rep.x)], dtype=float)
        sel_y = np.array([float(rep.y)], dtype=float)
        sel_pts = shapely.points(sel_x, sel_y)
    else:
        sel_x = flat_x[inside_mask]
        sel_y = flat_y[inside_mask]
        sel_pts = pts[inside_mask]

    grid_metric = gpd.GeoDataFrame(
        {
            "cell_id": np.arange(len(sel_x), dtype=int),
            "x": sel_x,
            "y": sel_y,
        },
        geometry=sel_pts,
        crs=crs_metric,
    )

    grid_wgs84 = grid_metric.to_crs("EPSG:4326")
    grid_metric["lon"] = grid_wgs84.geometry.x.to_numpy(dtype=float)
    grid_metric["lat"] = grid_wgs84.geometry.y.to_numpy(dtype=float)

    ordered = grid_metric[["cell_id", "x", "y", "lon", "lat", "geometry"]].copy()
    ordered.attrs["crs_metric"] = crs_metric
    ordered.attrs["resolution_m"] = step
    return ordered


def _kde_proxy_from_points(
    query_xy: np.ndarray,
    ref_xy: np.ndarray,
    bandwidth_m: float,
    k_max: int = 32,
) -> np.ndarray:
    """Compute a query-independent normalized Gaussian kernel density proxy in [0, 1)."""
    if len(ref_xy) == 0:
        return np.zeros(len(query_xy), dtype=float)
    tree = cKDTree(ref_xy)
    k = min(k_max, len(ref_xy))
    dists, _ = tree.query(query_xy, k=k)
    if dists.ndim == 1:
        dists = dists[:, None]
    raw = np.sum(np.exp(-0.5 * (dists / max(bandwidth_m, 1.0)) ** 2), axis=1)
    # Query-independent monotone squash so sensor and grid evaluations remain consistent
    return 1.0 - np.exp(-raw / max(0.25 * k, 1.0))


def _try_extract_osm_proxies(
    query_xy: np.ndarray,
    city_metric: gpd.GeoDataFrame,
    crs_metric: str,
    cache_dir: Path | None,
) -> dict[str, np.ndarray] | None:
    """Optionally fetch and cache OSM road/POI/green coordinates via osmnx.

    Returns ``None`` on any import, network, or parsing error so offline execution
    never fails.
    """
    try:
        city_wgs84 = city_metric.to_crs("EPSG:4326")
        city_poly_wgs84 = city_wgs84.geometry.union_all()
        bounds_key = ",".join(f"{v:.4f}" for v in city_poly_wgs84.bounds) + f"|{crs_metric}"
        cache_hash = hashlib.sha256(bounds_key.encode("utf-8")).hexdigest()[:16]
        cache_file = (
            Path(cache_dir) / f"osm_urban_{cache_hash}.json"
            if cache_dir is not None
            else None
        )

        cached_payload: dict[str, Any] | None = None
        if cache_file is not None and cache_file.exists():
            cached_payload = json.loads(cache_file.read_text(encoding="utf-8"))

        if cached_payload is None:
            import osmnx as ox  # type: ignore[import-untyped]

            graph = ox.graph_from_polygon(city_poly_wgs84, network_type="drive")
            nodes_gdf, _ = ox.graph_to_gdfs(graph)
            nodes_metric = nodes_gdf.to_crs(crs_metric)
            road_xy = np.column_stack(
                [nodes_metric.geometry.x.to_numpy(), nodes_metric.geometry.y.to_numpy()]
            )

            green_xy = np.empty((0, 2), dtype=float)
            try:
                parks = ox.features_from_polygon(
                    city_poly_wgs84,
                    tags={"leisure": ["park", "garden"], "landuse": ["grass", "forest", "meadow"]},
                )
                if len(parks) > 0:
                    parks_metric = parks.to_crs(crs_metric)
                    centroids = parks_metric.geometry.centroid
                    green_xy = np.column_stack(
                        [centroids.x.to_numpy(), centroids.y.to_numpy()]
                    )
            except Exception:
                green_xy = np.empty((0, 2), dtype=float)

            cached_payload = {
                "road_xy": road_xy.tolist(),
                "green_xy": green_xy.tolist(),
            }
            if cache_file is not None:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(json.dumps(cached_payload), encoding="utf-8")

        road_arr = np.asarray(cached_payload.get("road_xy", []), dtype=float)
        green_arr = np.asarray(cached_payload.get("green_xy", []), dtype=float)
        if road_arr.ndim != 2 or road_arr.shape[0] == 0:
            return None

        result: dict[str, np.ndarray] = {
            "road_arterial_proxy": _kde_proxy_from_points(query_xy, road_arr, bandwidth_m=450.0),
        }
        if green_arr.ndim == 2 and green_arr.shape[0] > 0:
            result["green_space_proxy"] = _kde_proxy_from_points(
                query_xy, green_arr, bandwidth_m=600.0
            )
        return result
    except Exception:
        return None


def extract_urban_features(
    coords_metric_gdf: gpd.GeoDataFrame,
    city_gdf: gpd.GeoDataFrame,
    use_osm: bool = False,
    cache_dir: Path | None = None,
) -> pd.DataFrame:
    """Extract deterministic urban context features in metric space.

    Produces identical feature columns for both sensor locations and prediction grid
    cells. When ``use_osm=True`` and ``osmnx`` is available online (or cached in
    ``cache_dir``), OSM road/green KDE densities enrich the proxies; otherwise a
    deterministic geometry-based fallback is used without raising.

    Parameters
    ----------
    coords_metric_gdf:
        Point GeoDataFrame of sensors or grid cells.
    city_gdf:
        City boundary GeoDataFrame.
    use_osm:
        Whether to attempt OSM feature extraction via ``osmnx``.
    cache_dir:
        Optional directory for caching downloaded OSM coordinates.

    Returns
    -------
    pd.DataFrame
        DataFrame aligned to ``coords_metric_gdf.index`` with columns
        :data:`URBAN_FEATURE_COLUMNS`.
    """
    city_metric, crs_metric = ensure_metric_crs(city_gdf)
    if coords_metric_gdf.crs is None:
        pts_metric = coords_metric_gdf.set_crs(crs_metric, allow_override=True)
    elif CRS.from_user_input(coords_metric_gdf.crs) != CRS.from_user_input(crs_metric):
        pts_metric = coords_metric_gdf.to_crs(crs_metric)
    else:
        pts_metric = coords_metric_gdf

    if len(pts_metric) == 0:
        return pd.DataFrame(columns=list(URBAN_FEATURE_COLUMNS), index=pts_metric.index)

    city_poly = city_metric.geometry.union_all()
    centroid = city_poly.centroid
    cx, cy = float(centroid.x), float(centroid.y)
    minx, miny, maxx, maxy = city_poly.bounds

    area_m2 = max(float(city_poly.area), 1.0)
    city_radius = max(math.sqrt(area_m2 / math.pi), 1000.0)
    span_x = max(maxx - minx, 1000.0)
    span_y = max(maxy - miny, 1000.0)

    xs = pts_metric.geometry.x.to_numpy(dtype=float)
    ys = pts_metric.geometry.y.to_numpy(dtype=float)
    dx = xs - cx
    dy = ys - cy

    dist_center = np.hypot(dx, dy)
    pts_array = shapely.points(xs, ys)
    dist_boundary = shapely.distance(pts_array, city_poly.boundary).astype(float)

    # Smooth urban core density peaking near centroid and tapering toward outer fringe
    core_scale = 0.50 * city_radius
    urban_core = np.exp(-0.5 * (dist_center / core_scale) ** 2)

    # Deterministic arterial road network proxy:
    # primary N-S corridor, primary E-W corridor, and an urban ring road
    corridor_width = 0.14 * city_radius
    ns_arterial = np.exp(-0.5 * (dx / corridor_width) ** 2)
    ew_arterial = np.exp(-0.5 * ((dy + 0.12 * span_y) / corridor_width) ** 2)
    ring_radius = 0.55 * city_radius
    ring_road = np.exp(-0.5 * ((dist_center - ring_radius) / (0.12 * city_radius)) ** 2)
    road_proxy = np.clip(
        0.45 * ns_arterial + 0.35 * ew_arterial + 0.20 * ring_road + 0.15 * urban_core,
        0.0,
        1.0,
    )

    # Green space proxy: higher in suburban outer ring and northern park belt
    fringe_factor = 1.0 - np.exp(-0.5 * (dist_center / (0.65 * city_radius)) ** 2)
    north_park_band = np.exp(-0.5 * ((dy - 0.22 * span_y) / (0.20 * span_y)) ** 2)
    green_proxy = np.clip(0.60 * fringe_factor + 0.40 * north_park_band, 0.0, 1.0)

    # River / valley topographic proxy (peaks along southern river valley axis)
    valley_y = miny + 0.22 * span_y
    valley_width = 0.16 * span_y
    river_valley = np.exp(-0.5 * ((ys - valley_y) / valley_width) ** 2)

    if use_osm:
        query_xy = np.column_stack([xs, ys])
        osm_proxies = _try_extract_osm_proxies(query_xy, city_metric, crs_metric, cache_dir)
        if osm_proxies is not None:
            if "road_arterial_proxy" in osm_proxies:
                road_proxy = osm_proxies["road_arterial_proxy"]
            if "green_space_proxy" in osm_proxies:
                green_proxy = osm_proxies["green_space_proxy"]

    features = pd.DataFrame(
        {
            "dist_city_center_m": dist_center,
            "dist_city_boundary_m": dist_boundary,
            "urban_core_density": urban_core,
            "road_arterial_proxy": road_proxy,
            "green_space_proxy": green_proxy,
            "river_valley_proxy": river_valley,
        },
        index=pts_metric.index,
    )
    return features[list(URBAN_FEATURE_COLUMNS)]


def build_buffered_city_polygon(
    sensors_wgs84: gpd.GeoDataFrame,
    min_buffer_m: float = 1000.0,
) -> gpd.GeoDataFrame:
    """Create a metric-buffered convex hull city boundary from sensor points."""
    if len(sensors_wgs84) == 0 or sensors_wgs84.geometry.is_empty.all():
        raise ValueError("Cannot build buffered city polygon from empty sensor geometries.")
    sensors_metric, _ = ensure_metric_crs(sensors_wgs84)
    union_geom = sensors_metric.geometry.union_all()
    if union_geom.is_empty:
        raise ValueError("Cannot build buffered city polygon from empty sensor geometries.")
    hull = union_geom.convex_hull
    minx, miny, maxx, maxy = hull.bounds
    diam = math.hypot(maxx - minx, maxy - miny)
    buf_m = max(float(min_buffer_m), 0.15 * diam)
    poly_metric = hull.buffer(buf_m)
    city_metric = gpd.GeoDataFrame({"name": ["auto_boundary"]}, geometry=[poly_metric], crs=sensors_metric.crs)
    return city_metric.to_crs("EPSG:4326")


def points_from_lonlat(lons: np.ndarray, lats: np.ndarray) -> list[Point]:
    """Build shapely Point objects from longitude and latitude arrays."""
    return [Point(float(lon), float(lat)) for lon, lat in zip(lons, lats)]
