"""Geohunter-inspired KDE intensity engine and Spatial Placebo (Fake Map Control).

Key methodological safeguards:
1. True intensity in points/km² (NOT probability density normalized to sum 1).
2. Mandatory exterior edge-effect buffer (margin_m >= 3.5 * max_bandwidth) so POIs
   outside the city boundary still contribute to border sensors and grid cells.
3. Exact evaluation at sensor coordinates for training and grid centroids for mapping
   using the same bandwidth (no cell-polygon resolution mismatch).
4. Spatial Placebo / Fake Map Control preserving exact point counts and spatial
   clustering while breaking geographic alignment with sensors.
5. Strictly nested spatial CV bandwidth selection inside training folds only.
"""

from __future__ import annotations

import hashlib
import logging
import math
from pathlib import Path
import threading
from typing import Any, Sequence

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import shapely
from shapely.geometry import box

from sensingbee.geo import ensure_metric_crs
from sensingbee.schemas import CVStrategy, FakeMapMethod, KDEKernel, ModelName

logger = logging.getLogger(__name__)
_OSM_SETTINGS_LOCK = threading.Lock()


def apply_temporal_interactions(
    df: pd.DataFrame | None,
    timestamp_used: str | None,
) -> pd.DataFrame | None:
    """Multiply static geographic columns by cyclical hour & day-of-week encodings."""
    if df is None or df.shape[1] == 0:
        return df
    if not timestamp_used:
        raise ValueError(
            "timestamp_used must be a valid timestamp string when include_temporal_interactions=True."
        )
    ts = pd.Timestamp(timestamp_used)
    if pd.isna(ts):
        raise ValueError(f"Invalid timestamp_used for temporal interactions: {timestamp_used!r}")
    sin_h = math.sin(2.0 * math.pi * (ts.hour / 24.0))
    cos_h = math.cos(2.0 * math.pi * (ts.hour / 24.0))
    sin_d = math.sin(2.0 * math.pi * (ts.dayofweek / 7.0))
    cos_d = math.cos(2.0 * math.pi * (ts.dayofweek / 7.0))
    out = df.copy()
    for col in list(df.columns):
        vals = df[col].to_numpy(dtype=float)
        out[f"{col}_x_sin_hour"] = vals * sin_h
        out[f"{col}_x_cos_hour"] = vals * cos_h
        out[f"{col}_x_sin_dow"] = vals * sin_d
        out[f"{col}_x_cos_dow"] = vals * cos_d
    return out


MECHANISM_CATEGORIES: dict[str, list[str]] = {
    "NO2": ["primary_roads", "traffic_signals", "bus_stops", "commercial"],
    "PM2.5": ["primary_roads", "traffic_signals", "bus_stops", "commercial"],
    "CO": ["primary_roads", "traffic_signals", "bus_stops", "commercial"],
    "Noise": ["primary_roads", "traffic_signals", "bus_stops", "commercial"],
    "Temperature": ["parks_green", "water_bodies", "commercial"],
    "Humidity": ["parks_green", "water_bodies", "commercial"],
}

DEFAULT_POI_CATEGORIES: list[str] = [
    "primary_roads",
    "bus_stops",
    "parks_green",
    "commercial",
]

ALL_SUPPORTED_CATEGORIES: tuple[str, ...] = (
    "primary_roads",
    "traffic_signals",
    "bus_stops",
    "commercial",
    "parks_green",
    "water_bodies",
)

_OSM_TAG_MAP: dict[str, dict[str, Any]] = {
    "primary_roads": {"highway": ["motorway", "trunk", "primary", "secondary"]},
    "traffic_signals": {"highway": ["traffic_signals", "crossing"]},
    "bus_stops": {"highway": "bus_stop", "public_transport": "platform"},
    "commercial": {"amenity": ["restaurant", "cafe", "fast_food", "bank"], "shop": True},
    "parks_green": {
        "leisure": ["park", "garden", "nature_reserve"],
        "landuse": ["grass", "forest", "meadow"],
    },
    "water_bodies": {"natural": "water", "waterway": ["river", "stream", "canal"]},
}


def get_mechanism_categories(
    target_variable: str,
    requested: list[str] | None = None,
) -> list[str]:
    """Return mechanism-guided POI categories for a target environmental variable."""
    if requested:
        seen: set[str] = set()
        cleaned: list[str] = []
        for cat in requested:
            c = str(cat).strip()
            if c and c not in seen:
                seen.add(c)
                cleaned.append(c)
        if cleaned:
            return cleaned

    if target_variable in MECHANISM_CATEGORIES:
        return list(MECHANISM_CATEGORIES[target_variable])

    norm = target_variable.strip().lower().replace("_", "").replace(" ", "")
    for key, cats in MECHANISM_CATEGORIES.items():
        if key.lower().replace(".", "") == norm or key.lower() == norm:
            return list(cats)
    return list(DEFAULT_POI_CATEGORIES)


def _sample_corridor_points(
    p0: tuple[float, float],
    p1: tuple[float, float],
    n_points: int,
    jitter_m: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample jittered points along a linear corridor between ``p0`` and ``p1``."""
    t = np.linspace(0.0, 1.0, max(2, n_points))
    xs = p0[0] + t * (p1[0] - p0[0]) + rng.normal(0.0, jitter_m, size=len(t))
    ys = p0[1] + t * (p1[1] - p0[1]) + rng.normal(0.0, jitter_m, size=len(t))
    return np.column_stack([xs, ys])


def _sample_gaussian_cluster(
    center: tuple[float, float],
    n_points: int,
    sigma_x: float,
    sigma_y: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample a 2D anisotropic Gaussian cluster of POI points."""
    xs = center[0] + rng.normal(0.0, sigma_x, size=n_points)
    ys = center[1] + rng.normal(0.0, sigma_y, size=n_points)
    return np.column_stack([xs, ys])


def _build_offline_poi_catalog(
    city_poly: shapely.Geometry,
    buffered_poly: shapely.Geometry,
    crs_metric: str,
    categories: list[str],
) -> dict[str, gpd.GeoDataFrame]:
    """Generate a deterministic, Newcastle-aligned offline POI catalog in metric CRS.

    Extends all corridors, transit routes, retail hubs, parks, and river features
    cleanly into the exterior buffer zone (``buffered_poly``) to eliminate boundary
    edge effects during KDE evaluation.
    """
    centroid = city_poly.centroid
    cx, cy = float(centroid.x), float(centroid.y)
    minx, miny, maxx, maxy = city_poly.bounds
    bminx, bminy, bmaxx, bmaxy = buffered_poly.bounds

    span_x = max(maxx - minx, 1000.0)
    span_y = max(maxy - miny, 1000.0)
    radius = max(math.sqrt(max(float(city_poly.area), 1.0) / math.pi), 1000.0)

    # Deterministic seed derived from city centroid so identical cities yield identical catalogs
    seed_key = f"{round(cx, -1):.0f}|{round(cy, -1):.0f}|{round(span_x, -1):.0f}"
    base_seed = int(hashlib.sha256(seed_key.encode("utf-8")).hexdigest()[:8], 16)

    catalog: dict[str, gpd.GeoDataFrame] = {}

    for cat in categories:
        cat_hash = int(hashlib.sha256(cat.encode("utf-8")).hexdigest()[:8], 16)
        rng = np.random.default_rng((base_seed ^ cat_hash) & 0xFFFFFFFF)
        chunks: list[np.ndarray] = []

        if cat == "primary_roads":
            # A167(M) / Great North Road N-S spine extending across exterior buffer
            chunks.append(
                _sample_corridor_points(
                    (cx + 0.04 * span_x, bminy + 200.0),
                    (cx + 0.01 * span_x, bmaxy - 200.0),
                    n_points=95,
                    jitter_m=45.0,
                    rng=rng,
                )
            )
            # A186 West Road / A1058 Coast Road E-W arterial extending into buffer
            chunks.append(
                _sample_corridor_points(
                    (bminx + 200.0, cy - 0.04 * span_y),
                    (bmaxx - 200.0, cy + 0.08 * span_y),
                    n_points=95,
                    jitter_m=55.0,
                    rng=rng,
                )
            )
            # Quayside / Scotswood / Walker riverside trunk road
            chunks.append(
                _sample_corridor_points(
                    (bminx + 300.0, miny + 0.16 * span_y),
                    (bmaxx - 300.0, miny + 0.22 * span_y),
                    n_points=80,
                    jitter_m=50.0,
                    rng=rng,
                )
            )
            # Western A1 bypass running through western edge & exterior buffer
            chunks.append(
                _sample_corridor_points(
                    (minx + 0.08 * span_x, bminy + 250.0),
                    (minx + 0.26 * span_x, bmaxy - 250.0),
                    n_points=70,
                    jitter_m=60.0,
                    rng=rng,
                )
            )
            # Inner urban ring around city centre
            angles = np.linspace(0.0, 2.0 * np.pi, 52, endpoint=False)
            ring_r = 0.28 * radius
            ring_x = (cx + 0.02 * span_x) + ring_r * np.cos(angles) + rng.normal(0.0, 40.0, 52)
            ring_y = (cy - 0.05 * span_y) + 0.85 * ring_r * np.sin(angles) + rng.normal(0.0, 40.0, 52)
            chunks.append(np.column_stack([ring_x, ring_y]))

        elif cat == "traffic_signals":
            # Dense junctions in central Newcastle + arterial intersections + outer buffer junctions
            hubs = [
                ((cx + 0.03 * span_x, cy - 0.06 * span_y), 48, 420.0, 360.0),  # City centre
                ((cx + 0.06 * span_x, cy - 0.14 * span_y), 24, 300.0, 220.0),  # Tyne Bridge approaches
                ((cx + 0.01 * span_x, cy + 0.22 * span_y), 18, 420.0, 320.0),  # Gosforth High St
                ((cx + 0.22 * span_x, cy + 0.05 * span_y), 18, 450.0, 350.0),  # Byker / Heaton
                ((cx - 0.18 * span_x, cy - 0.03 * span_y), 18, 460.0, 340.0),  # West Road / Fenham
                ((bminx + 0.14 * (bmaxx - bminx), cy - 0.05 * span_y), 14, 550.0, 450.0),  # West buffer A1
                ((bmaxx - 0.14 * (bmaxx - bminx), cy + 0.06 * span_y), 14, 550.0, 450.0),  # East buffer Coast Rd
                ((cx + 0.05 * span_x, bminy + 0.14 * (bmaxy - bminy)), 16, 550.0, 400.0),  # Gateshead south buffer
            ]
            for center, n_pts, sx, sy in hubs:
                chunks.append(_sample_gaussian_cluster(center, n_pts, sx, sy, rng))

        elif cat == "bus_stops":
            # Transit corridors + suburban feeder stops extending into exterior buffer
            routes = [
                ((bminx + 300.0, cy - 0.03 * span_y), (bmaxx - 300.0, cy + 0.07 * span_y), 42),
                ((cx + 0.03 * span_x, bminy + 300.0), (cx + 0.00 * span_x, bmaxy - 300.0), 42),
                ((cx - 0.30 * span_x, cy + 0.30 * span_y), (cx + 0.34 * span_x, cy - 0.18 * span_y), 34),
                ((cx - 0.32 * span_x, cy - 0.20 * span_y), (cx + 0.30 * span_x, cy + 0.32 * span_y), 34),
            ]
            for p0, p1, n_pts in routes:
                chunks.append(_sample_corridor_points(p0, p1, n_pts, jitter_m=140.0, rng=rng))
            chunks.append(
                _sample_gaussian_cluster((cx + 0.02 * span_x, cy - 0.05 * span_y), 45, 650.0, 520.0, rng)
            )

        elif cat == "commercial":
            # Strong urban core + district high streets + outer retail parks in buffer
            hubs = [
                ((cx + 0.02 * span_x, cy - 0.06 * span_y), 85, 520.0, 420.0),  # Central retail core
                ((cx + 0.06 * span_x, cy - 0.16 * span_y), 32, 380.0, 220.0),  # Quayside hospitality
                ((cx + 0.08 * span_x, cy + 0.10 * span_y), 26, 380.0, 320.0),  # Jesmond Osborne Rd
                ((cx + 0.00 * span_x, cy + 0.26 * span_y), 24, 420.0, 300.0),  # Gosforth High St
                ((cx + 0.23 * span_x, cy + 0.02 * span_y), 24, 450.0, 340.0),  # Byker / Heaton
                ((cx - 0.16 * span_x, cy - 0.06 * span_y), 20, 480.0, 340.0),  # Elswick / Arthur's Hill
                ((cx - 0.22 * span_x, bminy + 0.16 * (bmaxy - bminy)), 26, 520.0, 380.0),  # Metrocentre south buffer
                ((cx + 0.08 * span_x, bminy + 0.18 * (bmaxy - bminy)), 22, 500.0, 380.0),  # Gateshead centre buffer
                ((bmaxx - 0.12 * (bmaxx - bminx), cy + 0.12 * span_y), 18, 520.0, 420.0),  # East retail buffer
            ]
            for center, n_pts, sx, sy in hubs:
                chunks.append(_sample_gaussian_cluster(center, n_pts, sx, sy, rng))

        elif cat == "parks_green":
            # Town Moor, Jesmond Dene, Heaton Park, Leazes, Nuns Moor, plus outer greenbelt in buffer
            parks = [
                ((cx - 0.03 * span_x, cy + 0.16 * span_y), 60, 620.0, 520.0),  # Town Moor
                ((cx + 0.17 * span_x, cy + 0.16 * span_y), 46, 460.0, 560.0),  # Jesmond Dene / Heaton Park
                ((cx - 0.34 * span_x, cy + 0.18 * span_y), 38, 680.0, 580.0),  # Western parks / Denton Burn
                ((cx + 0.34 * span_x, cy - 0.14 * span_y), 30, 540.0, 420.0),  # Walker Riverside Park
                ((cx - 0.12 * span_x, bmaxy - 0.15 * (bmaxy - bminy)), 42, 1100.0, 550.0),  # Northern greenbelt buffer
                ((bminx + 0.14 * (bmaxx - bminx), cy + 0.10 * span_y), 36, 600.0, 900.0),  # Western greenbelt buffer
                ((bmaxx - 0.14 * (bmaxx - bminx), cy + 0.20 * span_y), 32, 650.0, 750.0),  # Eastern greenbelt buffer
                ((cx - 0.08 * span_x, bminy + 0.15 * (bmaxy - bminy)), 28, 950.0, 480.0),  # Southern parks buffer
            ]
            for center, n_pts, sx, sy in parks:
                chunks.append(_sample_gaussian_cluster(center, n_pts, sx, sy, rng))

        elif cat == "water_bodies":
            # Meandering River Tyne along southern corridor extending across full east-west buffer
            xs_tyne = np.linspace(bminx + 100.0, bmaxx - 100.0, 140)
            phase = (xs_tyne - cx) / max(span_x, 1.0)
            ys_tyne = (
                (miny + 0.18 * span_y)
                + 0.06 * span_y * np.sin(2.4 * np.pi * phase)
                + rng.normal(0.0, 55.0, size=len(xs_tyne))
            )
            chunks.append(np.column_stack([xs_tyne, ys_tyne]))
            # Ouseburn tributary running north-south through Jesmond Dene to Tyne
            chunks.append(
                _sample_corridor_points(
                    (cx + 0.16 * span_x, miny + 0.19 * span_y),
                    (cx + 0.13 * span_x, bmaxy - 300.0),
                    n_points=55,
                    jitter_m=45.0,
                    rng=rng,
                )
            )
            # Park lakes & ponds (Exhibition Park, Gosforth Nature Reserve in north buffer)
            chunks.append(
                _sample_gaussian_cluster((cx + 0.12 * span_x, bmaxy - 0.16 * (bmaxy - bminy)), 24, 480.0, 340.0, rng)
            )

        else:
            # Generic deterministic clustered POI layer for any custom category name
            n_clusters = 6
            for _ in range(n_clusters):
                c_x = rng.uniform(bminx + 0.1 * (bmaxx - bminx), bmaxx - 0.1 * (bmaxx - bminx))
                c_y = rng.uniform(bminy + 0.1 * (bmaxy - bminy), bmaxy - 0.1 * (bmaxy - bminy))
                chunks.append(_sample_gaussian_cluster((c_x, c_y), 30, 550.0, 550.0, rng))

        xy = np.vstack(chunks)
        pts = shapely.points(xy[:, 0], xy[:, 1])
        inside_buf = shapely.covers(buffered_poly, pts)
        if np.any(inside_buf):
            xy = xy[inside_buf]
            pts = pts[inside_buf]

        catalog[cat] = gpd.GeoDataFrame(
            {"category": [cat] * len(xy), "x": xy[:, 0], "y": xy[:, 1]},
            geometry=pts,
            crs=crs_metric,
        )

    return catalog


def _try_load_osm_poi_catalog(
    buffered_poly: shapely.Geometry,
    crs_metric: str,
    categories: list[str],
    osm_date: str | None = None,
    cache_dir: Path | None = None,
) -> dict[str, gpd.GeoDataFrame] | None:
    """Optionally download & cache OSM POIs inside the buffered polygon via osmnx."""
    try:
        buf_gdf = gpd.GeoDataFrame({"id": [0]}, geometry=[buffered_poly], crs=crs_metric)
        buf_wgs84 = buf_gdf.to_crs("EPSG:4326").geometry.iloc[0]
        key_raw = f"{buf_wgs84.bounds}|{','.join(sorted(categories))}|{osm_date or 'latest'}"
        cache_key = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:16]

        result: dict[str, gpd.GeoDataFrame] = {}
        missing_cats: list[str] = []

        if cache_dir is not None:
            cdir = Path(cache_dir)
            for cat in categories:
                p = cdir / f"poi_{cache_key}_{cat}.parquet"
                if p.exists():
                    gdf = gpd.read_parquet(p).to_crs(crs_metric)
                    result[cat] = gdf
                else:
                    missing_cats.append(cat)
        else:
            missing_cats = list(categories)

        if missing_cats:
            import osmnx as ox  # type: ignore[import-untyped]

            with _OSM_SETTINGS_LOCK:
                prev_settings = getattr(ox.settings, "overpass_settings", None)
                if osm_date:
                    ox.settings.overpass_settings = (
                        f'[out:json][timeout:60][date:"{osm_date}T00:00:00Z"]'
                    )
                try:
                    for cat in missing_cats:
                        tags = _OSM_TAG_MAP.get(cat)
                        if not tags:
                            return None
                        feats = ox.features_from_polygon(buf_wgs84, tags=tags)
                        if len(feats) == 0:
                            gdf = gpd.GeoDataFrame(
                                {"category": pd.Series(dtype=str), "x": pd.Series(dtype=float), "y": pd.Series(dtype=float)},
                                geometry=gpd.GeoSeries([], crs=crs_metric),
                                crs=crs_metric,
                            )
                        else:
                            feats_m = feats.to_crs(crs_metric)
                            cent = feats_m.geometry.centroid
                            gdf = gpd.GeoDataFrame(
                                {
                                    "category": [cat] * len(cent),
                                    "x": cent.x.to_numpy(dtype=float),
                                    "y": cent.y.to_numpy(dtype=float),
                                },
                                geometry=cent.to_numpy(),
                                crs=crs_metric,
                            )
                        result[cat] = gdf
                        if cache_dir is not None:
                            cdir = Path(cache_dir)
                            cdir.mkdir(parents=True, exist_ok=True)
                            gdf.to_parquet(cdir / f"poi_{cache_key}_{cat}.parquet")
                finally:
                    if osm_date and prev_settings is not None:
                        ox.settings.overpass_settings = prev_settings

        return result
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        logger.warning("OSM POI download/cache fallback triggered: %s", exc)
        return None


def load_poi_catalog(
    city_metric: gpd.GeoDataFrame,
    categories: list[str] | None = None,
    margin_m: float = 3500.0,
    use_osm: bool = False,
    osm_date: str | None = None,
    cache_dir: Path | None = None,
) -> dict[str, gpd.GeoDataFrame]:
    """Load or deterministically generate a buffered metric POI catalog.

    Buffers ``city_metric`` outward by ``margin_m`` (recommended ``>= 3.5 * max_bandwidth``)
    so exterior POIs contribute to border sensors and grid cells without edge-effect bias.
    """
    city_m, crs_metric = ensure_metric_crs(city_metric)
    city_poly = city_m.geometry.union_all()
    if city_poly.is_empty:
        raise ValueError("city_metric geometry is empty.")

    buf_m = max(float(margin_m), 0.0)
    buffered_poly = city_poly.buffer(buf_m) if buf_m > 0 else city_poly
    cats = list(categories) if categories else list(ALL_SUPPORTED_CATEGORIES)

    if use_osm:
        osm_cat = _try_load_osm_poi_catalog(
            buffered_poly=buffered_poly,
            crs_metric=crs_metric,
            categories=cats,
            osm_date=osm_date,
            cache_dir=cache_dir,
        )
        if osm_cat is not None:
            return osm_cat

    return _build_offline_poi_catalog(
        city_poly=city_poly,
        buffered_poly=buffered_poly,
        crs_metric=crs_metric,
        categories=cats,
    )


def compute_kde_intensity_km2(
    query_coords_metric: np.ndarray,
    poi_coords_metric: np.ndarray,
    bandwidth_m: float,
    kernel: KDEKernel = "gaussian",
    cutoff_sigma: float = 3.5,
) -> np.ndarray:
    """Compute true KDE spatial intensity in **points / km²** (NOT probability density).

    Formulas (with metric bandwidth :math:`h` in meters):
    - Gaussian: :math:`\\frac{10^6}{2\\pi h^2} \\sum_{d_i \\le c h} \\exp(-d_i^2 / (2 h^2))`
    - Quartic: :math:`\\frac{3 \\times 10^6}{\\pi h^2} \\sum_{d_i \\le h} (1 - (d_i/h)^2)^2`

    Doubling POI points at identical coordinates doubles the output intensity linearly.
    """
    h = float(bandwidth_m)
    if not math.isfinite(h) or h <= 0.0:
        raise ValueError(f"bandwidth_m must be finite and positive, got {bandwidth_m}.")
    if kernel not in ("gaussian", "quartic"):
        raise ValueError(f"kernel must be 'gaussian' or 'quartic', got {kernel!r}.")

    q = np.asarray(query_coords_metric, dtype=float)
    if q.ndim != 2 or q.shape[1] != 2:
        raise ValueError(f"query_coords_metric must have shape (n, 2), got {q.shape}.")
    n_q = len(q)
    if n_q == 0:
        return np.empty(0, dtype=float)
    if not np.all(np.isfinite(q)):
        raise ValueError("query_coords_metric contains non-finite (NaN/Inf) coordinates.")

    p = np.asarray(poi_coords_metric, dtype=float)
    if p.size == 0 or p.ndim != 2 or p.shape[1] != 2:
        return np.zeros(n_q, dtype=float)
    if not np.all(np.isfinite(p)):
        p = p[np.all(np.isfinite(p), axis=1)]
        if len(p) == 0:
            return np.zeros(n_q, dtype=float)

    max_radius = float(cutoff_sigma) * h if kernel == "gaussian" else h
    p_tree = cKDTree(p)
    neighbors_list = p_tree.query_ball_point(q, r=max_radius)

    counts = np.fromiter((len(nbrs) for nbrs in neighbors_list), dtype=np.int64, count=n_q)
    total_pairs = int(np.sum(counts))
    if total_pairs == 0:
        return np.zeros(n_q, dtype=float)

    q_idx = np.repeat(np.arange(n_q, dtype=np.int64), counts)
    p_idx = np.concatenate([np.asarray(nbrs, dtype=np.int64) for nbrs in neighbors_list if nbrs])

    diff = q[q_idx] - p[p_idx]
    d2 = diff[:, 0] ** 2 + diff[:, 1] ** 2
    h2 = h * h

    if kernel == "gaussian":
        norm_const = 1e6 / (2.0 * math.pi * h2)
        k_vals = np.exp(-0.5 * d2 / h2)
    else:
        norm_const = 3e6 / (math.pi * h2)
        u2 = np.minimum(d2 / h2, 1.0)
        k_vals = (1.0 - u2) ** 2

    summed = np.bincount(q_idx, weights=k_vals, minlength=n_q)
    return (norm_const * summed).astype(float)


def compute_kde_feature_matrix(
    query_coords_metric: np.ndarray,
    poi_catalog: dict[str, gpd.GeoDataFrame],
    categories: Sequence[str],
    bandwidth_m: float,
    kernel: KDEKernel = "gaussian",
    cutoff_sigma: float = 3.5,
) -> pd.DataFrame:
    """Evaluate per-category KDE intensity (points/km²) at exact metric coordinates."""
    q = np.asarray(query_coords_metric, dtype=float)
    cols: dict[str, np.ndarray] = {}
    for cat in categories:
        gdf = poi_catalog.get(cat)
        if gdf is None or len(gdf) == 0:
            poi_xy = np.empty((0, 2), dtype=float)
        elif "x" in gdf.columns and "y" in gdf.columns:
            poi_xy = gdf[["x", "y"]].to_numpy(dtype=float)
        else:
            poi_xy = np.column_stack(
                [gdf.geometry.x.to_numpy(dtype=float), gdf.geometry.y.to_numpy(dtype=float)]
            )
        cols[f"kde_{cat}_km2"] = compute_kde_intensity_km2(
            q,
            poi_xy,
            bandwidth_m=bandwidth_m,
            kernel=kernel,
            cutoff_sigma=cutoff_sigma,
        )
    return pd.DataFrame(cols, index=range(len(q)))


def compute_cell_count_features(
    sensor_gdf_metric: gpd.GeoDataFrame,
    grid_gdf_metric: gpd.GeoDataFrame,
    poi_catalog: dict[str, gpd.GeoDataFrame],
    categories: Sequence[str],
    resolution_m: float,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Compute naive grid-cell POI counts and spatially join sensors to polygon cells.

    Emits a diagnostic warning if any sensor falls on or outside cell polygon
    boundaries and assigns unmatched border sensors cleanly via ``sjoin_nearest``.
    """
    n_sensors = len(sensor_gdf_metric)
    n_grid = len(grid_gdf_metric)
    if len(categories) == 0:
        return pd.DataFrame(index=range(n_sensors)), pd.DataFrame(index=range(n_grid)), []

    half = 0.5 * float(resolution_m)
    crs_m = grid_gdf_metric.crs
    gx = grid_gdf_metric["x"].to_numpy(dtype=float) if "x" in grid_gdf_metric.columns else grid_gdf_metric.geometry.x.to_numpy(dtype=float)
    gy = grid_gdf_metric["y"].to_numpy(dtype=float) if "y" in grid_gdf_metric.columns else grid_gdf_metric.geometry.y.to_numpy(dtype=float)

    cell_polys = [box(float(x - half), float(y - half), float(x + half), float(y + half)) for x, y in zip(gx, gy)]
    cells_gdf = gpd.GeoDataFrame(
        {"_cell_pos": np.arange(n_grid, dtype=int)},
        geometry=cell_polys,
        crs=crs_m,
    )

    grid_counts: dict[str, np.ndarray] = {}
    for cat in categories:
        gdf = poi_catalog.get(cat)
        arr = np.zeros(n_grid, dtype=float)
        if gdf is not None and len(gdf) > 0:
            pois_work = gdf[["geometry"]].copy()
            if pois_work.crs is None:
                pois_work = pois_work.set_crs(crs_m)
            elif pois_work.crs != crs_m:
                pois_work = pois_work.to_crs(crs_m)
            pois_work["_poi_id"] = np.arange(len(pois_work), dtype=int)
            # Use intersects + deterministic deduplication so POIs on shared cell edges aren't dropped
            joined = gpd.sjoin(pois_work, cells_gdf, how="inner", predicate="intersects")
            if len(joined) > 0:
                joined = joined.drop_duplicates(subset=["_poi_id"], keep="first")
                vc = joined["_cell_pos"].value_counts()
                arr[vc.index.to_numpy(dtype=int)] = vc.to_numpy(dtype=float)
        grid_counts[f"count_{cat}"] = arr

    grid_df = pd.DataFrame(grid_counts, index=range(n_grid))

    # Spatial join sensors -> cells via polygon containment
    sensors_work = sensor_gdf_metric[["geometry"]].copy()
    if sensors_work.crs is None:
        sensors_work = sensors_work.set_crs(crs_m)
    elif sensors_work.crs != crs_m:
        sensors_work = sensors_work.to_crs(crs_m)
    sensors_work = sensors_work.reset_index(drop=True)
    sensors_work["_sensor_pos"] = np.arange(len(sensors_work), dtype=int)

    joined_s = gpd.sjoin(sensors_work, cells_gdf, how="left", predicate="within")

    warnings_out: list[str] = []
    if joined_s["_sensor_pos"].duplicated().any():
        n_dups = int(joined_s["_sensor_pos"].duplicated().sum())
        warnings_out.append(
            f"Cell-count join: {n_dups} sensor boundary tie(s) resolved deterministically."
        )
        joined_s = joined_s.drop_duplicates(subset=["_sensor_pos"], keep="first")

    joined_s = joined_s.sort_values("_sensor_pos").reset_index(drop=True)
    if not joined_s["_sensor_pos"].is_unique:
        raise RuntimeError("Sensor index uniqueness violated in cell-count sjoin.")

    unmatched_mask = joined_s["_cell_pos"].isna()
    if bool(unmatched_mask.any()):
        n_unmatched = int(unmatched_mask.sum())
        max_dist = float(resolution_m) * 1.5
        warnings_out.append(
            f"Cell-count join: {n_unmatched} sensor(s) fell outside/on polygon cell boundaries; "
            f"assigned via nearest-cell fallback (max_distance={max_dist:.0f} m)."
        )
        unmatched_pts = sensors_work.loc[unmatched_mask.to_numpy(), ["_sensor_pos", "geometry"]]
        nearest = gpd.sjoin_nearest(
            unmatched_pts,
            cells_gdf,
            how="left",
            max_distance=max_dist,
        ).drop_duplicates(subset=["_sensor_pos"], keep="first")

        # Secondary uncapped fallback if a sensor is even further from grid centroid
        still_na = nearest["_cell_pos"].isna()
        if bool(still_na.any()):
            nearest_any = gpd.sjoin_nearest(
                unmatched_pts.loc[unmatched_pts["_sensor_pos"].isin(nearest.loc[still_na, "_sensor_pos"])],
                cells_gdf,
                how="left",
            ).drop_duplicates(subset=["_sensor_pos"], keep="first")
            fallback_map = dict(
                zip(
                    nearest_any["_sensor_pos"].to_numpy(dtype=int),
                    nearest_any["_cell_pos"].to_numpy(dtype=int),
                )
            )
            for s_pos, c_pos in fallback_map.items():
                nearest.loc[nearest["_sensor_pos"] == s_pos, "_cell_pos"] = c_pos

        fill_map = dict(
            zip(
                nearest["_sensor_pos"].to_numpy(dtype=int),
                nearest["_cell_pos"].to_numpy(dtype=int),
            )
        )
        for s_pos, c_pos in fill_map.items():
            joined_s.loc[joined_s["_sensor_pos"] == s_pos, "_cell_pos"] = c_pos

    matched_cells = joined_s["_cell_pos"].to_numpy(dtype=int)
    sensor_df = grid_df.iloc[matched_cells].reset_index(drop=True)
    return sensor_df, grid_df, warnings_out


def generate_fake_poi_catalog(
    poi_catalog: dict[str, gpd.GeoDataFrame],
    study_bounds_metric: tuple[float, float, float, float],
    method: FakeMapMethod = "rotate_shift",
    seed: int = 42,
) -> dict[str, gpd.GeoDataFrame]:
    """Generate a Spatial Placebo (Fake Map Control) POI catalog.

    Preserves exact total POI count and internal spatial cluster structure per
    category while breaking true geographic alignment with the sensor locations.
    """
    if method not in ("rotate_shift", "toroidal_shift"):
        raise ValueError(f"Unsupported fake map method: {method!r}")

    minx, miny, maxx, maxy = (float(v) for v in study_bounds_metric)
    span_x = max(maxx - minx, 1000.0)
    span_y = max(maxy - miny, 1000.0)
    cx = 0.5 * (minx + maxx)
    cy = 0.5 * (miny + maxy)

    # For toroidal_shift, wrap over the FULL buffered POI extent (union of study bounds & catalog)
    # so exterior buffer POIs are preserved and interior density is NOT artificially inflated!
    wrap_minx, wrap_miny, wrap_maxx, wrap_maxy = minx, miny, maxx, maxy
    for gdf in poi_catalog.values():
        if len(gdf) == 0:
            continue
        gx = gdf["x"].to_numpy(dtype=float) if "x" in gdf.columns else gdf.geometry.x.to_numpy(dtype=float)
        gy = gdf["y"].to_numpy(dtype=float) if "y" in gdf.columns else gdf.geometry.y.to_numpy(dtype=float)
        if gx.size > 0:
            wrap_minx = min(wrap_minx, float(np.min(gx)))
            wrap_maxx = max(wrap_maxx, float(np.max(gx)))
            wrap_miny = min(wrap_miny, float(np.min(gy)))
            wrap_maxy = max(wrap_maxy, float(np.max(gy)))
    wrap_span_x = max(wrap_maxx - wrap_minx, 1000.0)
    wrap_span_y = max(wrap_maxy - wrap_miny, 1000.0)

    rng = np.random.default_rng(int(seed))
    fake_catalog: dict[str, gpd.GeoDataFrame] = {}

    if method == "rotate_shift":
        angle_deg = float(rng.uniform(105.0, 255.0))
        theta = math.radians(angle_deg)
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
        sign_x = -1.0 if rng.random() < 0.5 else 1.0
        sign_y = -1.0 if rng.random() < 0.5 else 1.0
        shift_x = sign_x * float(rng.uniform(0.12, 0.22)) * span_x
        shift_y = sign_y * float(rng.uniform(0.12, 0.22)) * span_y
    else:
        shift_x = float(rng.uniform(0.25, 0.75)) * wrap_span_x
        shift_y = float(rng.uniform(0.25, 0.75)) * wrap_span_y
        cos_t = 1.0
        sin_t = 0.0

    for cat, gdf in poi_catalog.items():
        if len(gdf) == 0:
            fake_catalog[cat] = gdf.copy()
            continue

        xs = gdf["x"].to_numpy(dtype=float) if "x" in gdf.columns else gdf.geometry.x.to_numpy(dtype=float)
        ys = gdf["y"].to_numpy(dtype=float) if "y" in gdf.columns else gdf.geometry.y.to_numpy(dtype=float)

        if method == "rotate_shift":
            dx = xs - cx
            dy = ys - cy
            new_x = cx + (cos_t * dx - sin_t * dy) + shift_x
            new_y = cy + (sin_t * dx + cos_t * dy) + shift_y
        else:
            new_x = wrap_minx + np.mod((xs - wrap_minx) + shift_x, wrap_span_x)
            new_y = wrap_miny + np.mod((ys - wrap_miny) + shift_y, wrap_span_y)

        fake_gdf = gdf.copy()
        fake_gdf["x"] = new_x
        fake_gdf["y"] = new_y
        fake_gdf = fake_gdf.set_geometry(shapely.points(new_x, new_y), crs=gdf.crs)
        fake_catalog[cat] = fake_gdf

    return fake_catalog


def check_geo_degrees_of_freedom(
    n_categories: int,
    n_sensors: int,
) -> list[str]:
    """Warn when static geographic feature count risks overfitting ``n_sensors``."""
    n_cat = int(n_categories)
    n_s = max(int(n_sensors), 1)
    ratio = n_cat / float(n_s)
    if n_cat > 0 and ratio > 0.20:
        return [
            f"High static geographic degrees-of-freedom ratio ({n_cat} categories for "
            f"{n_s} sensors = {ratio * 100:.1f}% > 20%). Each static map layer takes at "
            "most N unique values across N sensors; prune to mechanism-guided categories "
            "to reduce spatial overfitting."
        ]
    return []


def select_bandwidth_nested_cv(
    coords_metric: np.ndarray,
    y: np.ndarray,
    sensor_names: Sequence[str] | np.ndarray,
    poi_catalog: dict[str, gpd.GeoDataFrame],
    categories: Sequence[str],
    bandwidths_m: Sequence[float],
    model_name: ModelName = "rfsi",
    model_kwargs: dict[str, Any] | None = None,
    aux_data: dict[str, Any] | None = None,
    kernel: KDEKernel = "gaussian",
    strategy: CVStrategy = "loso",
    n_splits: int = 5,
    random_state: int = 42,
    X_base: pd.DataFrame | None = None,
    include_temporal_interactions: bool = False,
    timestamp_used: str | None = None,
) -> float:
    """Select optimal KDE bandwidth strictly inside training-fold spatial CV.

    Zero outer test sensors are ever seen by this function. Evaluates each candidate
    bandwidth in ``bandwidths_m`` via inner spatial CV on ``(coords_metric, y)`` and
    returns the bandwidth minimizing inner spatial RMSE.
    """
    bw_list = sorted(set(float(b) for b in bandwidths_m if math.isfinite(float(b)) and float(b) > 0))
    if not bw_list:
        raise ValueError("bandwidths_m must contain at least one finite positive bandwidth.")

    names = np.asarray(sensor_names, dtype=str)
    n_unique_sensors = len(set(names.tolist()))
    if len(bw_list) == 1 or len(y) < 4 or n_unique_sensors < 2 or not categories:
        return bw_list[len(bw_list) // 2]

    # Local imports avoid circular dependency between kde.py and evaluation.py
    from sensingbee.evaluation import _concat_feature_frames, _filter_aux_for_fold, iter_spatial_splits
    from sensingbee.models import create_model

    coords = np.asarray(coords_metric, dtype=float)
    y_arr = np.asarray(y, dtype=float).ravel()

    # Pure spatial models ignore X_urban; evaluate bandwidth sensitivity using rfsi
    eval_model: ModelName = (
        "rfsi" if model_name in ("idw", "ordinary_kriging") else model_name
    )
    kwargs = dict(model_kwargs or {})
    kwargs.setdefault("random_state", int(random_state))
    # Lightweight inner tree count keeps nested CV fast while preserving ranking stability
    if eval_model == "rfsi":
        kwargs["n_estimators"] = min(int(kwargs.get("n_estimators", 80)), 40)
    elif eval_model == "regression_kriging":
        kwargs["n_estimators"] = min(int(kwargs.get("n_estimators", 60)), 35)
    elif eval_model == "hist_gb":
        kwargs["max_iter"] = min(int(kwargs.get("max_iter", 80)), 40)

    try:
        inner_splits = list(
            iter_spatial_splits(
                names,
                coords,
                strategy=strategy,
                n_splits=min(int(n_splits), max(2, n_unique_sensors)),
                random_state=random_state,
            )
        )
    except ValueError:
        return bw_list[len(bw_list) // 2]
    if not inner_splits:
        return bw_list[len(bw_list) // 2]

    best_bw = bw_list[0]
    best_rmse = float("inf")

    for bw in bw_list:
        X_kde = compute_kde_feature_matrix(
            coords,
            poi_catalog=poi_catalog,
            categories=categories,
            bandwidth_m=bw,
            kernel=kernel,
        )
        if include_temporal_interactions:
            X_kde = apply_temporal_interactions(X_kde, timestamp_used)
        X_full = _concat_feature_frames(X_base, X_kde)

        oof = np.full(len(y_arr), np.nan, dtype=float)
        for tr_idx, va_idx in inner_splits:
            va_names = set(names[va_idx].tolist())
            aux_tr = _filter_aux_for_fold(aux_data, va_names, coords[va_idx])
            est = create_model(eval_model, **kwargs)
            est.fit(
                coords[tr_idx],
                X_full.iloc[tr_idx].reset_index(drop=True) if X_full is not None else None,
                y_arr[tr_idx],
                aux_data=aux_tr,
            )
            oof[va_idx] = est.predict(
                coords[va_idx],
                X_full.iloc[va_idx].reset_index(drop=True) if X_full is not None else None,
            )
        valid = np.isfinite(oof)
        if not np.any(valid):
            continue
        rmse = float(np.sqrt(np.mean((y_arr[valid] - oof[valid]) ** 2)))
        if rmse < best_rmse - 1e-12:
            best_rmse = rmse
            best_bw = bw

    return float(best_bw)
