"""Scientific verification tests for Geohunter KDE intensity and Spatial Placebo controls."""

from __future__ import annotations

import math

import geopandas as gpd
import numpy as np
import pytest
from scipy.spatial.distance import pdist
import shapely
from shapely.geometry import Point

from sensingbee.dataset import load_newcastle_demo_dataset
from sensingbee.evaluation import evaluate_model_cv, iter_spatial_splits
from sensingbee.geo import build_metric_grid
from sensingbee.kde import (
    check_geo_degrees_of_freedom,
    compute_cell_count_features,
    compute_kde_feature_matrix,
    compute_kde_intensity_km2,
    generate_fake_poi_catalog,
    load_poi_catalog,
)
from sensingbee.pipeline import run_experiment
from sensingbee.schemas import CVStrategy, ExperimentSpec, KDEKernel


@pytest.mark.parametrize("kernel", ["gaussian", "quartic"])
def test_kde_intensity_km2_linearity_nonnegativity_and_empty(kernel: KDEKernel) -> None:
    """KDE intensity in points/km² scales linearly (2.0x on duplicated POIs), unlike probability density."""
    pois = np.array(
        [
            [1000.0, 2000.0],
            [1150.0, 2050.0],
            [1400.0, 2300.0],
            [3500.0, 4200.0],
        ],
        dtype=float,
    )
    queries = np.array(
        [
            [1000.0, 2000.0],
            [1200.0, 2100.0],
            [2000.0, 3000.0],
            [3550.0, 4150.0],
        ],
        dtype=float,
    )
    h = 400.0

    intensity_1x = compute_kde_intensity_km2(queries, pois, bandwidth_m=h, kernel=kernel)
    intensity_2x = compute_kde_intensity_km2(
        queries, np.vstack([pois, pois]), bandwidth_m=h, kernel=kernel
    )

    assert intensity_1x.shape == (len(queries),)
    assert np.all(np.isfinite(intensity_1x))
    assert np.all(intensity_1x >= 0.0)
    assert np.any(intensity_1x > 0.0)

    # Exact linearity proof: doubling POIs produces exact 2.0x intensity
    np.testing.assert_allclose(intensity_2x, 2.0 * intensity_1x, rtol=1e-12, atol=1e-12)

    # Empty POI array returns exact zeros
    empty_out = compute_kde_intensity_km2(
        queries, np.empty((0, 2), dtype=float), bandwidth_m=h, kernel=kernel
    )
    np.testing.assert_array_equal(empty_out, np.zeros(len(queries), dtype=float))


def test_kde_single_point_exact_analytical_peaks() -> None:
    """Single-point Gaussian peak at d=0 equals 1e6 / (2*pi*h^2) and quartic equals 3e6 / (pi*h^2)."""
    single_poi = np.array([[5000.0, 6000.0]], dtype=float)
    query_at_poi = np.array([[5000.0, 6000.0]], dtype=float)
    h = 300.0

    g_peak = compute_kde_intensity_km2(query_at_poi, single_poi, bandwidth_m=h, kernel="gaussian")
    expected_gaussian = 1e6 / (2.0 * math.pi * h * h)
    np.testing.assert_allclose(g_peak, [expected_gaussian], rtol=1e-12, atol=1e-12)

    q_peak = compute_kde_intensity_km2(query_at_poi, single_poi, bandwidth_m=h, kernel="quartic")
    expected_quartic = 3e6 / (math.pi * h * h)
    np.testing.assert_allclose(q_peak, [expected_quartic], rtol=1e-12, atol=1e-12)


def test_edge_effect_buffer_contributes_to_border_kde() -> None:
    """Exterior POIs inside the edge buffer strictly increase KDE intensity at city border points."""
    ds = load_newcastle_demo_dataset()
    city_poly = ds.city_metric.geometry.union_all()
    categories = ["primary_roads", "commercial", "parks_green", "water_bodies"]

    buffered_catalog = load_poi_catalog(
        ds.city_metric, categories=categories, margin_m=3500.0, use_osm=False
    )

    # Verify exterior POIs exist outside city_metric and build a strictly interior-clipped catalog
    clipped_catalog: dict[str, gpd.GeoDataFrame] = {}
    exterior_points_by_cat: dict[str, np.ndarray] = {}
    for cat in categories:
        gdf = buffered_catalog[cat]
        inside_mask = shapely.covers(city_poly, gdf.geometry.to_numpy())
        ext_gdf = gdf.loc[~inside_mask]
        assert len(ext_gdf) > 0, f"Expected exterior buffer POIs for category '{cat}'"
        exterior_points_by_cat[cat] = ext_gdf[["x", "y"]].to_numpy(dtype=float)
        clipped_catalog[cat] = gdf.loc[inside_mask].copy()

    # Sample border points directly on the city polygon exterior boundary
    boundary = city_poly.boundary
    fracs = np.linspace(0.0, 1.0, 48, endpoint=False)
    border_pts = [boundary.interpolate(f, normalized=True) for f in fracs]
    border_coords = np.array([[p.x, p.y] for p in border_pts], dtype=float)

    kde_buffered = compute_kde_feature_matrix(
        border_coords, buffered_catalog, categories=categories, bandwidth_m=1000.0, kernel="gaussian"
    )
    kde_clipped = compute_kde_feature_matrix(
        border_coords, clipped_catalog, categories=categories, bandwidth_m=1000.0, kernel="gaussian"
    )

    # Buffered KDE is >= clipped KDE everywhere on the boundary, and strictly greater where
    # exterior POIs lie within kernel reach
    diff = kde_buffered.to_numpy() - kde_clipped.to_numpy()
    assert np.all(diff >= -1e-12)
    for col in kde_buffered.columns:
        col_diff = kde_buffered[col].to_numpy() - kde_clipped[col].to_numpy()
        assert float(np.max(col_diff)) > 1e-3, (
            f"Exterior buffer failed to increase border KDE for {col} (max diff={np.max(col_diff)})"
        )


def test_compute_cell_count_features_and_boundary_fallback() -> None:
    """Cell-count sjoin maintains unique sensor alignment, count_<cat> columns, and boundary warnings."""
    ds = load_newcastle_demo_dataset()
    res_m = 750.0
    grid = build_metric_grid(ds.city_metric, resolution_m=res_m)
    categories = ["primary_roads", "bus_stops", "commercial"]
    catalog = load_poi_catalog(ds.city_metric, categories=categories, margin_m=3500.0, use_osm=False)

    # Append a deliberate out-of-grid boundary sensor slightly outside the city polygon
    minx, miny, maxx, maxy = ds.city_metric.geometry.union_all().bounds
    outside_sensor = gpd.GeoDataFrame(
        {"lon": [-1.71], "lat": [54.97], "x": [minx - 300.0], "y": [0.5 * (miny + maxy)]},
        geometry=[Point(minx - 300.0, 0.5 * (miny + maxy))],
        index=["OUTSIDE_BOUNDARY_SENSOR"],
        crs=ds.sensors_metric.crs,
    )
    sensors_with_outside = gpd.GeoDataFrame(
        gpd.pd.concat([ds.sensors_metric[["lon", "lat", "x", "y", "geometry"]], outside_sensor]),
        crs=ds.sensors_metric.crs,
    )

    sensor_df, grid_df, warnings_out = compute_cell_count_features(
        sensor_gdf_metric=sensors_with_outside,
        grid_gdf_metric=grid,
        poi_catalog=catalog,
        categories=categories,
        resolution_m=res_m,
    )

    expected_cols = [f"count_{c}" for c in categories]
    assert list(sensor_df.columns) == expected_cols
    assert list(grid_df.columns) == expected_cols
    assert len(sensor_df) == len(sensors_with_outside)
    assert len(grid_df) == len(grid)
    assert sensor_df.index.is_unique
    assert not sensor_df.isna().any().any()
    assert not grid_df.isna().any().any()
    assert np.all(sensor_df.to_numpy(dtype=float) >= 0.0)
    assert np.all(grid_df.to_numpy(dtype=float) >= 0.0)

    # Boundary sensor triggers warning and nearest-cell fallback
    assert len(warnings_out) >= 1
    assert any("fallback" in w.lower() or "outside" in w.lower() for w in warnings_out)


def test_generate_fake_poi_catalog_rotate_shift_isometry_and_toroidal_shift() -> None:
    """Spatial Placebo preserves point counts and pairwise distances (rotate_shift) while shifting positions."""
    ds = load_newcastle_demo_dataset()
    categories = ["primary_roads", "traffic_signals", "commercial"]
    catalog = load_poi_catalog(ds.city_metric, categories=categories, margin_m=3500.0, use_osm=False)
    bounds = tuple(float(v) for v in ds.city_metric.geometry.union_all().bounds)

    # 1. rotate_shift: strict Euclidean isometry (preserves counts & exact sorted pairwise distances)
    fake_rot = generate_fake_poi_catalog(catalog, bounds, method="rotate_shift", seed=42)
    assert set(fake_rot.keys()) == set(catalog.keys())
    for cat in categories:
        orig_xy = catalog[cat][["x", "y"]].to_numpy(dtype=float)
        rot_xy = fake_rot[cat][["x", "y"]].to_numpy(dtype=float)
        assert len(rot_xy) == len(orig_xy)

        # Coordinates genuinely shifted away from originals
        displacements = np.hypot(rot_xy[:, 0] - orig_xy[:, 0], rot_xy[:, 1] - orig_xy[:, 1])
        assert float(np.median(displacements)) > 500.0

        # Exact sorted pairwise distance matrix preserved (rigid Euclidean isometry)
        orig_pw = np.sort(pdist(orig_xy))
        rot_pw = np.sort(pdist(rot_xy))
        np.testing.assert_allclose(rot_pw, orig_pw, rtol=1e-9, atol=1e-6)

    # 2. toroidal_shift: preserves exact point counts while shifting coordinates
    fake_tor = generate_fake_poi_catalog(catalog, bounds, method="toroidal_shift", seed=42)
    assert set(fake_tor.keys()) == set(catalog.keys())
    for cat in categories:
        orig_xy = catalog[cat][["x", "y"]].to_numpy(dtype=float)
        tor_xy = fake_tor[cat][["x", "y"]].to_numpy(dtype=float)
        assert len(tor_xy) == len(orig_xy)
        displacements = np.hypot(tor_xy[:, 0] - orig_xy[:, 0], tor_xy[:, 1] - orig_xy[:, 1])
        assert float(np.median(displacements)) > 500.0


def test_check_geo_degrees_of_freedom_thresholds() -> None:
    """Degrees-of-freedom check warns iff n_categories / n_sensors > 0.20."""
    warns_high = check_geo_degrees_of_freedom(n_categories=6, n_sensors=20)
    assert len(warns_high) == 1
    assert "20%" in warns_high[0]

    warns_exact_boundary = check_geo_degrees_of_freedom(n_categories=4, n_sensors=20)
    assert warns_exact_boundary == []

    warns_safe = check_geo_degrees_of_freedom(n_categories=4, n_sensors=38)
    assert warns_safe == []


@pytest.mark.parametrize("strategy", ["loso", "spatial_block"])
def test_strict_nested_bandwidth_cv_zero_leakage_perturbation_proof(
    strategy: CVStrategy,
) -> None:
    """Perturbing a held-out test sensor's y by +1e5 has ZERO effect on nested bandwidth or OOF prediction."""
    ds = load_newcastle_demo_dataset()
    target_df, _ = ds.filter_samples("NO2", timestamp=None, remove_outliers=True)
    # Use a deterministic 18-sensor subset for fast LOSO + SpatialBlockCV nested testing
    sub = target_df.iloc[:18].reset_index(drop=True)
    coords = sub[["x", "y"]].to_numpy(dtype=float)
    y = sub["Value"].to_numpy(dtype=float)
    names = sub["Sensor Name"].to_numpy(dtype=str)

    categories = ["primary_roads", "traffic_signals", "commercial"]
    poi_catalog = load_poi_catalog(
        ds.city_metric, categories=categories, margin_m=3500.0, use_osm=False
    )
    bandwidths = [100.0, 300.0, 1000.0]
    n_splits = 4
    model_kwargs = {"k_neighbors": 5, "n_estimators": 30, "random_state": 42}

    bws_base: list[float] = []
    _, oof_base, _, _ = evaluate_model_cv(
        model_name="rfsi",
        coords_metric=coords,
        X_urban=None,
        y=y,
        sensor_names=names,
        strategy=strategy,
        n_splits=n_splits,
        model_kwargs=model_kwargs,
        random_state=42,
        kde_poi_catalog=poi_catalog,
        kde_categories=categories,
        kde_bandwidths_m=bandwidths,
        kde_kernel="gaussian",
        tune_bandwidth_nested=True,
        fold_bandwidths_out=bws_base,
    )

    splits = list(
        iter_spatial_splits(names, coords, strategy=strategy, n_splits=n_splits, random_state=42)
    )
    target_idx = 5
    matching = [(fi, test_idx) for fi, (_, test_idx) in enumerate(splits) if target_idx in test_idx]
    assert len(matching) == 1
    fold_idx, target_fold_test_idx = matching[0]

    # Inject massive +1e5 perturbation on the held-out sensor
    y_pert = y.copy()
    y_pert[target_idx] += 1e5

    bws_pert: list[float] = []
    _, oof_pert, _, _ = evaluate_model_cv(
        model_name="rfsi",
        coords_metric=coords,
        X_urban=None,
        y=y_pert,
        sensor_names=names,
        strategy=strategy,
        n_splits=n_splits,
        model_kwargs=model_kwargs,
        random_state=42,
        kde_poi_catalog=poi_catalog,
        kde_categories=categories,
        kde_bandwidths_m=bandwidths,
        kde_kernel="gaussian",
        tune_bandwidth_nested=True,
        fold_bandwidths_out=bws_pert,
    )

    # Zero leakage: both inner-selected bandwidth and OOF predictions for the test fold are identical
    assert bws_base[fold_idx] == bws_pert[fold_idx], (
        f"Nested bandwidth selection leaked outer test sensor under {strategy}: "
        f"{bws_base[fold_idx]} vs {bws_pert[fold_idx]}"
    )
    np.testing.assert_allclose(
        oof_base[target_fold_test_idx],
        oof_pert[target_fold_test_idx],
        rtol=0.0,
        atol=1e-12,
        err_msg=f"Nested KDE CV leaked test sensor target under {strategy}!",
    )
    assert oof_base[target_idx] == oof_pert[target_idx]


def test_full_geo_ablation_e2e_and_real_kde_beats_fake_map_placebo() -> None:
    """Full 4-way geo ablation verifies real KDE beats fake-map placebo on coupled Newcastle NO2."""
    ds = load_newcastle_demo_dataset()
    spec = ExperimentSpec(
        dataset_id=ds.dataset_id,
        target_variable="NO2",
        models=["rfsi", "regression_kriging"],
        cv_strategy="spatial_block",
        n_splits=5,
        geo_feature_mode="kde",
        kde_kernel="gaussian",
        kde_bandwidths_m=[100.0, 300.0, 1000.0],
        tune_bandwidth_nested=True,
        run_geo_ablation=True,
        fake_map_method="rotate_shift",
        n_fake_map_replicates=3,
        grid_resolution_m=1000.0,
        suggest_new_sensors=3,
        random_state=42,
    )
    res = run_experiment(ds, spec)

    # Selected bandwidth must be one of the candidate bandwidths
    assert res.selected_bandwidth_m in spec.kde_bandwidths_m

    # Grid KDE layers must match kde_layer_names and align with grid_predictions
    assert len(res.kde_layer_names) > 0
    assert list(res.grid_kde_layers.keys()) == res.kde_layer_names
    for cat, vals in res.grid_kde_layers.items():
        assert len(vals) == len(res.grid_predictions), f"Length mismatch for KDE layer {cat}"
        assert all(np.isfinite(v) and v >= 0.0 for v in vals)

    # Geo ablation contains all 4 controlled modes
    by_mode = {row.geo_mode: row for row in res.geo_ablation}
    assert set(by_mode.keys()) == {"none", "cell_count", "kde", "fake_map_control"}

    none_row = by_mode["none"]
    fake_row = by_mode["fake_map_control"]
    kde_row = by_mode["kde"]

    assert fake_row.rmse_std is not None and fake_row.rmse_std >= 0.0
    assert kde_row.selected_bandwidth_m in spec.kde_bandwidths_m

    # Verify exact arithmetic consistency of delta_rmse_vs_none and delta_rmse_vs_fake_map
    for row in res.geo_ablation:
        assert row.delta_rmse_vs_none is not None
        assert row.delta_rmse_vs_fake_map is not None
        assert abs(row.delta_rmse_vs_none - (row.rmse - none_row.rmse)) <= 5e-4
        assert abs(row.delta_rmse_vs_fake_map - (row.rmse - fake_row.rmse)) <= 5e-4

    # Real KDE outperforms spatially autocorrelated Fake Map Placebo on coupled Newcastle NO2
    assert kde_row.delta_rmse_vs_fake_map is not None
    assert kde_row.delta_rmse_vs_fake_map < 0.0, (
        f"Expected real KDE (RMSE={kde_row.rmse}) to beat Fake Map Placebo "
        f"(RMSE={fake_row.rmse} ± {fake_row.rmse_std}), got delta={kde_row.delta_rmse_vs_fake_map}"
    )
