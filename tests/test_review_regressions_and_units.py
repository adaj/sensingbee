"""Focused unit and regression tests locking down all P0, P1, and key P2 review fixes."""

from __future__ import annotations

import importlib.util
import inspect
import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient
from pydantic import ValidationError
from pyproj import CRS
import shapely
from shapely.geometry import Point, Polygon

from sensingbee.api import app as api_app
from sensingbee.api.store import DEMO_DATASET_ID, ExperimentStore
from sensingbee.dataset import (
    SensorDataset,
    detect_outliers_mask,
    load_newcastle_demo_dataset,
)
from sensingbee.evaluation import (
    _filter_aux_for_fold,
    compute_morans_i,
    evaluate_model_cv,
    iter_spatial_splits,
    run_sparsity_stress_test,
)
from sensingbee.features import (
    SpatialNeighborTransformer,
    _query_k_neighbors_vectorized,
)
from sensingbee.geo import (
    URBAN_FEATURE_COLUMNS,
    build_buffered_city_polygon,
    build_metric_grid,
    ensure_metric_crs,
    extract_urban_features,
    points_from_lonlat,
)
from sensingbee.kde import (
    apply_temporal_interactions,
    compute_cell_count_features,
    compute_kde_feature_matrix,
    generate_fake_poi_catalog,
    load_poi_catalog,
    select_bandwidth_nested_cv,
)
from sensingbee.models import (
    IDWInterpolator,
    OrdinaryKrigingInterpolator,
    RegressionKrigingInterpolator,
    RFSIInterpolator,
    create_model,
)
from sensingbee.pipeline import run_experiment
from sensingbee.placement import recommend_new_sensors
from sensingbee.schemas import (
    DatasetSummary,
    DatasetUploadRequest,
    ExperimentResult,
    ExperimentSpec,
    GridCellPrediction,
)
from sensingbee.uncertainty import AreaOfApplicability, SplitConformalCalibrator


# =============================================================================
# 1. Schemas (P0-2, P0-5, P2-2)
# =============================================================================


@pytest.mark.parametrize(
    "bad_bws",
    [
        [],
        [float("nan")],
        [float("inf")],
        [float("-inf")],
        [-5.0],
        [0.0],
        [200_000.0],
        [100.0, float("nan")],
    ],
)
def test_schema_kde_bandwidths_rejects_invalid_values(bad_bws: list[float]) -> None:
    with pytest.raises(ValidationError):
        ExperimentSpec(
            dataset_id="ds",
            target_variable="NO2",
            kde_bandwidths_m=bad_bws,
        )


def test_schema_kde_bandwidths_normalizes_sorted_unique() -> None:
    spec = ExperimentSpec(
        dataset_id="ds",
        target_variable="NO2",
        kde_bandwidths_m=[1000.0, 100.0, 300.0, 100.0],
    )
    assert spec.kde_bandwidths_m == [100.0, 300.0, 1000.0]


@pytest.mark.parametrize(
    "bad_fracs",
    [
        [],
        [0.0],
        [-0.25],
        [1.5],
        [float("nan")],
        [float("inf")],
        [1.0, float("nan")],
    ],
)
def test_schema_sparsity_fractions_rejects_invalid_values(bad_fracs: list[float]) -> None:
    with pytest.raises(ValidationError):
        ExperimentSpec(
            dataset_id="ds",
            target_variable="NO2",
            sparsity_fractions=bad_fracs,
        )


def test_schema_sparsity_fractions_sorts_uniquely_descending() -> None:
    spec = ExperimentSpec(
        dataset_id="ds",
        target_variable="NO2",
        sparsity_fractions=[0.25, 1.0, 0.5, 0.5, 0.75],
    )
    assert spec.sparsity_fractions == [1.0, 0.75, 0.5, 0.25]


def test_schema_models_deduplicates_preserving_order() -> None:
    spec = ExperimentSpec(
        dataset_id="ds",
        target_variable="NO2",
        models=["rfsi", "idw", "rfsi", "ordinary_kriging", "idw"],
    )
    assert spec.models == ["rfsi", "idw", "ordinary_kriging"]

    with pytest.raises(ValidationError):
        ExperimentSpec(dataset_id="ds", target_variable="NO2", models=[])


def test_schema_upload_resample_freq_allowlist() -> None:
    for bad in ("1ms", "1s", "5s", "100us", "invalid"):
        with pytest.raises(ValidationError):
            DatasetUploadRequest(
                name="Test",
                samples_csv="Variable,Sensor Name,Timestamp,Value\nNO2,S1,2024-01-01,10\n",
                resample_freq=bad,
            )

    for good in ("D", "h", "6h", "W", "15min"):
        req = DatasetUploadRequest(
            name="Test",
            samples_csv="Variable,Sensor Name,Timestamp,Value\nNO2,S1,2024-01-01,10\n",
            resample_freq=good,
        )
        assert req.resample_freq == good

    blank = DatasetUploadRequest(
        name="Test",
        samples_csv="Variable,Sensor Name,Timestamp,Value\nNO2,S1,2024-01-01,10\n",
        resample_freq="   ",
    )
    assert blank.resample_freq is None


# =============================================================================
# 2. Features (P0-1, P1-1, P1-2, P2-6)
# =============================================================================


def test_features_single_ref_exclude_self_finite_and_models_succeed() -> None:
    """n_ref == 1 with exclude_self=True yields finite distances (no inf) and never crashes RFSI/RK."""
    from scipy.spatial import cKDTree

    ref_coords = np.array([[1000.0, 2000.0]], dtype=float)
    ref_vals = np.array([42.0], dtype=float)
    q_coords = np.array([[1000.0, 2000.0], [1300.0, 2400.0]], dtype=float)

    dists, vals = _query_k_neighbors_vectorized(
        tree=cKDTree(ref_coords),
        ref_coords=ref_coords,
        ref_values=ref_vals,
        query_coords=q_coords,
        k_target=3,
        exclude_self=True,
    )
    assert np.all(np.isfinite(dists))
    assert np.all(np.isfinite(vals))
    np.testing.assert_allclose(dists[0], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(dists[1], [500.0, 500.0, 500.0])
    np.testing.assert_allclose(vals, 42.0)

    # End-to-end RFSI and RegressionKriging with a 1-sensor auxiliary variable
    coords = np.array(
        [[0.0, 0.0], [500.0, 0.0], [0.0, 500.0], [500.0, 500.0], [250.0, 250.0]]
    )
    y = np.array([10.0, 20.0, 15.0, 25.0, 18.0])
    single_aux = {"CO": (np.array([[0.0, 0.0]]), np.array([0.8]))}

    for model in (
        RFSIInterpolator(k_neighbors=3, n_estimators=15, random_state=42),
        RegressionKrigingInterpolator(k_neighbors=3, n_estimators=15, random_state=42),
    ):
        model.fit(coords, None, y, aux_data=single_aux)
        preds = model.predict(coords)
        assert np.all(np.isfinite(preds))


def test_features_colocated_sensors_ge_k_query_no_self_leakage() -> None:
    """With >= k_query coincident reference sensors, exclude_self never leaks zero-distance matches."""
    from scipy.spatial import cKDTree

    ref_coords = np.array(
        [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [100.0, 0.0]], dtype=float
    )
    ref_vals = np.array([10.0, 20.0, 30.0, 99.0], dtype=float)
    q_coords = np.array([[0.0, 0.0]], dtype=float)

    dists, vals = _query_k_neighbors_vectorized(
        tree=cKDTree(ref_coords),
        ref_coords=ref_coords,
        ref_values=ref_vals,
        query_coords=q_coords,
        k_target=2,
        exclude_self=True,
    )
    np.testing.assert_allclose(dists, [[100.0, 100.0]])
    np.testing.assert_allclose(vals, [[99.0, 99.0]])

    # Degenerate all-points-colocated fallback must remain finite (no inf)
    all_same = np.zeros((3, 2), dtype=float)
    d_all, v_all = _query_k_neighbors_vectorized(
        tree=cKDTree(all_same),
        ref_coords=all_same,
        ref_values=np.array([10.0, 20.0, 30.0]),
        query_coords=q_coords,
        k_target=2,
        exclude_self=True,
    )
    assert np.all(np.isfinite(d_all))
    np.testing.assert_allclose(v_all, [[20.0, 20.0]])


def test_features_idw_averages_coincident_and_disambiguates_aux_names() -> None:
    coords = np.array(
        [[0.0, 0.0], [0.0, 0.0], [500.0, 0.0], [0.0, 500.0]], dtype=float
    )
    y = np.array([10.0, 50.0, 20.0, 30.0], dtype=float)
    aux_coords = {
        "PM2.5": np.array([[100.0, 0.0], [400.0, 0.0]]),
        "PM25": np.array([[200.0, 0.0], [600.0, 0.0]]),
    }
    aux_vals = {
        "PM2.5": np.array([5.0, 15.0]),
        "PM25": np.array([50.0, 150.0]),
    }

    tf = SpatialNeighborTransformer(k_neighbors=3, idw_power=2.0)
    with pytest.raises(RuntimeError):
        tf.get_feature_names_out()
    with pytest.raises(RuntimeError):
        tf.transform(coords)

    tf.fit(coords, y_target=y, aux_coords_by_var=aux_coords, aux_values_by_var=aux_vals)
    cols = tf.get_feature_names_out()
    assert len(cols) == len(set(cols)), f"Duplicate feature names produced: {cols}"
    assert "aux_pm25_idw" in cols
    assert "aux_pm25_2_idw" in cols

    out = tf.transform(np.array([[0.0, 0.0]]), query_is_train=False)
    # Coincident zero-distance target observations (10, 50) averaged cleanly to 30.0
    assert out["idw_val"].iloc[0] == pytest.approx(30.0, abs=1e-9)
    # Colliding aux names retain independent values (not overwritten)
    assert out["aux_pm25_idw"].iloc[0] != pytest.approx(out["aux_pm25_2_idw"].iloc[0])


# =============================================================================
# 3. Models (P1-1, P2-2, P2-4)
# =============================================================================


def test_idw_unfitted_coincident_average_and_single_point() -> None:
    idw = IDWInterpolator(power=2.0, k_neighbors=4)
    with pytest.raises(RuntimeError):
        idw.predict(np.array([[0.0, 0.0]]))
    with pytest.raises(ValueError):
        idw.fit(np.empty((0, 2)), None, np.empty(0))

    # Single training point returns exact value everywhere
    idw.fit(np.array([[10.0, 20.0]]), None, np.array([7.5]))
    np.testing.assert_allclose(idw.predict(np.array([[0.0, 0.0], [999.0, 999.0]])), [7.5, 7.5])

    # Coincident training points average cleanly instead of picking first arbitrary match
    coords = np.array([[0.0, 0.0], [0.0, 0.0], [1000.0, 0.0], [0.0, 1000.0]])
    y = np.array([10.0, 50.0, 30.0, 30.0])
    idw.fit(coords, None, y)
    pred_at_zero = idw.predict(np.array([[0.0, 0.0]]))[0]
    assert pred_at_zero == pytest.approx(30.0, abs=1e-9)


def test_ordinary_kriging_coincident_smoothness_constant_and_convergence() -> None:
    ok_unfit = OrdinaryKrigingInterpolator()
    with pytest.raises(RuntimeError):
        ok_unfit.predict_with_std(np.array([[0.0, 0.0]]))
    with pytest.raises(ValueError):
        OrdinaryKrigingInterpolator(variogram_model="invalid")  # type: ignore[arg-type]

    # Constant y handled gracefully with zero std and variogram_fit_converged_ == False
    coords_small = np.array([[0.0, 0.0], [100.0, 0.0], [0.0, 100.0], [100.0, 100.0]])
    ok_const = OrdinaryKrigingInterpolator().fit(coords_small, None, np.full(4, 15.0))
    assert ok_const.is_constant_ is True
    assert ok_const.variogram_fit_converged_ is False
    cp, cs = ok_const.predict_with_std(np.array([[50.0, 50.0]]))
    np.testing.assert_allclose(cp, [15.0])
    np.testing.assert_allclose(cs, [0.0])

    # Coincident sensors with nugget: smooth continuity near (0, 0), no jump to 10.0
    rng = np.random.default_rng(7)
    ring_angles = np.linspace(0.0, 2.0 * np.pi, 18, endpoint=False)
    ring_xy = np.column_stack([1500.0 * np.cos(ring_angles), 1500.0 * np.sin(ring_angles)])
    coords = np.vstack([[[0.0, 0.0], [0.0, 0.0]], ring_xy])
    y = np.concatenate([[10.0, 50.0], 30.0 + 4.0 * np.cos(ring_angles) + rng.normal(0.0, 0.5, 18)])

    ok = OrdinaryKrigingInterpolator(variogram_model="spherical", k_neighbors=16).fit(
        coords, None, y
    )
    assert isinstance(ok.variogram_fit_converged_, bool)
    # Force explicit positive nugget to test nugget-consistent smoothness at coincident sensors
    ok.nugget_ = 10.0
    ok.partial_sill_ = 40.0
    p_near, s_near = ok.predict_with_std(np.array([[0.0, 0.0], [1.0, 0.0]]))
    assert abs(p_near[0] - p_near[1]) < 0.25, f"Discontinuous jump at coincident site: {p_near}"
    assert p_near[0] == pytest.approx(30.0, abs=1.5)
    assert s_near[0] > 0.0

    # When nugget == 0 (noiseless), exact interpolation averages coincident replicates with std=0
    ok.nugget_ = 0.0
    p_exact, s_exact = ok.predict_with_std(np.array([[0.0, 0.0]]))
    assert p_exact[0] == pytest.approx(30.0, abs=1e-9)
    assert s_exact[0] == pytest.approx(0.0, abs=1e-9)


def test_create_model_ordinary_kriging_k_neighbors_floor_and_unknown_error() -> None:
    ok = create_model("ordinary_kriging", k_neighbors=6)
    assert isinstance(ok, OrdinaryKrigingInterpolator)
    assert ok.k_neighbors >= 16

    ok_large = create_model("ordinary_kriging", k_neighbors=24)
    assert isinstance(ok_large, OrdinaryKrigingInterpolator)
    assert ok_large.k_neighbors == 24

    with pytest.raises(ValueError, match="Unknown model"):
        create_model("nonexistent_model")  # type: ignore[arg-type]


# =============================================================================
# 4. Geo (P0-5, P1-8, P2-4)
# =============================================================================


def test_ensure_metric_crs_reprojects_feet_and_web_mercator() -> None:
    # EPSG:2263 (NY State Plane in US survey feet) -> must reproject to metric UTM (EPSG:32618)
    nyc_wgs = gpd.GeoDataFrame(
        {"id": [1, 2]},
        geometry=[Point(-73.9857, 40.7484), Point(-73.9757, 40.7484)],
        crs="EPSG:4326",
    )
    nyc_feet = nyc_wgs.to_crs("EPSG:2263")
    proj_nyc, crs_nyc = ensure_metric_crs(nyc_feet)
    assert crs_nyc != "EPSG:2263"
    assert CRS.from_user_input(crs_nyc).is_projected
    assert CRS.from_user_input(crs_nyc).axis_info[0].unit_name.lower() in {"metre", "meter"}
    assert crs_nyc == "EPSG:32618"
    dist_nyc = float(proj_nyc.geometry.iloc[0].distance(proj_nyc.geometry.iloc[1]))
    assert 700.0 < dist_nyc < 1000.0  # ~843 m, not ~2765 ft

    # EPSG:3857 (Web Mercator, distorted 1.74x at 55N) -> must reproject to EPSG:32630
    ncl_3857 = gpd.GeoDataFrame(
        {"id": [1, 2]},
        geometry=[Point(-1.6178, 54.9783), Point(-1.6080, 54.9690)],
        crs="EPSG:4326",
    ).to_crs("EPSG:3857")
    proj_ncl, crs_ncl = ensure_metric_crs(ncl_3857)
    assert crs_ncl == "EPSG:32630"
    dist_ncl = float(proj_ncl.geometry.iloc[0].distance(proj_ncl.geometry.iloc[1]))
    assert 900.0 < dist_ncl < 1600.0


def test_build_metric_grid_max_cells_and_geo_helpers() -> None:
    ds = load_newcastle_demo_dataset()
    with pytest.raises(ValueError, match="max_cells"):
        build_metric_grid(ds.city_metric, resolution_m=500.0, max_cells=5)

    empty_gdf = gpd.GeoDataFrame({"name": []}, geometry=[], crs="EPSG:4326")
    with pytest.raises(ValueError):
        build_metric_grid(empty_gdf, resolution_m=500.0)
    with pytest.raises(ValueError):
        build_buffered_city_polygon(empty_gdf)

    # extract_urban_features handles empty point GeoDataFrame cleanly
    empty_feats = extract_urban_features(empty_gdf, ds.city_metric, use_osm=False)
    assert list(empty_feats.columns) == list(URBAN_FEATURE_COLUMNS)
    assert len(empty_feats) == 0

    # build_buffered_city_polygon and points_from_lonlat
    pts = points_from_lonlat(np.array([-1.62, -1.60, -1.61]), np.array([54.97, 54.97, 54.99]))
    sensors_gdf = gpd.GeoDataFrame({"id": [0, 1, 2]}, geometry=pts, crs="EPSG:4326")
    hull = build_buffered_city_polygon(sensors_gdf, min_buffer_m=500.0)
    assert hull.crs.to_string() == "EPSG:4326"
    assert bool(sensors_gdf.geometry.apply(hull.geometry.iloc[0].covers).all())


# =============================================================================
# 5. KDE & Placebo (P1-4, P1-5, P1-10, P2-3)
# =============================================================================


def test_toroidal_shift_preserves_exterior_buffer_and_interior_density() -> None:
    """toroidal_shift wraps across full buffered POI extent without 1.6x interior inflation."""
    ds = load_newcastle_demo_dataset()
    city_poly = ds.city_metric.geometry.union_all()
    bounds = tuple(float(v) for v in city_poly.bounds)
    minx, miny, maxx, maxy = bounds

    catalog = load_poi_catalog(
        ds.city_metric, categories=["primary_roads", "commercial"], margin_m=3500.0, use_osm=False
    )
    fake = generate_fake_poi_catalog(catalog, bounds, method="toroidal_shift", seed=42)

    for cat in ("primary_roads", "commercial"):
        orig_xy = catalog[cat][["x", "y"]].to_numpy(dtype=float)
        fake_xy = fake[cat][["x", "y"]].to_numpy(dtype=float)
        assert len(fake_xy) == len(orig_xy)

        in_box_orig = (
            (orig_xy[:, 0] >= minx)
            & (orig_xy[:, 0] <= maxx)
            & (orig_xy[:, 1] >= miny)
            & (orig_xy[:, 1] <= maxy)
        )
        in_box_fake = (
            (fake_xy[:, 0] >= minx)
            & (fake_xy[:, 0] <= maxx)
            & (fake_xy[:, 1] >= miny)
            & (fake_xy[:, 1] <= maxy)
        )
        # Exterior buffer POIs remain outside the unbuffered city box
        assert int(np.sum(~in_box_fake)) > 0, f"toroidal_shift collapsed exterior buffer for {cat}"
        # Interior density is NOT inflated 1.6x (remains strictly below total POI count)
        assert int(np.sum(in_box_fake)) < len(fake_xy)
        assert int(np.sum(in_box_fake)) <= int(1.35 * max(1, int(np.sum(in_box_orig))))


def test_kde_and_cell_count_empty_categories_and_shared_border_pois() -> None:
    ds = load_newcastle_demo_dataset()
    grid = build_metric_grid(ds.city_metric, resolution_m=1000.0)
    catalog = load_poi_catalog(ds.city_metric, categories=["primary_roads"], margin_m=1500.0)

    # Empty categories=[] must preserve row count and never crash
    q_coords = grid[["x", "y"]].to_numpy(dtype=float)[:5]
    kde_empty = compute_kde_feature_matrix(q_coords, catalog, categories=[], bandwidth_m=300.0)
    assert kde_empty.shape == (5, 0)

    s_empty, g_empty, w_empty = compute_cell_count_features(
        ds.sensors_metric.iloc[:4], grid, catalog, categories=[], resolution_m=1000.0
    )
    assert s_empty.shape == (4, 0)
    assert g_empty.shape == (len(grid), 0)
    assert w_empty == []

    # POI placed exactly on the shared edge between two adjacent square cells must be counted ONCE
    res_m = 500.0
    two_cells = gpd.GeoDataFrame(
        {"cell_id": [0, 1], "x": [0.0, 500.0], "y": [0.0, 0.0]},
        geometry=[Point(0.0, 0.0), Point(500.0, 0.0)],
        crs="EPSG:32630",
    )
    one_sensor = gpd.GeoDataFrame(
        {"x": [0.0], "y": [0.0]}, geometry=[Point(0.0, 0.0)], crs="EPSG:32630"
    )
    shared_edge_poi = gpd.GeoDataFrame(
        {"category": ["edge_poi"], "x": [250.0], "y": [0.0]},
        geometry=[Point(250.0, 0.0)],
        crs="EPSG:32630",
    )
    _, g_counts, _ = compute_cell_count_features(
        one_sensor,
        two_cells,
        poi_catalog={"edge_poi": shared_edge_poi},
        categories=["edge_poi"],
        resolution_m=res_m,
    )
    assert float(g_counts["count_edge_poi"].sum()) == pytest.approx(1.0)


def test_select_bandwidth_nested_cv_single_sensor_and_temporal_interactions() -> None:
    ds = load_newcastle_demo_dataset()
    catalog = load_poi_catalog(ds.city_metric, categories=["primary_roads"], margin_m=1500.0)
    coords = np.tile([588000.0, 6093000.0], (5, 1))
    y = np.array([10.0, 12.0, 14.0, 16.0, 18.0])
    same_sensor = np.array(["ONLY_ONE"] * 5)

    bw = select_bandwidth_nested_cv(
        coords_metric=coords,
        y=y,
        sensor_names=same_sensor,
        poi_catalog=catalog,
        categories=["primary_roads"],
        bandwidths_m=[100.0, 300.0, 1000.0],
        strategy="loso",
    )
    assert bw in {100.0, 300.0, 1000.0}

    # apply_temporal_interactions adds BOTH sin_dow and cos_dow (plus sin_hour, cos_hour)
    base_df = pd.DataFrame({"kde_primary_roads_km2": [10.0, 20.0]})
    ts_str = "2024-03-14T15:00:00"
    inter = apply_temporal_interactions(base_df, ts_str)
    assert inter is not None
    expected_suffixes = ["_x_sin_hour", "_x_cos_hour", "_x_sin_dow", "_x_cos_dow"]
    for suf in expected_suffixes:
        assert f"kde_primary_roads_km2{suf}" in inter.columns

    ts = pd.Timestamp(ts_str)
    np.testing.assert_allclose(
        inter["kde_primary_roads_km2_x_cos_dow"].to_numpy(),
        np.array([10.0, 20.0]) * math.cos(2.0 * math.pi * (ts.dayofweek / 7.0)),
    )

    with pytest.raises(ValueError):
        apply_temporal_interactions(base_df, "")


# =============================================================================
# 6. Uncertainty (P1-6, P1-7)
# =============================================================================


def test_conformal_calibrator_exact_rank_nan_filtering_and_scale_guards() -> None:
    # Exact finite-sample order statistic: scores = [1..19], cl = 0.90 -> ceil(20 * 0.90) = 18 -> 18.0
    y_true = np.zeros(19, dtype=float)
    y_pred = np.arange(1, 20, dtype=float)
    cal = SplitConformalCalibrator(confidence_level=0.90, local_scaling=False).fit(y_true, y_pred)
    assert cal.q_hat_ == pytest.approx(18.0, abs=1e-12)

    # NaN residual is filtered cleanly and does NOT collapse q_hat_ to 0.0
    y_pred_with_nan = np.array([1.0, 2.0, 3.0, float("nan"), 5.0, 6.0])
    cal_nan = SplitConformalCalibrator(confidence_level=0.90, local_scaling=False).fit(
        np.zeros(6), y_pred_with_nan
    )
    assert math.isfinite(cal_nan.q_hat_) and cal_nan.q_hat_ > 0.0

    # All-NaN raises ValueError
    with pytest.raises(ValueError, match="finite"):
        SplitConformalCalibrator(confidence_level=0.90).fit(
            np.array([np.nan, np.nan]), np.array([1.0, 2.0])
        )

    # Mismatched or non-finite scale_proxy raises ValueError
    with pytest.raises(ValueError, match="scale_proxy"):
        SplitConformalCalibrator(confidence_level=0.90, local_scaling=True).fit(
            np.zeros(4), np.ones(4), scale_proxy=np.ones(3)
        )
    cal_sc = SplitConformalCalibrator(confidence_level=0.90, local_scaling=True).fit(
        np.zeros(4), np.array([1.0, 2.0, 3.0, 4.0]), scale_proxy=np.array([100.0, 200.0, 300.0, 400.0])
    )
    with pytest.raises(ValueError, match="non-finite"):
        cal_sc.predict_intervals(np.array([10.0, 11.0]), scale_proxy=np.array([100.0, np.nan]))
    with pytest.raises(ValueError, match="length"):
        cal_sc.predict_intervals(np.array([10.0, 11.0]), scale_proxy=np.array([100.0]))
    with pytest.raises(RuntimeError):
        SplitConformalCalibrator().predict_intervals(np.array([1.0]))


def test_aoa_zero_variance_columns_and_paired_coincident_sensors() -> None:
    """Paired coincident sensors and constant columns do not collapse AoA threshold or explode DI."""
    coords = np.array(
        [
            [0.0, 0.0],
            [0.0, 0.0],
            [2000.0, 0.0],
            [2000.0, 0.0],
            [1000.0, 2000.0],
            [1000.0, 2000.0],
        ],
        dtype=float,
    )
    X_train = pd.DataFrame(
        {
            "const_col": np.zeros(6, dtype=float),
            "signal": [1.0, 1.0, 2.0, 2.0, 3.0, 3.0],
        }
    )
    aoa = AreaOfApplicability(threshold_method="iqr").fit(X_train, coords)
    assert aoa.threshold_ > 0.1, f"Threshold collapsed on paired sensors: {aoa.threshold_}"
    assert aoa.weights_[0] == 0.0

    # Query 10 m from a sensor pair, even with huge value in zero-variance column -> still within AoA
    q_coords = np.array([[10.0, 0.0]], dtype=float)
    q_X = pd.DataFrame({"const_col": [500.0], "signal": [1.05]})
    di, thr, within = aoa.score(q_X, q_coords)
    assert bool(within[0]) is True
    assert di[0] <= thr

    # Mismatched feature columns and non-finite inputs raise ValueError
    with pytest.raises(ValueError, match="Feature count mismatch"):
        aoa.score(pd.DataFrame({"signal": [1.0]}), q_coords)
    with pytest.raises(ValueError, match="non-finite"):
        aoa.score(pd.DataFrame({"const_col": [0.0], "signal": [np.nan]}), q_coords)


# =============================================================================
# 7. Evaluation, Placement & Pipeline (P0-3, P0-4, P1-3, P1-5, P2-3, P2-5)
# =============================================================================


def test_all_coincident_coords_spatial_block_cv_valid_and_finite() -> None:
    """All-coincident sensor coords still produce valid spatial_block folds and finite OOF arrays."""
    n = 6
    coords = np.tile([500.0, 500.0], (n, 1))
    names = np.array([f"S{i}" for i in range(n)], dtype=str)
    y = np.array([10.0, 12.0, 14.0, 16.0, 18.0, 20.0], dtype=float)

    splits = list(iter_spatial_splits(names, coords, strategy="spatial_block", n_splits=3))
    assert len(splits) == 3
    for tr, te in splits:
        assert len(tr) > 0 and len(te) > 0
        assert set(names[tr]).isdisjoint(set(names[te]))

    metrics, oof, lo, hi = evaluate_model_cv(
        "idw", coords, None, y, names, strategy="spatial_block", n_splits=3
    )
    assert np.all(np.isfinite(oof))
    assert np.all(np.isfinite(lo))
    assert np.all(np.isfinite(hi))
    assert np.all(lo <= oof + 1e-9)
    assert np.all(oof <= hi + 1e-9)
    assert math.isfinite(metrics.rmse)


def test_morans_i_coincident_alternating_pairs_and_guards() -> None:
    """Coincident pairs with opposite signs yield exact Moran's I = -1.0 (self excluded)."""
    coords = np.array(
        [
            [0.0, 0.0],
            [0.0, 0.0],
            [5000.0, 0.0],
            [5000.0, 0.0],
            [0.0, 5000.0],
            [0.0, 5000.0],
        ],
        dtype=float,
    )
    residuals = np.array([10.0, -10.0, 10.0, -10.0, 10.0, -10.0], dtype=float)
    mi = compute_morans_i(coords, residuals, k=1)
    assert mi == pytest.approx(-1.0, abs=1e-9)

    assert compute_morans_i(coords, residuals, k=0) is None
    bad_coords = coords.copy()
    bad_coords[0, 0] = np.nan
    assert compute_morans_i(bad_coords, residuals, k=1) is None


def test_filter_aux_preserves_names_and_sparsity_matches_primary_nested_cv() -> None:
    # _filter_aux_for_fold preserves 3-tuples (coords, vals, names)
    aux_in = {
        "Temp": (
            np.array([[0.0, 0.0], [100.0, 0.0], [200.0, 0.0]]),
            np.array([10.0, 11.0, 12.0]),
            np.array(["S0", "S1", "S2"]),
        )
    }
    aux_out = _filter_aux_for_fold(aux_in, {"S1"}, np.array([[100.0, 0.0]]))
    assert aux_out is not None
    assert len(aux_out["Temp"]) == 3
    assert list(aux_out["Temp"][2]) == ["S0", "S2"]

    # Sparsity stress-test at retained_fraction=1.0 with nested KDE matches primary nested CV RMSE
    ds = load_newcastle_demo_dataset()
    spec = ExperimentSpec(
        dataset_id=ds.dataset_id,
        target_variable="NO2",
        models=["rfsi", "idw"],
        cv_strategy="spatial_block",
        n_splits=4,
        geo_feature_mode="kde",
        kde_bandwidths_m=[100.0, 300.0, 1000.0],
        tune_bandwidth_nested=True,
        run_sparsity_stress_test=True,
        sparsity_fractions=[1.0, 0.5],
        grid_resolution_m=1500.0,
        suggest_new_sensors=1,
        random_state=42,
    )
    res = run_experiment(ds, spec)
    primary_by_model = {m.model: m.rmse for m in res.metrics}
    sp_100 = {p.model: p.rmse for p in res.sparsity_curve if p.retained_fraction == 1.0}
    assert set(sp_100.keys()) == {"rfsi", "idw"}
    for m_name, rmse_primary in primary_by_model.items():
        assert sp_100[m_name] == pytest.approx(rmse_primary, abs=1e-4)

    # Direct call with repeated sensor rows verifies unique-sensor subsampling & 2-tuple aux thinning
    coords = np.array(
        [[0.0, 0.0], [1000.0, 0.0], [0.0, 1000.0], [1000.0, 1000.0], [500.0, 500.0], [1500.0, 500.0]]
    )
    coords_dup = np.vstack([coords, coords])
    names_dup = np.array([f"S{i}" for i in range(6)] * 2)
    y_dup = np.array([10.0, 20.0, 15.0, 25.0, 18.0, 22.0] * 2)
    aux_2tuple = {"Temp": (coords.copy(), np.array([5.0, 6.0, 7.0, 8.0, 9.0, 10.0]))}
    pts = run_sparsity_stress_test(
        models=["idw"],
        coords_metric=coords_dup,
        X_urban=None,
        y=y_dup,
        sensor_names=names_dup,
        sparsity_fractions=[1.0, 0.67],
        cv_strategy="spatial_block",
        n_splits=2,
        aux_data=aux_2tuple,
        random_state=42,
    )
    assert len(pts) == 2
    assert pts[0].n_sensors == 6
    assert pts[1].n_sensors == 4


def test_recommend_new_sensors_nan_handling_and_tie_breaking() -> None:
    """NaN widths are ignored and ties break deterministically by (-score, -nearest_sensor_m, cell_id)."""
    sensor_xy = np.array([[0.0, 0.0]], dtype=float)
    # Cell 0: NaN width (must be skipped)
    # Cells 1 & 2: identical distance (3000m) & identical width (10.0) & same AoA -> cell_id=5 beats cell_id=12
    grid_xy = np.array(
        [
            [5000.0, 0.0],  # cell 0 (NaN width)
            [3000.0, 0.0],  # cell_id 12
            [0.0, 3000.0],  # cell_id 5 (same dist, lower cell_id -> must win tie!)
        ],
        dtype=float,
    )
    preds = [
        GridCellPrediction(
            cell_id=1,
            lon=-1.60,
            lat=54.99,
            prediction=20.0,
            lower=15.0,
            upper=25.0,
            interval_width=float("nan"),
            nearest_sensor_m=5000.0,
            di_score=0.5,
            within_aoa=True,
        ),
        GridCellPrediction(
            cell_id=12,
            lon=-1.61,
            lat=54.97,
            prediction=20.0,
            lower=15.0,
            upper=25.0,
            interval_width=10.0,
            nearest_sensor_m=3000.0,
            di_score=0.5,
            within_aoa=True,
        ),
        GridCellPrediction(
            cell_id=5,
            lon=-1.62,
            lat=54.98,
            prediction=20.0,
            lower=15.0,
            upper=25.0,
            interval_width=10.0,
            nearest_sensor_m=3000.0,
            di_score=0.5,
            within_aoa=True,
        ),
    ]
    recs = recommend_new_sensors(preds, grid_xy, sensor_xy, n_suggestions=2, min_spacing_m=1000.0)
    assert len(recs) == 2
    # Lower cell_id (5 -> lon -1.62) wins the exact score+distance tie over cell_id 12 (lon -1.61)
    assert recs[0].lon == pytest.approx(-1.62)
    assert recs[1].lon == pytest.approx(-1.61)

    # Also test tie on identical composite score with DIFFERENT distances -> larger distance wins
    grid_xy_d = np.array([[2000.0, 0.0], [0.0, 4000.0]], dtype=float)
    # Give cell A larger width so its normalized width=1.0, norm_dist=0.0 -> score=0.55
    # Give cell B smaller width (norm_width=0.0), norm_dist=1.0, outside_aoa=True -> score=0.45 (not tie)
    # Instead construct exact tie: 0.55*w_norm + 0.35*d_norm + 0.10*aoa:
    # Cell A (dist=2000, d_norm=0): width=10 -> w_norm=1.0, aoa=False -> score=0.55
    # Cell B (dist=4000, d_norm=1): width=3.6363636 -> w_norm=0.181818, aoa=True -> 0.55*0.181818+0.35+0.10=0.55
    # Simpler: 3 cells where cells 1 and 2 have exact same score=0.45 but different distances:
    # cell 0 (min width=0, dist=1500), cell 1 (width=10/11?): let's use exact math with 3 points!
    # widths = [0.0, 7.0, 11.0] -> norm_widths = [0.0, 7/11, 1.0] -> 0.55*nw = [0.0, 0.35, 0.55]
    # dists  = [1000.0, 3000.0, 1000.0] -> norm_d = [0.0, 1.0, 0.0] -> 0.35*nd = [0.0, 0.35, 0.0]
    # Wait: cell 1: 0.35 + 0.35 = 0.70; cell 2: 0.55 + 0.0 + 0.10 = 0.65
    # With widths = [0.0, 4.0, 11.0]: 0.55*nw = [0.0, 0.20, 0.55]
    # dists = [1000.0, 3000.0, 1000.0]: 0.35*nd = [0.0, 0.35, 0.0]
    # -> cell 1 score = 0.20 + 0.35 = 0.55 (dist=3000, cell_id=99); cell 2 score = 0.55 + 0.0 = 0.55 (dist=1000, cell_id=1)!
    grid_xy_tie = np.array([[1000.0, 0.0], [0.0, 3000.0], [-1000.0, 0.0]], dtype=float)
    preds_tie = [
        GridCellPrediction(
            cell_id=2, lon=-1.60, lat=54.97, prediction=10.0, lower=10.0, upper=10.0,
            interval_width=0.0, nearest_sensor_m=1000.0, di_score=0.2, within_aoa=True,
        ),
        GridCellPrediction(
            cell_id=99, lon=-1.65, lat=54.99, prediction=10.0, lower=8.0, upper=12.0,
            interval_width=4.0, nearest_sensor_m=3000.0, di_score=0.2, within_aoa=True,
        ),
        GridCellPrediction(
            cell_id=1, lon=-1.62, lat=54.97, prediction=10.0, lower=4.5, upper=15.5,
            interval_width=11.0, nearest_sensor_m=1000.0, di_score=0.2, within_aoa=True,
        ),
    ]
    recs_tie = recommend_new_sensors(preds_tie, grid_xy_tie, sensor_xy, n_suggestions=1, min_spacing_m=500.0)
    # Exact score tie (0.55 vs 0.55): cell_id=99 at dist=3000m beats cell_id=1 at dist=1000m!
    assert recs_tie[0].lon == pytest.approx(-1.65)
    assert recs_tie[0].nearest_sensor_m == pytest.approx(3000.0)


def test_pipeline_temporal_interactions_and_pure_spatial_geo_ablation_fallback() -> None:
    ds = load_newcastle_demo_dataset()

    # 1. include_temporal_interactions=True under kde runs cleanly & exposes cos_dow feature
    spec_temp = ExperimentSpec(
        dataset_id=ds.dataset_id,
        target_variable="NO2",
        models=["rfsi"],
        cv_strategy="spatial_block",
        n_splits=4,
        geo_feature_mode="kde",
        kde_bandwidths_m=[300.0],
        tune_bandwidth_nested=False,
        include_temporal_interactions=True,
        grid_resolution_m=1500.0,
        suggest_new_sensors=1,
        random_state=42,
    )
    res_temp = run_experiment(ds, spec_temp)
    feat_names = {f.feature for f in res_temp.feature_importances}
    assert any(name.endswith("_x_cos_dow") for name in feat_names)
    assert any(name.endswith("_x_sin_dow") for name in feat_names)

    # 2. Pure-spatial model with run_geo_ablation=True falls back to 'rfsi' with warning
    spec_idw_ab = ExperimentSpec(
        dataset_id=ds.dataset_id,
        target_variable="NO2",
        models=["idw"],
        cv_strategy="spatial_block",
        n_splits=4,
        geo_feature_mode="kde",
        kde_bandwidths_m=[300.0],
        tune_bandwidth_nested=False,
        run_geo_ablation=True,
        n_fake_map_replicates=1,
        grid_resolution_m=1500.0,
        suggest_new_sensors=1,
        random_state=42,
    )
    res_ab = run_experiment(ds, spec_idw_ab)
    assert {r.geo_mode for r in res_ab.geo_ablation} == {
        "none",
        "cell_count",
        "kde",
        "fake_map_control",
    }
    assert all(r.model == "rfsi" for r in res_ab.geo_ablation)
    assert any("rfsi" in w.lower() for w in res_ab.geo_warnings)


# =============================================================================
# 8. Dataset (P0-2, P2-1)
# =============================================================================


def test_dataset_inf_filtering_bad_coords_and_non_point_geojson() -> None:
    # detect_outliers_mask flags non-finite values as outliers
    mask = detect_outliers_mask(np.array([10.0, 11.0, 10.5, 11.2, 10.8, np.inf, np.nan]))
    assert bool(mask[-1]) is True and bool(mask[-2]) is True

    valid_sensors = (
        "Sensor Name,lon,lat\n"
        "S1,-1.62,54.97\n"
        "S2,-1.61,54.98\n"
        "S3,-1.60,54.97\n"
        "S4,-1.61,54.99\n"
    )
    # Samples CSV with inf / -inf drops non-finite rows cleanly
    samples_with_inf = (
        "Variable,Sensor Name,Timestamp,Value\n"
        "NO2,S1,2024-01-01T12:00:00,15.0\n"
        "NO2,S2,2024-01-01T12:00:00,inf\n"
        "NO2,S3,2024-01-01T12:00:00,-inf\n"
        "NO2,S4,2024-01-01T12:00:00,22.0\n"
    )
    ds = SensorDataset.from_upload(
        DatasetUploadRequest(
            name="Inf Filter Test",
            samples_csv=samples_with_inf,
            sensors_csv=valid_sensors,
        ),
        dataset_id="inf-test",
    )
    assert len(ds.samples) == 2
    assert np.all(np.isfinite(ds.samples["Value"].to_numpy(dtype=float)))

    # Out-of-range lon/lat raises ValueError
    bad_sensors_range = "Sensor Name,lon,lat\nS1,999.0,54.97\nS2,-1.61,54.98\n"
    with pytest.raises(ValueError, match="out-of-range"):
        SensorDataset.from_upload(
            DatasetUploadRequest(
                name="Bad Coords",
                samples_csv="Variable,Sensor Name,Timestamp,Value\nNO2,S1,2024-01-01,10\n",
                sensors_csv=bad_sensors_range,
            ),
            dataset_id="bad-coords",
        )

    # Non-Point sensors_geojson raises ValueError
    poly_sensors = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"Sensor Name": "P1"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[-1.62, 54.97], [-1.61, 54.97], [-1.61, 54.98], [-1.62, 54.97]]],
                },
            }
        ],
    }
    with pytest.raises(ValueError, match="Point"):
        SensorDataset.from_upload(
            DatasetUploadRequest(
                name="Poly Sensor",
                samples_csv="Variable,Sensor Name,Timestamp,Value\nNO2,P1,2024-01-01,10\n",
                sensors_geojson=poly_sensors,
            ),
            dataset_id="poly-sensor",
        )


def test_from_newcastle_folder_geojson_shapefile_and_csv(tmp_path: Path) -> None:
    """SensorDataset.from_newcastle_folder supports geojson, shapefile, and CSV layouts."""
    samples_df = pd.DataFrame(
        {
            "Variable": ["NO2"] * 4,
            "Sensor Name": ["N1", "N2", "N3", "N4"],
            "Timestamp": ["2024-03-10T12:00:00"] * 4,
            "Value": [20.0, 25.0, 30.0, 22.0],
        }
    )
    sensors_gdf = gpd.GeoDataFrame(
        {"Sensor Name": ["N1", "N2", "N3", "N4"]},
        geometry=[
            Point(-1.62, 54.97),
            Point(-1.61, 54.98),
            Point(-1.60, 54.97),
            Point(-1.61, 54.99),
        ],
        crs="EPSG:4326",
    )
    city_gdf = gpd.GeoDataFrame(
        {"name": ["TestCity"]},
        geometry=[
            Polygon([(-1.65, 54.95), (-1.58, 54.95), (-1.58, 55.01), (-1.65, 55.01), (-1.65, 54.95)])
        ],
        crs="EPSG:4326",
    )

    # Layout A: samples.csv + sensors.geojson + city.geojson
    dir_a = tmp_path / "layout_geojson"
    dir_a.mkdir()
    samples_df.to_csv(dir_a / "samples.csv", index=False)
    sensors_gdf.to_file(dir_a / "sensors.geojson", driver="GeoJSON")
    city_gdf.to_file(dir_a / "city.geojson", driver="GeoJSON")

    ds_a = SensorDataset.from_newcastle_folder(dir_a, dataset_id="ncl-a")
    assert ds_a.summarize().n_sensors == 4
    assert ds_a.summarize().crs_metric == "EPSG:32630"

    # Layout B: raw obs CSV + sensors/ ESRI Shapefile
    dir_b = tmp_path / "layout_shp"
    dir_b.mkdir()
    samples_df.to_csv(dir_b / "raw_no2.csv", index=False)
    shp_dir = dir_b / "sensors"
    shp_dir.mkdir()
    sensors_gdf.to_file(shp_dir / "sensors.shp")

    ds_b = SensorDataset.from_newcastle_folder(dir_b, dataset_id="ncl-b")
    assert ds_b.summarize().n_sensors == 4
    assert ds_b.summarize().n_samples == 4

    # Layout C: samples.csv + sensors.csv
    dir_c = tmp_path / "layout_csv"
    dir_c.mkdir()
    samples_df.to_csv(dir_c / "samples.csv", index=False)
    pd.DataFrame(
        {
            "Sensor Name": ["N1", "N2", "N3", "N4"],
            "lon": [-1.62, -1.61, -1.60, -1.61],
            "lat": [54.97, 54.98, 54.97, 54.99],
        }
    ).to_csv(dir_c / "sensors.csv", index=False)

    ds_c = SensorDataset.from_newcastle_folder(dir_c, dataset_id="ncl-c")
    assert ds_c.summarize().n_sensors == 4

    with pytest.raises(FileNotFoundError):
        SensorDataset.from_newcastle_folder(tmp_path / "does_not_exist")


# =============================================================================
# 9. API & Store (P0-5, P1-11)
# =============================================================================


class _CountingDataset:
    """Minimal stub tracking how many times summarize() is called."""

    def __init__(self, dataset_id: str) -> None:
        self.dataset_id = dataset_id
        self.summarize_calls = 0

    def summarize(self) -> DatasetSummary:
        self.summarize_calls += 1
        return DatasetSummary(
            dataset_id=self.dataset_id,
            name=f"DS {self.dataset_id}",
            n_sensors=4,
            n_samples=4,
            variables=["NO2"],
            timestamps=["2024-01-01T00:00:00"],
            crs_metric="EPSG:32630",
            bbox_wgs84=[-1.65, 54.95, -1.58, 55.01],
        )


def _make_stub_experiment(exp_id: str) -> ExperimentResult:
    spec = ExperimentSpec(dataset_id="newcastle-demo", target_variable="NO2", models=["idw"])
    return ExperimentResult(
        experiment_id=exp_id,
        spec=spec,
        timestamp_used="2024-03-14T12:00:00",
        best_model="idw",
        metrics=[],
        sensors=[],
        grid_predictions=[],
        city_geojson={"type": "FeatureCollection", "features": []},
        aoa_coverage_fraction=1.0,
        aoa_threshold=1.0,
    )


def test_experiment_store_bounded_lru_and_summary_caching() -> None:
    store = ExperimentStore(max_datasets=3, max_experiments=3)
    # Trigger lazy demo load so newcastle-demo is registered and pinned
    assert store.get_dataset(DEMO_DATASET_ID) is not None

    d1, d2, d3 = _CountingDataset("ds-1"), _CountingDataset("ds-2"), _CountingDataset("ds-3")
    store.add_dataset(d1)
    store.add_dataset(d2)
    # Summary caching: repeated lookups must NOT re-invoke summarize()
    for _ in range(5):
        s1 = store.get_dataset_summary("ds-1")
        assert s1 is not None and s1.dataset_id == "ds-1"
    assert d1.summarize_calls == 1

    # Adding d3 exceeds max_datasets=3 -> oldest non-demo LRU (ds-2 since ds-1 was touched) is evicted,
    # while newcastle-demo remains pinned!
    store.add_dataset(d3)
    assert store.get_dataset(DEMO_DATASET_ID) is not None
    assert store.get_dataset("ds-1") is not None
    assert store.get_dataset("ds-3") is not None
    assert store.get_dataset("ds-2") is None

    # Experiment LRU eviction
    for i in range(1, 5):
        store.save_experiment(_make_stub_experiment(f"exp-{i}"))
    assert store.get_experiment("exp-1") is None
    assert [e.experiment_id for e in store.list_experiments()] == ["exp-2", "exp-3", "exp-4"]


def test_api_health_async_cors_413_and_sanitized_500(monkeypatch: pytest.MonkeyPatch) -> None:
    # /api/health must be async def so it doesn't starve behind sync CPU endpoints
    assert inspect.iscoroutinefunction(api_app.health_check)

    # CORS middleware must NOT pair allow_origins=["*"] with allow_credentials=True
    cors_mw = [m for m in api_app.app.user_middleware if m.cls is CORSMiddleware]
    assert len(cors_mw) == 1
    assert cors_mw[0].kwargs.get("allow_credentials") is False

    client = TestClient(api_app.app)
    valid_payload = {
        "name": "Size & Error Test",
        "samples_csv": (
            "Variable,Sensor Name,Timestamp,Value\n"
            "NO2,S1,2024-01-01T12:00:00,12.0\n"
            "NO2,S2,2024-01-01T12:00:00,14.0\n"
        ),
        "sensors_csv": "Sensor Name,lon,lat\nS1,-1.62,54.97\nS2,-1.61,54.98\n",
    }

    # Oversized CSV triggers HTTP 413
    monkeypatch.setattr(api_app, "MAX_UPLOAD_CHARS", 50)
    resp_413 = client.post("/api/datasets/upload", json=valid_payload)
    assert resp_413.status_code == 413

    # Restore MAX_UPLOAD_CHARS and simulate unexpected RuntimeError -> sanitized HTTP 500
    monkeypatch.setattr(api_app, "MAX_UPLOAD_CHARS", 15_000_000)

    def _boom_upload(*args, **kwargs):
        raise RuntimeError("INTERNAL_SECRET_UPLOAD_STACK_999")

    monkeypatch.setattr(SensorDataset, "from_upload", classmethod(_boom_upload))
    resp_500_up = client.post("/api/datasets/upload", json=valid_payload)
    assert resp_500_up.status_code == 500
    assert "INTERNAL_SECRET_UPLOAD_STACK_999" not in resp_500_up.text

    # Unexpected RuntimeError in /api/experiments/run -> sanitized HTTP 500
    import sensingbee.pipeline as pipeline_mod

    def _boom_exp(*args, **kwargs):
        raise RuntimeError("INTERNAL_SECRET_PIPELINE_TRACE_888")

    monkeypatch.setattr(pipeline_mod, "run_experiment", _boom_exp)
    resp_500_exp = client.post(
        "/api/experiments/run",
        json={"dataset_id": "newcastle-demo", "target_variable": "NO2", "models": ["idw"]},
    )
    assert resp_500_exp.status_code == 500
    assert "INTERNAL_SECRET_PIPELINE_TRACE_888" not in resp_500_exp.text


# =============================================================================
# 10. Study Script (scripts/run_newcastle_study.py)
# =============================================================================


def test_run_newcastle_study_smoke_and_latex_escaping(tmp_path: Path) -> None:
    """Smoke test scripts/run_newcastle_study.py outputs and verify safe LaTeX escaping."""
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "run_newcastle_study.py"
    assert script_path.exists(), f"Missing study script at {script_path}"

    spec = importlib.util.spec_from_file_location("run_newcastle_study", script_path)
    assert spec is not None and spec.loader is not None
    study_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study_mod)

    # Verify LaTeX special character escaping
    escaped = study_mod._escape_latex("NO2_val & 50% $1 #2 {a}^b")
    assert "\\_" in escaped
    assert "\\&" in escaped
    assert "\\%" in escaped
    assert "\\$" in escaped
    assert "\\#" in escaped
    assert "\\{" in escaped and "\\}" in escaped
    assert "\\textasciicircum{}" in escaped

    # Fast single-variable smoke run with 2 models and 1 placebo replicate
    payload = study_mod.run_study(
        out_dir=tmp_path,
        variables=["NO2"],
        cv_strategy="spatial_block",
        models=["idw", "rfsi"],
        kde_kernel="gaussian",
        fake_map_method="rotate_shift",
        n_fake_replicates=1,
        seed=42,
    )
    assert "NO2" in payload["variables"]

    for fname in (
        "study_results.json",
        "rq1_geo_ablation.csv",
        "rq2_sparsity_curve.csv",
        "rq3_leakage_ablation.csv",
        "summary_tables.md",
    ):
        fpath = tmp_path / fname
        assert fpath.exists() and fpath.stat().st_size > 0, f"Missing/empty artifact: {fname}"

    md_text = (tmp_path / "summary_tables.md").read_text(encoding="utf-8")
    assert "\\begin{table}" in md_text
    assert "geo\\_mode" in md_text
    assert "fake\\_map\\_control" in md_text


# =============================================================================
# 11. Additional High-Value Offline Coverage Units (Geo, KDE, Models, Pipeline)
# =============================================================================


def test_geo_fallback_utm_query_independent_kde_proxy_and_osm_cache(tmp_path: Path) -> None:
    import hashlib
    import json
    from sensingbee.geo import _fallback_utm_crs, _kde_proxy_from_points

    assert _fallback_utm_crs(-1.62, 54.98).to_epsg() == 32630
    assert _fallback_utm_crs(-46.63, -23.55).to_epsg() == 32723
    assert _fallback_utm_crs(float("nan"), 54.98).to_epsg() == 32630

    # Query-independent KDE proxy: adding extra query points does NOT shift existing values
    ref_xy = np.array([[0.0, 0.0], [200.0, 0.0], [0.0, 200.0]], dtype=float)
    q_single = np.array([[50.0, 50.0]], dtype=float)
    q_batch = np.array([[50.0, 50.0], [5000.0, 5000.0]], dtype=float)
    p1 = _kde_proxy_from_points(q_single, ref_xy, bandwidth_m=300.0)
    p2 = _kde_proxy_from_points(q_batch, ref_xy, bandwidth_m=300.0)
    np.testing.assert_allclose(p1[0], p2[0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        _kde_proxy_from_points(q_single, np.empty((0, 2)), bandwidth_m=300.0), [0.0]
    )

    # Pre-populated JSON OSM cache in tmp_path is loaded offline with CRS-aware key
    ds = load_newcastle_demo_dataset()
    city_wgs84 = ds.city_metric.to_crs("EPSG:4326")
    bounds_key = ",".join(f"{v:.4f}" for v in city_wgs84.geometry.union_all().bounds) + f"|{ds.crs_metric}"
    cache_hash = hashlib.sha256(bounds_key.encode("utf-8")).hexdigest()[:16]
    sensor_xy = ds.sensors_metric[["x", "y"]].to_numpy(dtype=float)
    cache_file = tmp_path / f"osm_urban_{cache_hash}.json"
    cache_file.write_text(
        json.dumps({"road_xy": sensor_xy[:5].tolist(), "green_xy": sensor_xy[-5:].tolist()}),
        encoding="utf-8",
    )

    feats_cached = extract_urban_features(
        ds.sensors_metric.iloc[:6], ds.city_metric, use_osm=True, cache_dir=tmp_path
    )
    assert list(feats_cached.columns) == list(URBAN_FEATURE_COLUMNS)
    assert np.all(np.isfinite(feats_cached.to_numpy(dtype=float)))


def test_kde_category_helpers_invalid_inputs_and_offline_cache(tmp_path: Path) -> None:
    import hashlib
    from sensingbee.kde import compute_kde_intensity_km2, get_mechanism_categories

    assert get_mechanism_categories("no2") == ["primary_roads", "traffic_signals", "bus_stops", "commercial"]
    assert get_mechanism_categories("UNKNOWN_POLLUTANT") == [
        "primary_roads",
        "bus_stops",
        "parks_green",
        "commercial",
    ]
    assert get_mechanism_categories("NO2", requested=["custom_a", "custom_a", "custom_b"]) == [
        "custom_a",
        "custom_b",
    ]

    # Invalid kernel / bandwidth / non-finite query coords raise ValueError; NaN POI rows are dropped
    q = np.array([[100.0, 100.0]], dtype=float)
    with pytest.raises(ValueError, match="bandwidth_m"):
        compute_kde_intensity_km2(q, q, bandwidth_m=-10.0)
    with pytest.raises(ValueError, match="kernel"):
        compute_kde_intensity_km2(q, q, bandwidth_m=100.0, kernel="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-finite"):
        compute_kde_intensity_km2(np.array([[np.nan, 0.0]]), q, bandwidth_m=100.0)

    pois_with_nan = np.array([[100.0, 100.0], [np.nan, 200.0]], dtype=float)
    val = compute_kde_intensity_km2(q, pois_with_nan, bandwidth_m=200.0, kernel="gaussian")
    assert np.all(np.isfinite(val)) and val[0] > 0.0
    all_nan_pois = np.array([[np.nan, np.nan]], dtype=float)
    np.testing.assert_array_equal(
        compute_kde_intensity_km2(q, all_nan_pois, bandwidth_m=200.0), [0.0]
    )

    # Custom unknown category falls back to deterministic clustered offline POI layer
    ds = load_newcastle_demo_dataset()
    custom_cat = load_poi_catalog(
        ds.city_metric, categories=["custom_industrial"], margin_m=1500.0, use_osm=False
    )
    assert len(custom_cat["custom_industrial"]) > 0

    # Pre-populated parquet cache is loaded offline when use_osm=True (if pyarrow/parquet available)
    city_poly = ds.city_metric.geometry.union_all()
    buf_poly = city_poly.buffer(1500.0)
    buf_wgs84 = gpd.GeoDataFrame({"id": [0]}, geometry=[buf_poly], crs=ds.crs_metric).to_crs("EPSG:4326").geometry.iloc[0]
    key_raw = f"{buf_wgs84.bounds}|primary_roads|latest"
    cache_key = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:16]
    sample_gdf = custom_cat["custom_industrial"].head(5).copy()
    sample_gdf["category"] = "primary_roads"
    try:
        sample_gdf.to_parquet(tmp_path / f"poi_{cache_key}_primary_roads.parquet")
        loaded_cached = load_poi_catalog(
            ds.city_metric,
            categories=["primary_roads"],
            margin_m=1500.0,
            use_osm=True,
            cache_dir=tmp_path,
        )
        assert len(loaded_cached["primary_roads"]) == 5
    except ImportError:
        pass


def test_hist_gb_feature_importances_and_pipeline_cell_count_and_fake_map_modes() -> None:
    from sensingbee.models import HistGBSpatialInterpolator

    rng = np.random.default_rng(12)
    coords = rng.uniform(0.0, 5000.0, size=(25, 2))
    X_u = pd.DataFrame({"u1": coords[:, 0] / 5000.0, "u2": coords[:, 1] / 5000.0})
    y = 10.0 + 20.0 * X_u["u1"].to_numpy() - 10.0 * X_u["u2"].to_numpy() + rng.normal(0.0, 0.3, 25)

    hgb = HistGBSpatialInterpolator(k_neighbors=4, max_iter=30, random_state=42)
    assert hgb.feature_importances() == {}
    hgb.fit(coords, X_u, y)
    imp = hgb.feature_importances()
    assert len(imp) > 0
    assert sum(imp.values()) == pytest.approx(1.0, abs=1e-6)

    # Pipeline coverage for geo_feature_mode="cell_count" (+ temporal interactions) & "fake_map_control"
    ds = load_newcastle_demo_dataset()
    res_cell = run_experiment(
        ds,
        ExperimentSpec(
            dataset_id=ds.dataset_id,
            target_variable="NO2",
            models=["rfsi"],
            cv_strategy="spatial_block",
            n_splits=4,
            geo_feature_mode="cell_count",
            include_temporal_interactions=True,
            grid_resolution_m=1500.0,
            suggest_new_sensors=1,
            random_state=42,
        ),
    )
    assert res_cell.selected_bandwidth_m is None
    assert len(res_cell.grid_predictions) > 0

    res_fake = run_experiment(
        ds,
        ExperimentSpec(
            dataset_id=ds.dataset_id,
            target_variable="NO2",
            models=["rfsi"],
            cv_strategy="spatial_block",
            n_splits=4,
            geo_feature_mode="fake_map_control",
            kde_bandwidths_m=[300.0],
            tune_bandwidth_nested=False,
            grid_resolution_m=1500.0,
            suggest_new_sensors=1,
            random_state=42,
        ),
    )
    assert res_fake.selected_bandwidth_m == 300.0
    assert len(res_fake.grid_kde_layers) > 0

