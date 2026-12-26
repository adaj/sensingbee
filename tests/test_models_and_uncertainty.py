"""Tests for spatial models, determinism, conformal uncertainty, AoA, Moran's I, and placement."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import cdist, pdist

from sensingbee.dataset import load_newcastle_demo_dataset
from sensingbee.evaluation import compute_morans_i, evaluate_model_cv
from sensingbee.models import create_model
from sensingbee.pipeline import run_experiment
from sensingbee.placement import recommend_new_sensors
from sensingbee.schemas import ExperimentSpec, GridCellPrediction, ModelMetrics, ModelName
from sensingbee.uncertainty import AreaOfApplicability, SplitConformalCalibrator


ALL_MODELS: tuple[ModelName, ...] = (
    "idw",
    "ordinary_kriging",
    "rfsi",
    "hist_gb",
    "regression_kriging",
)


def _make_smooth_2d_field(
    n_sensors: int = 45,
    seed: int = 2025,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, np.ndarray]:
    """Generate a smooth realistic 2D spatial field over a 10 km x 10 km metric domain."""
    rng = np.random.default_rng(seed)
    xs = rng.uniform(0.0, 10000.0, size=n_sensors)
    ys = rng.uniform(0.0, 10000.0, size=n_sensors)
    coords = np.column_stack([xs, ys])
    names = np.array([f"S{i:02d}" for i in range(n_sensors)], dtype=str)

    # Smooth urban covariates aligned with the underlying field
    dist_center = np.hypot(xs - 5000.0, ys - 5000.0)
    urban = pd.DataFrame(
        {
            "dist_center_m": dist_center,
            "core_density": np.exp(-0.5 * (dist_center / 3200.0) ** 2),
            "ew_gradient": xs / 10000.0,
            "ns_gradient": ys / 10000.0,
        }
    )

    y = (
        30.0
        + 25.0 * urban["core_density"].to_numpy()
        + 12.0 * urban["ew_gradient"].to_numpy()
        - 8.0 * urban["ns_gradient"].to_numpy()
        + 4.0 * np.sin(np.pi * xs / 10000.0) * np.cos(np.pi * ys / 10000.0)
        + rng.normal(0.0, 0.5, size=n_sensors)
    )
    return names, coords, urban, y


@pytest.mark.parametrize("model_name", ALL_MODELS)
def test_all_five_models_fit_predict_finite_and_beat_constant_baseline(
    model_name: ModelName,
) -> None:
    """Every model predicts finite values and beats a naive constant mean baseline in LOSO CV."""
    names, coords, urban, y = _make_smooth_2d_field(n_sensors=45, seed=2025)

    # Leave-one-out constant mean baseline RMSE
    n = len(y)
    baseline_oof = np.array([(np.sum(y) - y[i]) / (n - 1) for i in range(n)], dtype=float)
    baseline_rmse = float(np.sqrt(np.mean((y - baseline_oof) ** 2)))

    metrics, oof_preds, oof_lower, oof_upper = evaluate_model_cv(
        model_name=model_name,
        coords_metric=coords,
        X_urban=urban,
        y=y,
        sensor_names=names,
        strategy="loso",
        model_kwargs={"k_neighbors": 6, "idw_power": 2.0, "random_state": 42},
        random_state=42,
    )

    assert np.all(np.isfinite(oof_preds))
    assert np.all(np.isfinite(oof_lower))
    assert np.all(np.isfinite(oof_upper))
    assert np.all(oof_lower <= oof_preds + 1e-9)
    assert np.all(oof_preds <= oof_upper + 1e-9)

    assert metrics.rmse < baseline_rmse, (
        f"Model {model_name} RMSE={metrics.rmse:.4f} did not beat constant baseline "
        f"RMSE={baseline_rmse:.4f}"
    )
    assert metrics.r2 > 0.45, f"Model {model_name} achieved unexpectedly low R2={metrics.r2:.4f}"

    # Verify direct fit/predict on a fresh query grid produces finite predictions
    model = create_model(model_name, k_neighbors=6, idw_power=2.0, random_state=42)
    model.fit(coords, urban, y)
    q_coords = np.array([[2500.0, 2500.0], [5000.0, 5000.0], [7500.0, 7500.0]])
    q_dist = np.hypot(q_coords[:, 0] - 5000.0, q_coords[:, 1] - 5000.0)
    q_urban = pd.DataFrame(
        {
            "dist_center_m": q_dist,
            "core_density": np.exp(-0.5 * (q_dist / 3200.0) ** 2),
            "ew_gradient": q_coords[:, 0] / 10000.0,
            "ns_gradient": q_coords[:, 1] / 10000.0,
        }
    )
    q_preds = model.predict(q_coords, q_urban)
    assert q_preds.shape == (3,)
    assert np.all(np.isfinite(q_preds))


def _strip_timing(metrics_list: list[ModelMetrics]) -> list[dict]:
    """Strip wall-clock fit_seconds when checking exact scientific determinism."""
    out = []
    for m in metrics_list:
        d = m.model_dump()
        d.pop("fit_seconds", None)
        out.append(d)
    return out


def test_run_experiment_determinism() -> None:
    """Running run_experiment twice with identical ExperimentSpec & seed yields identical outputs."""
    ds = load_newcastle_demo_dataset()
    spec = ExperimentSpec(
        dataset_id=ds.dataset_id,
        target_variable="NO2",
        models=["idw", "ordinary_kriging", "rfsi", "hist_gb", "regression_kriging"],
        cv_strategy="spatial_block",
        n_splits=5,
        grid_resolution_m=1000.0,
        suggest_new_sensors=4,
        random_state=42,
    )

    res1 = run_experiment(ds, spec)
    res2 = run_experiment(ds, spec)

    assert res1.experiment_id == res2.experiment_id
    assert res1.timestamp_used == res2.timestamp_used
    assert res1.best_model == res2.best_model
    assert res1.aoa_coverage_fraction == res2.aoa_coverage_fraction
    assert res1.aoa_threshold == res2.aoa_threshold
    assert _strip_timing(res1.metrics) == _strip_timing(res2.metrics)
    assert _strip_timing(res1.leakage_comparison) == _strip_timing(res2.leakage_comparison)
    assert [f.model_dump() for f in res1.feature_importances] == [
        f.model_dump() for f in res2.feature_importances
    ]
    assert [s.model_dump() for s in res1.sensors] == [s.model_dump() for s in res2.sensors]
    assert [g.model_dump() for g in res1.grid_predictions] == [
        g.model_dump() for g in res2.grid_predictions
    ]
    assert [r.model_dump() for r in res1.recommended_sensors] == [
        r.model_dump() for r in res2.recommended_sensors
    ]
    assert res1.summary_notes == res2.summary_notes


def test_conformal_intervals_bounds_and_width_increases_with_distance() -> None:
    """Conformal intervals satisfy lower <= pred <= upper and widen with metric distance."""
    rng = np.random.default_rng(7)
    y_true = rng.normal(30.0, 5.0, size=40)
    y_pred = y_true + rng.normal(0.0, 2.5, size=40)
    train_dist_m = rng.uniform(200.0, 1200.0, size=40)

    cal = SplitConformalCalibrator(confidence_level=0.90, local_scaling=True)
    cal.fit(y_true, y_pred, scale_proxy=train_dist_m)

    q_preds = np.array([25.0, 25.0, 25.0, 25.0, 25.0])
    q_dists = np.array([100.0, 400.0, 800.0, 1400.0, 2000.0])
    lower, upper, q_hat = cal.predict_intervals(q_preds, scale_proxy=q_dists)

    assert q_hat > 0.0
    assert np.all(lower <= q_preds)
    assert np.all(q_preds <= upper)

    widths = upper - lower
    # Strictly increasing across near -> mid -> far distances within scaling range
    assert np.all(np.diff(widths) > 0.0), f"Expected strictly increasing widths, got {widths}"

    # Also verify end-to-end on Newcastle demo experiment grid predictions
    ds = load_newcastle_demo_dataset()
    spec = ExperimentSpec(
        dataset_id=ds.dataset_id,
        target_variable="NO2",
        models=["ordinary_kriging"],
        cv_strategy="loso",
        grid_resolution_m=1000.0,
        suggest_new_sensors=3,
        random_state=42,
    )
    res = run_experiment(ds, spec)
    g_preds = np.array([g.prediction for g in res.grid_predictions])
    g_lower = np.array([g.lower for g in res.grid_predictions])
    g_upper = np.array([g.upper for g in res.grid_predictions])
    g_width = np.array([g.interval_width for g in res.grid_predictions])
    g_dist = np.array([g.nearest_sensor_m for g in res.grid_predictions])

    assert np.all(g_lower <= g_preds)
    assert np.all(g_preds <= g_upper)
    assert np.all(g_width >= 0.0)
    # Positive correlation between nearest_sensor_m and interval_width
    corr = float(np.corrcoef(g_dist, g_width)[0, 1])
    assert corr > 0.90, f"Expected strong positive width-distance correlation, got {corr:.3f}"


def test_area_of_applicability_flags_extrapolation_outside_aoa() -> None:
    """AreaOfApplicability keeps interior points within AoA and flags distant extrapolations."""
    rng = np.random.default_rng(11)
    n_train = 40
    train_coords = rng.uniform(0.0, 4000.0, size=(n_train, 2))
    train_X = pd.DataFrame(
        {
            "f1": rng.normal(0.0, 1.0, size=n_train),
            "f2": rng.normal(10.0, 2.0, size=n_train),
        }
    )

    aoa = AreaOfApplicability(threshold_method="iqr")
    aoa.fit(train_X, train_coords)

    # 3 interior points near training cluster + 3 distant extrapolation points
    interior_coords = np.array([[1500.0, 1500.0], [2000.0, 2500.0], [2800.0, 1800.0]])
    interior_X = pd.DataFrame({"f1": [0.1, -0.2, 0.3], "f2": [10.2, 9.8, 10.5]})

    extrap_coords = np.array([[25000.0, 25000.0], [-20000.0, 15000.0], [2000.0, 2000.0]])
    extrap_X = pd.DataFrame({"f1": [0.0, 0.0, 18.0], "f2": [10.0, 10.0, 60.0]})

    q_coords = np.vstack([interior_coords, extrap_coords])
    q_X = pd.concat([interior_X, extrap_X], ignore_index=True)

    di_scores, threshold, within_aoa = aoa.score(q_X, q_coords)

    assert threshold > 0.0
    assert np.all(np.isfinite(di_scores))
    assert np.all(within_aoa[:3]), f"Expected interior points within AoA, got DI={di_scores[:3]}, thr={threshold}"
    assert not np.any(within_aoa[3:]), f"Expected extrapolation points outside AoA, got DI={di_scores[3:]}, thr={threshold}"
    assert np.min(di_scores[3:]) > threshold


def test_morans_i_smooth_gradient_vs_shuffled_residuals() -> None:
    """Moran's I is strongly positive (> 0.3) on a smooth gradient and near zero when shuffled."""
    gx, gy = np.meshgrid(np.linspace(0.0, 9000.0, 10), np.linspace(0.0, 9000.0, 10))
    coords = np.column_stack([gx.ravel(), gy.ravel()])

    # Smooth linear spatial gradient
    smooth_field = 0.002 * coords[:, 0] + 0.0015 * coords[:, 1]
    mi_smooth = compute_morans_i(coords, smooth_field, k=5)
    assert mi_smooth is not None
    assert mi_smooth > 0.3, f"Expected Moran's I > 0.3 on smooth gradient, got {mi_smooth}"

    # Shuffled / random residuals should have Moran's I near zero
    rng = np.random.default_rng(12345)
    shuffled_scores = []
    for _ in range(25):
        perm = rng.permutation(smooth_field)
        mi = compute_morans_i(coords, perm, k=5)
        assert mi is not None
        shuffled_scores.append(mi)

    mean_shuffled = float(np.mean(shuffled_scores))
    assert abs(mean_shuffled) < 0.1, f"Expected mean shuffled Moran's I near 0, got {mean_shuffled}"
    assert abs(shuffled_scores[0]) < 0.25


def test_recommend_new_sensors_enforces_min_spacing_and_prioritizes_uncertainty() -> None:
    """Recommended sites strictly respect min_spacing_m and prioritize high-uncertainty regions."""
    # 10x10 grid from 0 to 9000 m in steps of 1000 m
    gx, gy = np.meshgrid(np.arange(0.0, 10000.0, 1000.0), np.arange(0.0, 10000.0, 1000.0))
    grid_xy = np.column_stack([gx.ravel(), gy.ravel()])

    # Existing sensors clustered in the southwest corner
    sensor_xy = np.array(
        [
            [1000.0, 1000.0],
            [2000.0, 1000.0],
            [1000.0, 2000.0],
            [2000.0, 2000.0],
        ]
    )

    # Build GridCellPredictions with a deliberate high-uncertainty + outside-AoA hotspot at (8000, 8000)
    dists_to_sensors = np.min(cdist(grid_xy, sensor_xy), axis=1)
    grid_preds: list[GridCellPrediction] = []
    for idx, (x, y) in enumerate(grid_xy):
        is_hotspot = (abs(x - 8000.0) < 1e-6) and (abs(y - 8000.0) < 1e-6)
        width = 25.0 if is_hotspot else (2.0 + 0.0005 * float(dists_to_sensors[idx]))
        within_aoa = not is_hotspot and dists_to_sensors[idx] < 6000.0
        grid_preds.append(
            GridCellPrediction(
                cell_id=idx,
                lon=-1.65 + (x / 100000.0),
                lat=54.95 + (y / 100000.0),
                prediction=30.0,
                lower=30.0 - 0.5 * width,
                upper=30.0 + 0.5 * width,
                interval_width=width,
                nearest_sensor_m=float(dists_to_sensors[idx]),
                di_score=2.5 if not within_aoa else 0.4,
                within_aoa=within_aoa,
            )
        )

    min_spacing_m = 2500.0
    recs = recommend_new_sensors(
        grid_predictions=grid_preds,
        grid_coords_metric=grid_xy,
        sensor_coords_metric=sensor_xy,
        n_suggestions=5,
        min_spacing_m=min_spacing_m,
    )

    assert len(recs) == 5
    assert [r.rank for r in recs] == [1, 2, 3, 4, 5]

    # Recover exact metric coords for each recommendation
    lon_lat_to_xy = {
        (round(g.lon, 6), round(g.lat, 6)): grid_xy[i]
        for i, g in enumerate(grid_preds)
    }
    rec_xy = np.vstack([lon_lat_to_xy[(round(r.lon, 6), round(r.lat, 6))] for r in recs])

    # Rank #1 must select the high-uncertainty outside-AoA hotspot at (8000, 8000)
    np.testing.assert_allclose(rec_xy[0], [8000.0, 8000.0], atol=1e-6)
    assert recs[0].outside_aoa is True

    # Strictly enforce min_spacing_m between every recommended site and all existing sensors
    dist_to_existing = cdist(rec_xy, sensor_xy)
    assert float(np.min(dist_to_existing)) >= min_spacing_m - 1e-6

    # Strictly enforce min_spacing_m between every pair of recommended sites
    pair_dists = pdist(rec_xy)
    assert float(np.min(pair_dists)) >= min_spacing_m - 1e-6


def test_ordinary_kriging_exponential_and_std_properties() -> None:
    """Ordinary Kriging supports exponential variogram and returns zero std at exact sensor coords."""
    _, coords, _, y = _make_smooth_2d_field(n_sensors=30, seed=77)
    ok = create_model("ordinary_kriging", variogram_model="exponential", k_neighbors=12)
    ok.fit(coords, None, y)

    # Exact interpolation and zero kriging std at training locations
    tr_preds, tr_stds = ok.predict_with_std(coords[:5])
    np.testing.assert_allclose(tr_preds, y[:5], atol=1e-9)
    np.testing.assert_allclose(tr_stds, 0.0, atol=1e-9)

    # Positive finite kriging std at unobserved interior/exterior query points
    q_coords = np.array([[5000.0, 5000.0], [15000.0, 15000.0]])
    q_preds, q_stds = ok.predict_with_std(q_coords)
    assert np.all(np.isfinite(q_preds))
    assert np.all(np.isfinite(q_stds))
    assert np.all(q_stds > 0.0)


def test_run_experiment_minimal_feature_modes_and_random_kfold_ablation() -> None:
    """Pipeline runs cleanly with urban & cross-sensor features disabled and under random_kfold."""
    ds = load_newcastle_demo_dataset()
    spec = ExperimentSpec(
        dataset_id=ds.dataset_id,
        target_variable="Temperature",
        models=["idw", "ordinary_kriging", "rfsi", "hist_gb", "regression_kriging"],
        cv_strategy="random_kfold",
        n_splits=4,
        include_cross_sensor_features=False,
        include_urban_features=False,
        grid_resolution_m=1500.0,
        suggest_new_sensors=2,
        random_state=42,
    )
    res = run_experiment(ds, spec)
    assert len(res.metrics) == 5
    assert all(m.cv_strategy == "random_kfold" for m in res.metrics)
    assert len(res.leakage_comparison) == 5
    assert all(m.cv_strategy == "spatial_block" for m in res.leakage_comparison)
    assert len(res.grid_predictions) > 0

