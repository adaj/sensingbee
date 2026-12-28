"""High-level reproducible spatial interpolation experiment pipeline."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from sensingbee.dataset import SensorDataset
from sensingbee.evaluation import (
    evaluate_geo_ablation,
    evaluate_model_cv,
    run_sparsity_stress_test,
)
from sensingbee.geo import build_metric_grid
from sensingbee.kde import (
    apply_temporal_interactions,
    check_geo_degrees_of_freedom,
    compute_cell_count_features,
    compute_kde_feature_matrix,
    generate_fake_poi_catalog,
    get_mechanism_categories,
    load_poi_catalog,
    select_bandwidth_nested_cv,
)
from sensingbee.models import AuxDataMapping, create_model
from sensingbee.placement import recommend_new_sensors
from sensingbee.schemas import (
    CVStrategy,
    ExperimentResult,
    ExperimentSpec,
    FeatureImportanceItem,
    GeoAblationRow,
    GeoFeatureMode,
    GridCellPrediction,
    ModelMetrics,
    ModelName,
    SensorObservationPoint,
    SensorRecommendation,
    SparsityPoint,
)
from sensingbee.uncertainty import AreaOfApplicability, SplitConformalCalibrator


def _build_experiment_id(
    spec: ExperimentSpec,
    timestamp_used: str,
    content_sig: str = "",
) -> str:
    """Create a deterministic experiment identifier from spec, timestamp, and data digest."""
    payload = f"{spec.model_dump_json()}|{timestamp_used}|{content_sig}"
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
    return f"exp-{digest}"


def _sanitize_json_value(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) with None for strict JSON compliance."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_value(v) for v in obj]
    return obj


def _build_aux_mapping(aux_df: Any) -> AuxDataMapping | None:
    """Convert auxiliary cross-sensor DataFrame into per-variable tuples."""
    if aux_df is None or len(aux_df) == 0:
        return None
    mapping: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for var_name, grp in aux_df.groupby("Variable", sort=True):
        coords = grp[["x", "y"]].to_numpy(dtype=float)
        vals = grp["Value"].to_numpy(dtype=float)
        s_names = grp["Sensor Name"].to_numpy(dtype=str)
        if len(vals) > 0:
            mapping[str(var_name)] = (coords, vals, s_names)
    return mapping if mapping else None


def run_experiment(
    dataset: SensorDataset,
    spec: ExperimentSpec,
) -> ExperimentResult:
    """Execute a complete, deterministic, leakage-free spatial interpolation experiment.

    Orchestrates:
    1. QA filtering and optional outlier/suspect removal
    2. Metric UTM grid construction and mechanism-guided POI catalog loading (with edge buffer)
    3. Active geographic feature mode (``none``, ``cell_count``, ``kde``, ``fake_map_control``)
       with strictly nested spatial CV bandwidth selection when ``tune_bandwidth_nested=True``
    4. Strict spatial CV evaluation of all requested models
    5. Side-by-side spatial vs. random K-Fold leakage ablation (RQ3)
    6. Optional 4-way geographic ablation (RQ1: none vs cell_count vs KDE vs fake-map placebo)
    7. Best model selection by lowest spatial CV RMSE and full-network refit
    8. Locally-scaled Split Conformal Prediction intervals
    9. Area of Applicability (AoA) Dissimilarity Index mapping
    10. Optional sensor sparsity stress test (RQ2)
    11. Uncertainty- and spacing-guided new sensor placement recommendations
    """
    target_df, aux_df = dataset.filter_samples(
        variable=spec.target_variable,
        timestamp=spec.timestamp,
        remove_outliers=spec.remove_outliers,
    )
    timestamp_used = str(target_df.attrs.get("timestamp_used", ""))

    if len(target_df) < 4:
        raise ValueError(
            f"At least 4 valid sensors are required to run an experiment for "
            f"'{spec.target_variable}' at '{timestamp_used}', found {len(target_df)}."
        )

    sensor_names = target_df["Sensor Name"].to_numpy(dtype=str)
    coords_metric = target_df[["x", "y"]].to_numpy(dtype=float)
    y = target_df["Value"].to_numpy(dtype=float)

    # Metric prediction grid inside city polygon
    grid_gdf = build_metric_grid(dataset.city_metric, resolution_m=spec.grid_resolution_m)
    grid_coords_metric = grid_gdf[["x", "y"]].to_numpy(dtype=float)
    sensors_sub_gdf = dataset.sensors_metric.loc[sensor_names.tolist()].copy()

    # Determine effective geographic feature mode
    effective_geo_mode: GeoFeatureMode = (
        "none" if not spec.include_urban_features else spec.geo_feature_mode
    )
    categories = get_mechanism_categories(spec.target_variable, spec.osm_categories)
    geo_categories_used = list(categories) if effective_geo_mode != "none" else []
    geo_warnings: list[str] = []

    if effective_geo_mode != "none":
        geo_warnings.extend(check_geo_degrees_of_freedom(len(categories), len(target_df)))

    if spec.include_temporal_interactions:
        geo_warnings.append(
            f"Temporal interaction features requested on single timestamp slice ({timestamp_used}); "
            "cyclical hour/day-of-week multipliers are constant across sensors within a single snapshot."
        )

    # Load edge-buffered POI catalog whenever geographic layers or geo ablation are needed
    need_poi_catalog = effective_geo_mode != "none" or spec.run_geo_ablation
    poi_catalog = None
    study_bounds_metric = tuple(float(v) for v in dataset.city_metric.geometry.union_all().bounds)
    if need_poi_catalog:
        margin_m = max(3500.0, 3.5 * max(spec.kde_bandwidths_m))
        poi_catalog = load_poi_catalog(
            dataset.city_metric,
            categories=categories,
            margin_m=margin_m,
            use_osm=False,
        )

    # Cross-sensor auxiliary variables at the same timestamp
    aux_data = _build_aux_mapping(aux_df) if spec.include_cross_sensor_features else None

    model_kwargs: dict[str, Any] = {
        "k_neighbors": spec.k_neighbors,
        "idw_power": spec.idw_power,
        "random_state": spec.random_state,
    }

    # Prepare active geographic features / KDE catalog for primary CV
    X_static_sensors: pd.DataFrame | None = None
    X_static_grid: pd.DataFrame | None = None
    active_kde_catalog = None

    if effective_geo_mode == "cell_count" and poi_catalog is not None:
        X_static_sensors, X_static_grid, cell_warns = compute_cell_count_features(
            sensor_gdf_metric=sensors_sub_gdf,
            grid_gdf_metric=grid_gdf,
            poi_catalog=poi_catalog,
            categories=categories,
            resolution_m=spec.grid_resolution_m,
        )
        geo_warnings.extend(cell_warns)
        if spec.include_temporal_interactions:
            X_static_sensors = apply_temporal_interactions(X_static_sensors, timestamp_used)
            X_static_grid = apply_temporal_interactions(X_static_grid, timestamp_used)
    elif effective_geo_mode == "kde" and poi_catalog is not None:
        active_kde_catalog = poi_catalog
    elif effective_geo_mode == "fake_map_control" and poi_catalog is not None:
        active_kde_catalog = generate_fake_poi_catalog(
            poi_catalog=poi_catalog,
            study_bounds_metric=study_bounds_metric,
            method=spec.fake_map_method,
            seed=spec.random_state,
        )

    # 1. Primary CV evaluation for all models
    metrics_list: list[ModelMetrics] = []
    oof_preds_by_model: dict[ModelName, np.ndarray] = {}
    oof_nearest_by_model: dict[ModelName, np.ndarray] = {}
    fold_bws_by_model: dict[ModelName, list[float]] = {}

    for model_name in spec.models:
        fold_bws: list[float] = []
        oof_nn: list[float] = []
        m_metrics, oof_preds, _, _ = evaluate_model_cv(
            model_name=model_name,
            coords_metric=coords_metric,
            X_urban=X_static_sensors,
            y=y,
            sensor_names=sensor_names,
            strategy=spec.cv_strategy,
            n_splits=spec.n_splits,
            aux_data=aux_data,
            model_kwargs=model_kwargs,
            confidence_level=spec.confidence_level,
            random_state=spec.random_state,
            kde_poi_catalog=active_kde_catalog,
            kde_categories=categories if active_kde_catalog is not None else None,
            kde_bandwidths_m=spec.kde_bandwidths_m if active_kde_catalog is not None else None,
            kde_kernel=spec.kde_kernel,
            tune_bandwidth_nested=spec.tune_bandwidth_nested,
            fold_bandwidths_out=fold_bws,
            oof_nearest_m_out=oof_nn,
            include_temporal_interactions=spec.include_temporal_interactions,
            timestamp_used=timestamp_used,
        )
        metrics_list.append(m_metrics)
        oof_preds_by_model[model_name] = oof_preds
        oof_nearest_by_model[model_name] = np.asarray(oof_nn, dtype=float)
        fold_bws_by_model[model_name] = fold_bws

    # Select best model by lowest primary CV RMSE
    best_metrics = min(metrics_list, key=lambda m: m.rmse)
    best_model_name: ModelName = best_metrics.model
    best_oof_preds = oof_preds_by_model[best_model_name]
    best_oof_nearest_m = oof_nearest_by_model.get(best_model_name)

    # 2. Automatic leakage ablation comparison (RQ3)
    comparison_strategy: CVStrategy = (
        "random_kfold" if spec.cv_strategy != "random_kfold" else "spatial_block"
    )
    leakage_comparison: list[ModelMetrics] = []
    for model_name in spec.models:
        comp_metrics, _, _, _ = evaluate_model_cv(
            model_name=model_name,
            coords_metric=coords_metric,
            X_urban=X_static_sensors,
            y=y,
            sensor_names=sensor_names,
            strategy=comparison_strategy,
            n_splits=spec.n_splits,
            aux_data=aux_data,
            model_kwargs=model_kwargs,
            confidence_level=spec.confidence_level,
            random_state=spec.random_state,
            kde_poi_catalog=active_kde_catalog,
            kde_categories=categories if active_kde_catalog is not None else None,
            kde_bandwidths_m=spec.kde_bandwidths_m if active_kde_catalog is not None else None,
            kde_kernel=spec.kde_kernel,
            tune_bandwidth_nested=spec.tune_bandwidth_nested,
            include_temporal_interactions=spec.include_temporal_interactions,
            timestamp_used=timestamp_used,
        )
        leakage_comparison.append(comp_metrics)

    # 3. Resolve final geographic feature matrices (identical columns for sensors & grid)
    selected_bandwidth_m: float | None = None
    kde_layer_names: list[str] = []
    grid_kde_layers: dict[str, list[float]] = {}
    X_final_sensors: pd.DataFrame | None = X_static_sensors
    X_final_grid: pd.DataFrame | None = X_static_grid

    if active_kde_catalog is not None:
        if spec.tune_bandwidth_nested and len(spec.kde_bandwidths_m) > 1:
            inner_strat: CVStrategy = (
                "spatial_block"
                if spec.cv_strategy == "loso" and len(y) > 10
                else spec.cv_strategy
            )
            selected_bandwidth_m = select_bandwidth_nested_cv(
                coords_metric=coords_metric,
                y=y,
                sensor_names=sensor_names,
                poi_catalog=active_kde_catalog,
                categories=categories,
                bandwidths_m=spec.kde_bandwidths_m,
                model_name=best_model_name,
                model_kwargs=model_kwargs,
                aux_data=aux_data,
                kernel=spec.kde_kernel,
                strategy=inner_strat,
                n_splits=spec.n_splits,
                random_state=spec.random_state,
                include_temporal_interactions=spec.include_temporal_interactions,
                timestamp_used=timestamp_used,
            )
        else:
            selected_bandwidth_m = float(
                spec.kde_bandwidths_m[len(spec.kde_bandwidths_m) // 2]
            )

        kde_sensors_df = compute_kde_feature_matrix(
            coords_metric,
            poi_catalog=active_kde_catalog,
            categories=categories,
            bandwidth_m=selected_bandwidth_m,
            kernel=spec.kde_kernel,
        )
        kde_grid_df = compute_kde_feature_matrix(
            grid_coords_metric,
            poi_catalog=active_kde_catalog,
            categories=categories,
            bandwidth_m=selected_bandwidth_m,
            kernel=spec.kde_kernel,
        )

        kde_layer_names = list(categories)
        grid_kde_layers = {
            cat: [
                round(float(v), 4)
                for v in kde_grid_df[f"kde_{cat}_km2"].to_numpy(dtype=float)
            ]
            for cat in categories
        }

        if spec.include_temporal_interactions:
            kde_sensors_df = apply_temporal_interactions(kde_sensors_df, timestamp_used)
            kde_grid_df = apply_temporal_interactions(kde_grid_df, timestamp_used)

        X_final_sensors = kde_sensors_df
        X_final_grid = kde_grid_df[kde_sensors_df.columns] if kde_sensors_df is not None else None

    # 4. Fit best model on full cleaned training set and predict metric grid
    best_estimator = create_model(best_model_name, **model_kwargs)
    best_estimator.fit(coords_metric, X_final_sensors, y, aux_data=aux_data)
    grid_preds = best_estimator.predict(grid_coords_metric, X_final_grid)

    raw_importances = best_estimator.feature_importances()
    feature_importances = [
        FeatureImportanceItem(feature=feat, importance=round(float(val), 4))
        for feat, val in raw_importances.items()
    ]

    # 5. Optional 4-way geographic ablation (RQ1)
    geo_ablation: list[GeoAblationRow] = []
    if spec.run_geo_ablation and poi_catalog is not None:
        ml_candidates = [
            m for m in metrics_list if m.model in ("rfsi", "regression_kriging", "hist_gb")
        ]
        if ml_candidates:
            ablation_model: ModelName = min(ml_candidates, key=lambda m: m.rmse).model
        else:
            ablation_model = "rfsi"
            geo_warnings.append(
                f"Selected model(s) {spec.models} are pure-spatial estimators that ignore "
                "geographic covariates; geographic ablation was evaluated using 'rfsi'."
            )
        geo_ablation = evaluate_geo_ablation(
            model_name=ablation_model,
            coords_metric=coords_metric,
            y=y,
            sensor_names=sensor_names,
            sensor_gdf_metric=sensors_sub_gdf,
            grid_gdf_metric=grid_gdf,
            poi_catalog=poi_catalog,
            categories=categories,
            study_bounds_metric=study_bounds_metric,
            resolution_m=spec.grid_resolution_m,
            kde_bandwidths_m=spec.kde_bandwidths_m,
            kde_kernel=spec.kde_kernel,
            tune_bandwidth_nested=spec.tune_bandwidth_nested,
            fake_map_method=spec.fake_map_method,
            n_fake_map_replicates=spec.n_fake_map_replicates,
            strategy=spec.cv_strategy,
            n_splits=spec.n_splits,
            aux_data=aux_data,
            model_kwargs=model_kwargs,
            confidence_level=spec.confidence_level,
            random_state=spec.random_state,
        )

    # 6. Conformal uncertainty intervals scaled by consistent fold-wise nearest-sensor distance
    sensor_tree = cKDTree(coords_metric)
    train_nn_dists, _ = sensor_tree.query(coords_metric, k=2)
    train_nearest_m = np.asarray(train_nn_dists[:, 1], dtype=float)
    grid_nn_dists, _ = sensor_tree.query(grid_coords_metric, k=1)
    grid_nearest_m = np.asarray(grid_nn_dists, dtype=float)

    cal_scale_proxy = (
        best_oof_nearest_m
        if best_oof_nearest_m is not None
        and len(best_oof_nearest_m) == len(y)
        and np.all(np.isfinite(best_oof_nearest_m))
        else train_nearest_m
    )

    calibrator = SplitConformalCalibrator(
        confidence_level=spec.confidence_level,
        local_scaling=True,
    )
    calibrator.fit(y, best_oof_preds, scale_proxy=cal_scale_proxy)
    grid_lower, grid_upper, _ = calibrator.predict_intervals(
        grid_preds, scale_proxy=grid_nearest_m
    )

    # 7. Area of Applicability (Meyer & Pebesma 2021)
    geo_weights: np.ndarray | None = None
    if X_final_sensors is not None and raw_importances:
        w = np.array(
            [float(raw_importances.get(col, 0.0)) for col in X_final_sensors.columns],
            dtype=float,
        )
        if np.sum(w) > 0:
            geo_weights = w

    aoa = AreaOfApplicability(threshold_method="iqr")
    aoa.fit(X_final_sensors, coords_metric, feature_weights=geo_weights)
    di_scores, aoa_threshold, within_aoa = aoa.score(X_final_grid, grid_coords_metric)
    aoa_coverage_fraction = float(np.mean(within_aoa)) if len(within_aoa) > 0 else 1.0

    # 8. Assemble grid predictions and sensor diagnostic observations
    cell_ids = grid_gdf["cell_id"].to_numpy(dtype=int)
    grid_lons = grid_gdf["lon"].to_numpy(dtype=float)
    grid_lats = grid_gdf["lat"].to_numpy(dtype=float)

    grid_predictions: list[GridCellPrediction] = []
    for i in range(len(grid_gdf)):
        pred_i = float(grid_preds[i])
        lo_i = float(min(grid_lower[i], pred_i))
        hi_i = float(max(grid_upper[i], pred_i))
        grid_predictions.append(
            GridCellPrediction(
                cell_id=int(cell_ids[i]),
                lon=round(float(grid_lons[i]), 6),
                lat=round(float(grid_lats[i]), 6),
                prediction=round(pred_i, 4),
                lower=round(lo_i, 4),
                upper=round(hi_i, 4),
                interval_width=round(hi_i - lo_i, 4),
                nearest_sensor_m=round(float(grid_nearest_m[i]), 2),
                di_score=round(float(di_scores[i]), 4),
                within_aoa=bool(within_aoa[i]),
            )
        )

    sensor_lons = target_df["lon"].to_numpy(dtype=float)
    sensor_lats = target_df["lat"].to_numpy(dtype=float)
    sensor_points: list[SensorObservationPoint] = []
    for i in range(len(target_df)):
        obs_i = float(y[i])
        oof_i = float(best_oof_preds[i])
        sensor_points.append(
            SensorObservationPoint(
                sensor_name=str(sensor_names[i]),
                lon=round(float(sensor_lons[i]), 6),
                lat=round(float(sensor_lats[i]), 6),
                observed=round(obs_i, 4),
                oof_prediction=round(oof_i, 4),
                residual=round(obs_i - oof_i, 4),
            )
        )

    # 9. Optional sparsity stress test (RQ2) — strictly re-tune KDE bandwidth per fraction
    sparsity_curve: list[SparsityPoint] = []
    if spec.run_sparsity_stress_test:
        sparsity_curve = run_sparsity_stress_test(
            models=spec.models,
            coords_metric=coords_metric,
            X_urban=X_static_sensors,
            y=y,
            sensor_names=sensor_names,
            sparsity_fractions=spec.sparsity_fractions,
            cv_strategy=spec.cv_strategy,
            n_splits=spec.n_splits,
            aux_data=aux_data,
            model_kwargs=model_kwargs,
            confidence_level=spec.confidence_level,
            random_state=spec.random_state,
            kde_poi_catalog=active_kde_catalog,
            kde_categories=categories if active_kde_catalog is not None else None,
            kde_bandwidths_m=spec.kde_bandwidths_m if active_kde_catalog is not None else None,
            kde_kernel=spec.kde_kernel,
            tune_bandwidth_nested=spec.tune_bandwidth_nested,
            include_temporal_interactions=spec.include_temporal_interactions,
            timestamp_used=timestamp_used,
        )

    # 10. Sensor placement recommendations
    recommended_sensors: list[SensorRecommendation] = []
    if spec.suggest_new_sensors > 0:
        min_spacing_m = max(750.0, float(spec.grid_resolution_m))
        recommended_sensors = recommend_new_sensors(
            grid_predictions=grid_predictions,
            grid_coords_metric=grid_coords_metric,
            sensor_coords_metric=coords_metric,
            n_suggestions=spec.suggest_new_sensors,
            min_spacing_m=min_spacing_m,
        )

    # 11. Summary notes for researcher / UI display
    summary_notes: list[str] = [
        (
            f"Best model under {spec.cv_strategy} (geo_mode={effective_geo_mode}): {best_model_name} "
            f"(RMSE={best_metrics.rmse:.3f}, MAE={best_metrics.mae:.3f}, R²={best_metrics.r2:.3f})."
        ),
        (
            f"Conformal calibration ({int(round(spec.confidence_level * 100))}% target): "
            f"OOF coverage PICP={(best_metrics.picp or 0.0) * 100:.1f}%, "
            f"mean width MPIW={best_metrics.mpiw or 0.0:.3f}."
        ),
        (
            f"Area of Applicability covers {aoa_coverage_fraction * 100:.1f}% of the "
            f"{len(grid_predictions)} metric grid cells ({spec.grid_resolution_m:.0f} m resolution, "
            f"CRS {dataset.crs_metric})."
        ),
    ]

    if selected_bandwidth_m is not None:
        summary_notes.append(
            f"KDE density layers ({spec.kde_kernel}, points/km²) evaluated at bandwidth "
            f"h={selected_bandwidth_m:.0f} m across {len(geo_categories_used)} mechanism-guided "
            f"categories: {', '.join(geo_categories_used)}."
        )

    if geo_ablation:
        kde_row = next((r for r in geo_ablation if r.geo_mode == "kde"), None)
        fake_row = next((r for r in geo_ablation if r.geo_mode == "fake_map_control"), None)
        none_row = next((r for r in geo_ablation if r.geo_mode == "none"), None)
        if kde_row and fake_row and none_row:
            d_fake = kde_row.rmse - fake_row.rmse
            d_none = kde_row.rmse - none_row.rmse
            verdict = (
                "REAL GEOGRAPHIC SIGNAL VERIFIED"
                if (d_fake < 0.0 and d_none < 0.0)
                else "NO VERIFIED GAIN OVER PLACEBO"
            )
            summary_notes.append(
                f"Geo Ablation ({kde_row.model}, {verdict}): KDE RMSE={kde_row.rmse:.3f} vs "
                f"Fake-Map Placebo={fake_row.rmse:.3f} (±{fake_row.rmse_std or 0.0:.3f}, Δ={d_fake:+.3f}) "
                f"and No-Geo={none_row.rmse:.3f} (Δ={d_none:+.3f})."
            )

    if best_metrics.morans_i_residuals is not None:
        if abs(best_metrics.morans_i_residuals) > 0.25:
            summary_notes.append(
                f"Residual Moran's I = {best_metrics.morans_i_residuals:.3f} indicates "
                "notable remaining spatial autocorrelation in errors."
            )
        else:
            summary_notes.append(
                f"Residual Moran's I = {best_metrics.morans_i_residuals:.3f} indicates "
                "low remaining spatial autocorrelation."
            )

    comp_for_best = next((m for m in leakage_comparison if m.model == best_model_name), None)
    if comp_for_best is not None:
        delta = best_metrics.rmse - comp_for_best.rmse
        summary_notes.append(
            f"CV ablation ({spec.cv_strategy} vs {comparison_strategy}) for {best_model_name}: "
            f"RMSE {best_metrics.rmse:.3f} vs {comp_for_best.rmse:.3f} (Δ={delta:+.3f})."
        )

    if recommended_sensors:
        top_rec = recommended_sensors[0]
        summary_notes.append(
            f"Top recommended sensor site (#1) at ({top_rec.lat:.4f}, {top_rec.lon:.4f}) "
            f"is {top_rec.nearest_sensor_m:.0f} m from existing coverage with interval width "
            f"{top_rec.uncertainty_width:.2f}."
        )

    city_geojson = _sanitize_json_value(json.loads(dataset.city.to_json()))
    content_sig = f"{len(target_df)}|{float(np.sum(y)):.4f}|{float(np.sum(coords_metric)):.2f}"
    experiment_id = _build_experiment_id(spec, timestamp_used, content_sig=content_sig)

    return ExperimentResult(
        experiment_id=experiment_id,
        spec=spec,
        timestamp_used=timestamp_used,
        best_model=best_model_name,
        metrics=metrics_list,
        leakage_comparison=leakage_comparison,
        geo_ablation=geo_ablation,
        selected_bandwidth_m=(
            round(float(selected_bandwidth_m), 2)
            if selected_bandwidth_m is not None
            else None
        ),
        geo_categories_used=geo_categories_used,
        kde_layer_names=kde_layer_names,
        grid_kde_layers=grid_kde_layers,
        geo_warnings=geo_warnings,
        sparsity_curve=sparsity_curve,
        feature_importances=feature_importances,
        sensors=sensor_points,
        grid_predictions=grid_predictions,
        city_geojson=city_geojson,
        recommended_sensors=recommended_sensors,
        aoa_coverage_fraction=round(aoa_coverage_fraction, 4),
        aoa_threshold=round(float(aoa_threshold), 4),
        summary_notes=summary_notes,
    )
