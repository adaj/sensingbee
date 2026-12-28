"""Spatial cross-validation, Moran's I residual diagnostics, and sparsity stress testing."""

from __future__ import annotations

import time
from typing import Any, Iterator, Sequence

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold

from sensingbee.kde import (
    apply_temporal_interactions,
    compute_cell_count_features,
    compute_kde_feature_matrix,
    generate_fake_poi_catalog,
    select_bandwidth_nested_cv,
)
from sensingbee.models import AuxDataMapping, create_model
from sensingbee.schemas import (
    CVStrategy,
    FakeMapMethod,
    GeoAblationRow,
    KDEKernel,
    ModelMetrics,
    ModelName,
    SparsityPoint,
)
from sensingbee.uncertainty import SplitConformalCalibrator


def iter_spatial_splits(
    sensor_names: Sequence[str] | np.ndarray,
    coords_metric: np.ndarray,
    strategy: CVStrategy = "loso",
    n_splits: int = 5,
    random_state: int = 42,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield ``(train_idx, test_idx)`` splits for spatial or ablation cross-validation.

    Under ``"loso"`` and ``"spatial_block"``, all rows belonging to a sensor are kept
    strictly in the same fold so no sensor ever appears in both training and test sets.
    Under ``"random_kfold"``, standard shuffled K-Fold is used strictly for spatial
    leakage ablation studies (RQ3).
    """
    names = np.asarray(sensor_names, dtype=str)
    coords = np.asarray(coords_metric, dtype=float)
    n_rows = len(names)
    if n_rows < 2:
        raise ValueError("At least 2 observations are required for cross-validation.")

    if strategy == "random_kfold":
        k_eff = min(int(n_splits), n_rows)
        if k_eff < 2:
            raise ValueError("n_splits must be at least 2.")
        kf = KFold(n_splits=k_eff, shuffle=True, random_state=int(random_state))
        for train_idx, test_idx in kf.split(np.arange(n_rows)):
            yield train_idx.astype(int), test_idx.astype(int)
        return

    # Group row indices by unique sensor name in deterministic sorted order
    unique_sensors = sorted(set(names.tolist()))
    n_unique = len(unique_sensors)
    if n_unique < 2:
        raise ValueError(f"Strategy '{strategy}' requires at least 2 unique sensors.")

    sensor_to_rows: dict[str, np.ndarray] = {
        s: np.flatnonzero(names == s) for s in unique_sensors
    }

    if strategy == "loso":
        all_idx = np.arange(n_rows, dtype=int)
        for s in unique_sensors:
            test_idx = sensor_to_rows[s]
            mask = np.ones(n_rows, dtype=bool)
            mask[test_idx] = False
            train_idx = all_idx[mask]
            if len(train_idx) > 0 and len(test_idx) > 0:
                yield train_idx, test_idx
        return

    if strategy == "spatial_block":
        k_eff = min(int(n_splits), n_unique)
        if k_eff < 2:
            raise ValueError("spatial_block requires at least 2 spatial blocks.")
        unique_coords = np.vstack(
            [np.mean(coords[sensor_to_rows[s]], axis=0) for s in unique_sensors]
        )
        n_distinct = len(np.unique(np.round(unique_coords, 6), axis=0))
        if n_distinct < 2:
            # Degenerate all-coincident coordinates: deterministic sensor-index grouping
            labels = np.arange(n_unique, dtype=int) % k_eff
        else:
            km_k = min(k_eff, n_distinct)
            km = KMeans(n_clusters=km_k, n_init=10, random_state=int(random_state))
            labels = km.fit_predict(unique_coords)
            if len(set(labels.tolist())) < 2:
                labels = np.arange(n_unique, dtype=int) % k_eff

        all_idx = np.arange(n_rows, dtype=int)
        for cluster_id in sorted(set(labels.tolist())):
            block_sensors = [
                unique_sensors[i] for i, lbl in enumerate(labels) if lbl == cluster_id
            ]
            test_idx = np.sort(np.concatenate([sensor_to_rows[s] for s in block_sensors]))
            mask = np.ones(n_rows, dtype=bool)
            mask[test_idx] = False
            train_idx = all_idx[mask]
            if len(train_idx) > 0 and len(test_idx) > 0:
                yield train_idx, test_idx
        return

    raise ValueError(f"Unsupported CV strategy: {strategy!r}")


def compute_morans_i(
    coords_metric: np.ndarray,
    residuals: np.ndarray,
    k: int = 5,
) -> float | None:
    """Compute global Moran's I on model residuals using row-standardized kNN weights."""
    coords = np.asarray(coords_metric, dtype=float)
    res = np.asarray(residuals, dtype=float).ravel()
    n = len(res)
    if int(k) < 1 or n < 3 or coords.ndim != 2 or coords.shape[1] != 2 or len(coords) != n:
        return None
    if not (np.all(np.isfinite(res)) and np.all(np.isfinite(coords))):
        return None

    z = res - float(np.mean(res))
    denom = float(np.sum(z**2))
    if denom <= 1e-12:
        return None

    k_eff = min(int(k), n - 1)
    tree = cKDTree(coords)
    _, idxs = tree.query(coords, k=k_eff + 1)
    if idxs.ndim == 1:
        idxs = idxs[:, None]

    # Explicitly exclude own row_id (handles coincident sensor coordinates accurately)
    row_ids = np.arange(n)[:, None]
    is_self = idxs == row_ids
    order = np.argsort(is_self.astype(np.int8), axis=1, kind="stable")[:, :k_eff]
    nbr_idxs = np.take_along_axis(idxs, order, axis=1)
    weight = 1.0 / float(k_eff)

    # Numerator: sum_i sum_{j in N(i)} w_ij * z_i * z_j
    nbr_z = z[nbr_idxs]  # (n, k_eff)
    num = float(np.sum(z[:, None] * nbr_z) * weight)
    s0 = float(n)  # Each row sums to 1.0

    morans_i = (float(n) / s0) * (num / denom)
    if not np.isfinite(morans_i):
        return None
    return float(morans_i)


def _filter_aux_for_fold(
    aux_data: AuxDataMapping | None,
    test_sensor_names: set[str],
    test_coords: np.ndarray,
) -> AuxDataMapping | None:
    """Strictly remove all test-fold sensors from auxiliary cross-sensor tables."""
    if not aux_data:
        return None

    test_tree = cKDTree(test_coords) if len(test_coords) > 0 else None
    filtered: AuxDataMapping = {}

    for var_name, payload in aux_data.items():
        a_coords = np.asarray(payload[0], dtype=float)
        a_vals = np.asarray(payload[1], dtype=float).ravel()
        if len(a_coords) == 0:
            continue

        keep = np.ones(len(a_coords), dtype=bool)
        has_names = len(payload) >= 3 and payload[2] is not None
        a_names = np.asarray(payload[2], dtype=str) if has_names else None
        if a_names is not None:
            keep &= ~np.isin(a_names, list(test_sensor_names))

        if test_tree is not None and np.any(keep):
            dists, _ = test_tree.query(a_coords, k=1)
            keep &= np.asarray(dists, dtype=float) > 1e-6

        if np.any(keep):
            if a_names is not None:
                filtered[var_name] = (a_coords[keep], a_vals[keep], a_names[keep])
            else:
                filtered[var_name] = (a_coords[keep], a_vals[keep])

    return filtered if filtered else None


def _slice_urban(X_urban: pd.DataFrame | None, idx: np.ndarray) -> pd.DataFrame | None:
    if X_urban is None:
        return None
    return X_urban.iloc[idx].reset_index(drop=True)


def _concat_feature_frames(
    left: pd.DataFrame | None,
    right: pd.DataFrame | None,
) -> pd.DataFrame | None:
    parts: list[pd.DataFrame] = []
    if left is not None and left.shape[1] > 0:
        parts.append(left.reset_index(drop=True))
    if right is not None and right.shape[1] > 0:
        parts.append(right.reset_index(drop=True))
    if not parts:
        return None
    if len(parts) == 1:
        return parts[0]
    return pd.concat(parts, axis=1)


def evaluate_model_cv(
    model_name: ModelName,
    coords_metric: np.ndarray,
    X_urban: pd.DataFrame | None,
    y: np.ndarray,
    sensor_names: Sequence[str] | np.ndarray,
    strategy: CVStrategy = "loso",
    n_splits: int = 5,
    aux_data: AuxDataMapping | None = None,
    model_kwargs: dict[str, Any] | None = None,
    confidence_level: float = 0.90,
    random_state: int = 42,
    kde_poi_catalog: dict[str, gpd.GeoDataFrame] | None = None,
    kde_categories: Sequence[str] | None = None,
    kde_bandwidths_m: Sequence[float] | None = None,
    kde_kernel: KDEKernel = "gaussian",
    tune_bandwidth_nested: bool = False,
    fold_bandwidths_out: list[float] | None = None,
    oof_nearest_m_out: list[float] | None = None,
    include_temporal_interactions: bool = False,
    timestamp_used: str | None = None,
) -> tuple[ModelMetrics, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate a spatial model with strict per-fold fitting and zero spatial leakage.

    When ``kde_poi_catalog`` and ``kde_categories`` are supplied with
    ``tune_bandwidth_nested=True``, the KDE bandwidth is tuned inside each outer CV
    fold strictly on that fold's training sensors so no outer test sensor ever
    influences bandwidth selection.

    Returns
    -------
    tuple[ModelMetrics, np.ndarray, np.ndarray, np.ndarray]
        ``(metrics, oof_preds, oof_lower, oof_upper)``.
    """
    coords = np.asarray(coords_metric, dtype=float)
    y_arr = np.asarray(y, dtype=float).ravel()
    names = np.asarray(sensor_names, dtype=str)
    n = len(y_arr)
    kwargs = dict(model_kwargs or {})
    kwargs.setdefault("random_state", int(random_state))

    splits = list(
        iter_spatial_splits(
            names,
            coords,
            strategy=strategy,
            n_splits=n_splits,
            random_state=random_state,
        )
    )
    if not splits:
        raise ValueError(
            f"CV strategy '{strategy}' yielded zero valid splits for {n} observations."
        )

    use_dynamic_kde = (
        kde_poi_catalog is not None
        and kde_categories is not None
        and len(kde_categories) > 0
        and kde_bandwidths_m is not None
        and len(kde_bandwidths_m) > 0
    )
    bw_candidates = (
        sorted(set(float(b) for b in kde_bandwidths_m if b > 0))
        if use_dynamic_kde and kde_bandwidths_m is not None
        else []
    )
    model_uses_covariates = model_name not in ("idw", "ordinary_kriging")

    oof_preds = np.full(n, np.nan, dtype=float)
    oof_nearest_m = np.full(n, np.nan, dtype=float)

    t0 = time.perf_counter()
    for train_idx, test_idx in splits:
        test_names_set = set(names[test_idx].tolist())
        aux_train = _filter_aux_for_fold(aux_data, test_names_set, coords[test_idx])

        X_tr = _slice_urban(X_urban, train_idx)
        X_te = _slice_urban(X_urban, test_idx)

        if use_dynamic_kde and kde_poi_catalog is not None and kde_categories is not None:
            if tune_bandwidth_nested and len(bw_candidates) > 1 and model_uses_covariates:
                # Inner spatial CV strictly on outer training fold sensors (zero outer test leakage!)
                inner_strategy: CVStrategy = (
                    "spatial_block"
                    if strategy == "loso" and len(train_idx) > 10
                    else strategy
                )
                fold_bw = select_bandwidth_nested_cv(
                    coords_metric=coords[train_idx],
                    y=y_arr[train_idx],
                    sensor_names=names[train_idx],
                    poi_catalog=kde_poi_catalog,
                    categories=kde_categories,
                    bandwidths_m=bw_candidates,
                    model_name=model_name,
                    model_kwargs=kwargs,
                    aux_data=aux_train,
                    kernel=kde_kernel,
                    strategy=inner_strategy,
                    n_splits=min(int(n_splits), max(2, len(train_idx) // 2)),
                    random_state=random_state,
                    X_base=X_tr,
                    include_temporal_interactions=include_temporal_interactions,
                    timestamp_used=timestamp_used,
                )
            else:
                fold_bw = bw_candidates[len(bw_candidates) // 2]

            if fold_bandwidths_out is not None:
                fold_bandwidths_out.append(float(fold_bw))

            kde_tr = compute_kde_feature_matrix(
                coords[train_idx],
                poi_catalog=kde_poi_catalog,
                categories=kde_categories,
                bandwidth_m=fold_bw,
                kernel=kde_kernel,
            )
            kde_te = compute_kde_feature_matrix(
                coords[test_idx],
                poi_catalog=kde_poi_catalog,
                categories=kde_categories,
                bandwidth_m=fold_bw,
                kernel=kde_kernel,
            )
            if include_temporal_interactions:
                kde_tr = apply_temporal_interactions(kde_tr, timestamp_used)
                kde_te = apply_temporal_interactions(kde_te, timestamp_used)
            X_tr = _concat_feature_frames(X_tr, kde_tr)
            X_te = _concat_feature_frames(X_te, kde_te)

        model = create_model(model_name, **kwargs)
        model.fit(
            coords[train_idx],
            X_tr,
            y_arr[train_idx],
            aux_data=aux_train,
        )
        preds = model.predict(
            coords[test_idx],
            X_te,
        )
        oof_preds[test_idx] = preds

        # Record distance from each held-out sensor to nearest training sensor
        tr_tree = cKDTree(coords[train_idx])
        nn_d, _ = tr_tree.query(coords[test_idx], k=1)
        oof_nearest_m[test_idx] = np.asarray(nn_d, dtype=float)

    fit_seconds = time.perf_counter() - t0

    valid_mask = np.isfinite(oof_preds)
    if not np.all(valid_mask):
        oof_preds[~valid_mask] = float(np.mean(y_arr))
    finite_nn = oof_nearest_m[np.isfinite(oof_nearest_m)]
    fallback_nn = float(np.median(finite_nn)) if finite_nn.size > 0 else 1.0
    oof_nearest_m = np.where(np.isfinite(oof_nearest_m), oof_nearest_m, fallback_nn)

    if oof_nearest_m_out is not None:
        oof_nearest_m_out.clear()
        oof_nearest_m_out.extend(oof_nearest_m.tolist())

    # Cross-conformal out-of-sample intervals (initialized safely to NaN, never uninitialized memory)
    oof_lower = np.full(n, np.nan, dtype=float)
    oof_upper = np.full(n, np.nan, dtype=float)
    for _, test_idx in splits:
        cal_mask = np.ones(n, dtype=bool)
        cal_mask[test_idx] = False
        cal_idx = np.flatnonzero(cal_mask)
        if len(cal_idx) < 2:
            cal_idx = np.arange(n)
        cal = SplitConformalCalibrator(confidence_level=confidence_level, local_scaling=True)
        cal.fit(y_arr[cal_idx], oof_preds[cal_idx], scale_proxy=oof_nearest_m[cal_idx])
        lo, hi, _ = cal.predict_intervals(oof_preds[test_idx], scale_proxy=oof_nearest_m[test_idx])
        oof_lower[test_idx] = lo
        oof_upper[test_idx] = hi

    if not (np.all(np.isfinite(oof_lower)) and np.all(np.isfinite(oof_upper))):
        raise RuntimeError("Conformal OOF calibration produced non-finite interval bounds.")

    rmse = float(root_mean_squared_error(y_arr, oof_preds))
    mae = float(mean_absolute_error(y_arr, oof_preds))
    r2 = float(r2_score(y_arr, oof_preds)) if np.var(y_arr) > 1e-12 else 0.0
    bias = float(np.mean(oof_preds - y_arr))
    residuals = y_arr - oof_preds
    morans_i = compute_morans_i(coords, residuals, k=min(5, max(1, n - 1)))

    picp = float(np.mean((y_arr >= oof_lower) & (y_arr <= oof_upper)))
    mpiw = float(np.mean(oof_upper - oof_lower))

    metrics = ModelMetrics(
        model=model_name,
        cv_strategy=strategy,
        rmse=round(rmse, 4),
        mae=round(mae, 4),
        r2=round(r2, 4),
        bias=round(bias, 4),
        morans_i_residuals=round(morans_i, 4) if morans_i is not None else None,
        picp=round(picp, 4),
        mpiw=round(mpiw, 4),
        fit_seconds=round(fit_seconds, 4),
        n_eval_points=int(n),
    )
    return metrics, oof_preds, oof_lower, oof_upper


def run_sparsity_stress_test(
    models: Sequence[ModelName],
    coords_metric: np.ndarray,
    X_urban: pd.DataFrame | None,
    y: np.ndarray,
    sensor_names: Sequence[str] | np.ndarray,
    sparsity_fractions: Sequence[float] = (1.0, 0.75, 0.50, 0.25),
    cv_strategy: CVStrategy = "loso",
    n_splits: int = 5,
    aux_data: AuxDataMapping | None = None,
    model_kwargs: dict[str, Any] | None = None,
    confidence_level: float = 0.90,
    random_state: int = 42,
    kde_poi_catalog: dict[str, gpd.GeoDataFrame] | None = None,
    kde_categories: Sequence[str] | None = None,
    kde_bandwidths_m: Sequence[float] | None = None,
    kde_kernel: KDEKernel = "gaussian",
    tune_bandwidth_nested: bool = False,
    include_temporal_interactions: bool = False,
    timestamp_used: str | None = None,
) -> list[SparsityPoint]:
    """Evaluate degradation of interpolation accuracy and uncertainty under sensor thinning.

    Subsamples unique sensors monotonically across ``sparsity_fractions``, filters both
    named (3-tuple) and coordinate-only (2-tuple) auxiliary tables strictly to retained
    sensors, and re-runs nested KDE bandwidth selection inside each thinned subset so
    dropped sensors never leak into bandwidth tuning.
    """
    coords = np.asarray(coords_metric, dtype=float)
    y_arr = np.asarray(y, dtype=float).ravel()
    names = np.asarray(sensor_names, dtype=str)

    unique_sensors = sorted(set(names.tolist()))
    n_unique_total = len(unique_sensors)
    if n_unique_total < 4:
        return []

    results: list[SparsityPoint] = []
    # Deterministic permutation of unique sensors so nested subsets shrink monotonically
    rng = np.random.default_rng(int(random_state))
    perm_sensors = np.asarray(unique_sensors, dtype=str)[rng.permutation(n_unique_total)]

    for frac in sparsity_fractions:
        if not np.isfinite(frac) or frac <= 0.0:
            continue
        f = float(np.clip(frac, 0.05, 1.0))
        n_keep = max(4, int(round(f * n_unique_total)))
        n_keep = min(n_keep, n_unique_total)
        if n_keep < 4:
            continue

        if n_keep < n_unique_total:
            kept_set = set(perm_sensors[:n_keep].tolist())
            sub_idx = np.flatnonzero(np.isin(names, list(kept_set)))
        else:
            kept_set = set(unique_sensors)
            sub_idx = np.arange(len(y_arr), dtype=int)

        sub_coords = coords[sub_idx]
        sub_y = y_arr[sub_idx]
        sub_names = names[sub_idx]
        sub_urban = _slice_urban(X_urban, sub_idx)

        # Keep auxiliary observations excluding ONLY sensors dropped at this sparsity fraction
        sub_aux: AuxDataMapping | None = None
        if aux_data:
            if n_keep >= n_unique_total:
                sub_aux = aux_data
            else:
                dropped_sensors = set(unique_sensors) - kept_set
                dropped_mask = np.isin(names, list(dropped_sensors))
                dropped_coords = coords[dropped_mask]
                dropped_tree = cKDTree(dropped_coords) if len(dropped_coords) > 0 else None
                sub_aux_dict: AuxDataMapping = {}
                for var_name, payload in aux_data.items():
                    a_coords = np.asarray(payload[0], dtype=float)
                    a_vals = np.asarray(payload[1], dtype=float).ravel()
                    if len(a_coords) == 0:
                        continue
                    if len(payload) >= 3 and payload[2] is not None:
                        a_names = np.asarray(payload[2], dtype=str)
                        keep_a = ~np.isin(a_names, list(dropped_sensors))
                        if np.any(keep_a):
                            sub_aux_dict[var_name] = (
                                a_coords[keep_a],
                                a_vals[keep_a],
                                a_names[keep_a],
                            )
                    else:
                        if dropped_tree is not None:
                            d_drop, _ = dropped_tree.query(a_coords, k=1)
                            keep_a = np.asarray(d_drop, dtype=float) > 1e-6
                        else:
                            keep_a = np.ones(len(a_coords), dtype=bool)
                        if np.any(keep_a):
                            sub_aux_dict[var_name] = (a_coords[keep_a], a_vals[keep_a])
                sub_aux = sub_aux_dict if sub_aux_dict else None

        eff_splits = min(int(n_splits), max(2, n_keep // 2))
        for m_name in models:
            m_metrics, _, _, _ = evaluate_model_cv(
                model_name=m_name,
                coords_metric=sub_coords,
                X_urban=sub_urban,
                y=sub_y,
                sensor_names=sub_names,
                strategy=cv_strategy,
                n_splits=eff_splits,
                aux_data=sub_aux,
                model_kwargs=model_kwargs,
                confidence_level=confidence_level,
                random_state=random_state,
                kde_poi_catalog=kde_poi_catalog,
                kde_categories=kde_categories,
                kde_bandwidths_m=kde_bandwidths_m,
                kde_kernel=kde_kernel,
                tune_bandwidth_nested=tune_bandwidth_nested,
                include_temporal_interactions=include_temporal_interactions,
                timestamp_used=timestamp_used,
            )
            results.append(
                SparsityPoint(
                    retained_fraction=round(f, 3),
                    n_sensors=int(n_keep),
                    model=m_name,
                    rmse=m_metrics.rmse,
                    mae=m_metrics.mae,
                    r2=m_metrics.r2,
                    mean_interval_width=m_metrics.mpiw,
                )
            )

    return results


def evaluate_geo_ablation(
    model_name: ModelName,
    coords_metric: np.ndarray,
    y: np.ndarray,
    sensor_names: Sequence[str] | np.ndarray,
    sensor_gdf_metric: gpd.GeoDataFrame,
    grid_gdf_metric: gpd.GeoDataFrame,
    poi_catalog: dict[str, gpd.GeoDataFrame],
    categories: Sequence[str],
    study_bounds_metric: tuple[float, float, float, float],
    resolution_m: float = 500.0,
    kde_bandwidths_m: Sequence[float] = (100.0, 300.0, 1000.0),
    kde_kernel: KDEKernel = "gaussian",
    tune_bandwidth_nested: bool = True,
    fake_map_method: FakeMapMethod = "rotate_shift",
    n_fake_map_replicates: int = 3,
    strategy: CVStrategy = "loso",
    n_splits: int = 5,
    aux_data: AuxDataMapping | None = None,
    model_kwargs: dict[str, Any] | None = None,
    confidence_level: float = 0.90,
    random_state: int = 42,
) -> list[GeoAblationRow]:
    """Run controlled 4-way geographic ablation (RQ1).

    Compares the exact same model and spatial CV splits across:
    1. ``none`` — no static geographic layers
    2. ``cell_count`` — naive polygon cell POI counts
    3. ``kde`` — exact sensor-coordinate KDE (points/km²) with nested bandwidth tuning
    4. ``fake_map_control`` — Spatial Placebo averaged over ``n_fake_map_replicates`` seeds
    """
    cats = list(categories)
    bws = sorted(set(float(b) for b in kde_bandwidths_m if b > 0))
    if not bws:
        bws = [300.0]

    # 1. No-geography baseline
    m_none, _, _, _ = evaluate_model_cv(
        model_name=model_name,
        coords_metric=coords_metric,
        X_urban=None,
        y=y,
        sensor_names=sensor_names,
        strategy=strategy,
        n_splits=n_splits,
        aux_data=aux_data,
        model_kwargs=model_kwargs,
        confidence_level=confidence_level,
        random_state=random_state,
    )

    # 2. Cell-count baseline
    cell_sensor_df, _, _ = compute_cell_count_features(
        sensor_gdf_metric=sensor_gdf_metric,
        grid_gdf_metric=grid_gdf_metric,
        poi_catalog=poi_catalog,
        categories=cats,
        resolution_m=resolution_m,
    )
    m_cell, _, _, _ = evaluate_model_cv(
        model_name=model_name,
        coords_metric=coords_metric,
        X_urban=cell_sensor_df,
        y=y,
        sensor_names=sensor_names,
        strategy=strategy,
        n_splits=n_splits,
        aux_data=aux_data,
        model_kwargs=model_kwargs,
        confidence_level=confidence_level,
        random_state=random_state,
    )

    # 3. True KDE (exact sensor coordinates, nested bandwidth selection)
    kde_fold_bws: list[float] = []
    m_kde, _, _, _ = evaluate_model_cv(
        model_name=model_name,
        coords_metric=coords_metric,
        X_urban=None,
        y=y,
        sensor_names=sensor_names,
        strategy=strategy,
        n_splits=n_splits,
        aux_data=aux_data,
        model_kwargs=model_kwargs,
        confidence_level=confidence_level,
        random_state=random_state,
        kde_poi_catalog=poi_catalog,
        kde_categories=cats,
        kde_bandwidths_m=bws,
        kde_kernel=kde_kernel,
        tune_bandwidth_nested=tune_bandwidth_nested,
        fold_bandwidths_out=kde_fold_bws,
    )
    kde_selected_bw = float(np.median(kde_fold_bws)) if kde_fold_bws else bws[len(bws) // 2]

    # 4. Spatial Placebo (Fake Map Control) averaged over independent seeds
    n_reps = max(1, int(n_fake_map_replicates))
    fake_rmses: list[float] = []
    fake_maes: list[float] = []
    fake_r2s: list[float] = []
    fake_bws: list[float] = []

    for rep in range(n_reps):
        rep_seed = int(random_state) + 1009 * (rep + 1)
        fake_cat = generate_fake_poi_catalog(
            poi_catalog=poi_catalog,
            study_bounds_metric=study_bounds_metric,
            method=fake_map_method,
            seed=rep_seed,
        )
        rep_fold_bws: list[float] = []
        m_fake, _, _, _ = evaluate_model_cv(
            model_name=model_name,
            coords_metric=coords_metric,
            X_urban=None,
            y=y,
            sensor_names=sensor_names,
            strategy=strategy,
            n_splits=n_splits,
            aux_data=aux_data,
            model_kwargs=model_kwargs,
            confidence_level=confidence_level,
            random_state=random_state,
            kde_poi_catalog=fake_cat,
            kde_categories=cats,
            kde_bandwidths_m=bws,
            kde_kernel=kde_kernel,
            tune_bandwidth_nested=tune_bandwidth_nested,
            fold_bandwidths_out=rep_fold_bws,
        )
        fake_rmses.append(float(m_fake.rmse))
        fake_maes.append(float(m_fake.mae))
        fake_r2s.append(float(m_fake.r2))
        if rep_fold_bws:
            fake_bws.append(float(np.median(rep_fold_bws)))

    fake_rmse_mean = float(np.mean(fake_rmses))
    fake_rmse_std = float(np.std(fake_rmses, ddof=0))
    fake_mae_mean = float(np.mean(fake_maes))
    fake_r2_mean = float(np.mean(fake_r2s))
    fake_selected_bw = float(np.median(fake_bws)) if fake_bws else bws[len(bws) // 2]

    none_rmse = float(m_none.rmse)

    rows = [
        GeoAblationRow(
            geo_mode="none",
            model=model_name,
            cv_strategy=strategy,
            rmse=round(none_rmse, 4),
            rmse_std=None,
            mae=round(float(m_none.mae), 4),
            r2=round(float(m_none.r2), 4),
            selected_bandwidth_m=None,
            delta_rmse_vs_none=0.0,
            delta_rmse_vs_fake_map=round(none_rmse - fake_rmse_mean, 4),
        ),
        GeoAblationRow(
            geo_mode="cell_count",
            model=model_name,
            cv_strategy=strategy,
            rmse=round(float(m_cell.rmse), 4),
            rmse_std=None,
            mae=round(float(m_cell.mae), 4),
            r2=round(float(m_cell.r2), 4),
            selected_bandwidth_m=None,
            delta_rmse_vs_none=round(float(m_cell.rmse) - none_rmse, 4),
            delta_rmse_vs_fake_map=round(float(m_cell.rmse) - fake_rmse_mean, 4),
        ),
        GeoAblationRow(
            geo_mode="kde",
            model=model_name,
            cv_strategy=strategy,
            rmse=round(float(m_kde.rmse), 4),
            rmse_std=None,
            mae=round(float(m_kde.mae), 4),
            r2=round(float(m_kde.r2), 4),
            selected_bandwidth_m=round(kde_selected_bw, 2),
            delta_rmse_vs_none=round(float(m_kde.rmse) - none_rmse, 4),
            delta_rmse_vs_fake_map=round(float(m_kde.rmse) - fake_rmse_mean, 4),
        ),
        GeoAblationRow(
            geo_mode="fake_map_control",
            model=model_name,
            cv_strategy=strategy,
            rmse=round(fake_rmse_mean, 4),
            rmse_std=round(fake_rmse_std, 4),
            mae=round(fake_mae_mean, 4),
            r2=round(fake_r2_mean, 4),
            selected_bandwidth_m=round(fake_selected_bw, 2),
            delta_rmse_vs_none=round(fake_rmse_mean - none_rmse, 4),
            delta_rmse_vs_fake_map=0.0,
        ),
    ]
    return rows
