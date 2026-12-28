"""Uncertainty- and spacing-guided sensor network expansion recommendations."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.spatial import cKDTree

from sensingbee.schemas import GridCellPrediction, SensorRecommendation


def _normalize_01(values: np.ndarray) -> np.ndarray:
    """Normalize a 1D array to [0, 1] ignoring non-finite entries, returning 0.5 when constant."""
    arr = np.asarray(values, dtype=float)
    finite = np.isfinite(arr)
    if not np.any(finite):
        return np.zeros(len(arr), dtype=float)
    vmin = float(np.min(arr[finite]))
    vmax = float(np.max(arr[finite]))
    span = vmax - vmin
    if span <= 1e-12:
        out = np.full(len(arr), 0.5, dtype=float)
        out[~finite] = np.nan
        return out
    out = (arr - vmin) / span
    out[~finite] = np.nan
    return out


def recommend_new_sensors(
    grid_predictions: Sequence[GridCellPrediction],
    grid_coords_metric: np.ndarray,
    sensor_coords_metric: np.ndarray,
    n_suggestions: int = 5,
    min_spacing_m: float = 750.0,
) -> list[SensorRecommendation]:
    """Greedily recommend new sensor sites maximizing uncertainty reduction and coverage.

    At each step, selects the eligible grid cell maximizing a composite score of:
    - Normalized prediction interval width (weight 0.55)
    - Normalized metric distance to nearest existing or already-selected sensor (weight 0.35)
    - Outside Area-of-Applicability indicator bonus (weight 0.10)

    Strictly enforces ``min_spacing_m`` (in meters) relative to both existing sensors
    and all previously selected candidate sites, breaking ties deterministically by
    ``(-score, -nearest_sensor_m, cell_id)``.
    """
    n_req = int(n_suggestions)
    if n_req <= 0 or len(grid_predictions) == 0:
        return []

    grid_xy = np.asarray(grid_coords_metric, dtype=float)
    sensor_xy = np.asarray(sensor_coords_metric, dtype=float)
    if grid_xy.ndim != 2 or grid_xy.shape[1] != 2 or len(grid_xy) != len(grid_predictions):
        raise ValueError(
            "grid_coords_metric must have shape (len(grid_predictions), 2)."
        )
    if sensor_xy.size > 0 and (sensor_xy.ndim != 2 or sensor_xy.shape[1] != 2):
        raise ValueError(
            f"sensor_coords_metric must have shape (m, 2), got {sensor_xy.shape}."
        )

    widths = np.array([float(g.interval_width) for g in grid_predictions], dtype=float)
    cell_ids = np.array([int(g.cell_id) for g in grid_predictions], dtype=int)
    outside_aoa = np.array([not bool(g.within_aoa) for g in grid_predictions], dtype=bool)
    valid_cells = np.isfinite(widths) & np.all(np.isfinite(grid_xy), axis=1)
    norm_widths = _normalize_01(widths)

    active_xy = (
        sensor_xy.copy()
        if sensor_xy.size > 0
        else np.empty((0, 2), dtype=float)
    )
    chosen = np.zeros(len(grid_predictions), dtype=bool)
    recommendations: list[SensorRecommendation] = []

    for rank in range(1, n_req + 1):
        if len(active_xy) > 0:
            tree = cKDTree(active_xy)
            dists_m, _ = tree.query(grid_xy, k=1)
            dists_m = np.asarray(dists_m, dtype=float)
        else:
            dists_m = np.full(len(grid_predictions), float(min_spacing_m) * 2.0, dtype=float)

        eligible = valid_cells & (~chosen) & np.isfinite(dists_m) & (dists_m >= float(min_spacing_m))
        if not np.any(eligible):
            break

        eligible_idx = np.flatnonzero(eligible)
        norm_d = _normalize_01(dists_m[eligible_idx])
        scores = (
            0.55 * norm_widths[eligible_idx]
            + 0.35 * norm_d
            + 0.10 * outside_aoa[eligible_idx].astype(float)
        )
        finite_scores = np.isfinite(scores)
        if not np.any(finite_scores):
            break
        eligible_idx = eligible_idx[finite_scores]
        scores = scores[finite_scores]

        # Deterministic tie-breaking: highest score, then largest distance, then lowest cell_id
        order = np.lexsort(
            (cell_ids[eligible_idx], -dists_m[eligible_idx], -scores)
        )
        best_pos = int(order[0])
        best_idx = int(eligible_idx[best_pos])
        best_score = float(scores[best_pos])
        best_dist = float(dists_m[best_idx])

        cell = grid_predictions[best_idx]
        recommendations.append(
            SensorRecommendation(
                rank=rank,
                lon=float(cell.lon),
                lat=float(cell.lat),
                uncertainty_width=round(float(cell.interval_width), 4),
                nearest_sensor_m=round(best_dist, 2),
                score=round(best_score, 4),
                outside_aoa=bool(not cell.within_aoa),
            )
        )

        chosen[best_idx] = True
        active_xy = (
            np.vstack([active_xy, grid_xy[best_idx : best_idx + 1]])
            if len(active_xy) > 0
            else grid_xy[best_idx : best_idx + 1].copy()
        )

    return recommendations
