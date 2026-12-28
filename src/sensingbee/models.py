"""Spatial interpolation models: geostatistics, machine learning, and hybrid Regression Kriging."""

from __future__ import annotations

from abc import ABC, abstractmethod
import inspect
from typing import Any, Literal
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import OptimizeWarning, curve_fit
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance

from sensingbee.features import SpatialNeighborTransformer
from sensingbee.schemas import ModelName


AuxDataMapping = dict[str, tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, Any]]


def _unpack_aux_data(
    aux_data: AuxDataMapping | None,
) -> tuple[dict[str, np.ndarray] | None, dict[str, np.ndarray] | None]:
    """Split auxiliary variable mapping into coordinate and value dicts."""
    if not aux_data:
        return None, None
    coords_by_var: dict[str, np.ndarray] = {}
    values_by_var: dict[str, np.ndarray] = {}
    for var_name, payload in aux_data.items():
        a_coords = np.asarray(payload[0], dtype=float)
        a_vals = np.asarray(payload[1], dtype=float).ravel()
        if a_coords.ndim == 2 and a_coords.shape[1] == 2 and len(a_coords) > 0:
            coords_by_var[var_name] = a_coords
            values_by_var[var_name] = a_vals
    if not coords_by_var:
        return None, None
    return coords_by_var, values_by_var


def _combine_feature_frames(
    spatial_df: pd.DataFrame | None,
    X_urban: pd.DataFrame | None,
    n_rows: int,
) -> pd.DataFrame:
    """Safely concatenate spatial neighbor features and urban context features."""
    parts: list[pd.DataFrame] = []
    if spatial_df is not None and spatial_df.shape[1] > 0:
        parts.append(spatial_df.reset_index(drop=True))
    if X_urban is not None and X_urban.shape[1] > 0:
        parts.append(X_urban.reset_index(drop=True))
    if not parts:
        return pd.DataFrame(index=range(n_rows))
    return pd.concat(parts, axis=1)


def _spherical_variogram(h: np.ndarray, nugget: float, partial_sill: float, range_: float) -> np.ndarray:
    """Spherical semivariogram model."""
    h_arr = np.asarray(h, dtype=float)
    r = max(float(range_), 1e-6)
    ratio = np.minimum(h_arr / r, 1.0)
    gamma = nugget + partial_sill * (1.5 * ratio - 0.5 * (ratio**3))
    return np.where(h_arr <= 1e-12, 0.0, gamma)


def _exponential_variogram(h: np.ndarray, nugget: float, partial_sill: float, range_: float) -> np.ndarray:
    """Exponential semivariogram model (practical range = range_)."""
    h_arr = np.asarray(h, dtype=float)
    r = max(float(range_), 1e-6)
    gamma = nugget + partial_sill * (1.0 - np.exp(-3.0 * h_arr / r))
    return np.where(h_arr <= 1e-12, 0.0, gamma)


class SpatialModel(ABC):
    """Unified interface for SensingBee spatial interpolation estimators."""

    @abstractmethod
    def fit(
        self,
        coords_metric: np.ndarray,
        X_urban: pd.DataFrame | None,
        y: np.ndarray,
        aux_data: AuxDataMapping | None = None,
    ) -> SpatialModel:
        """Fit estimator strictly on training sensor observations."""

    @abstractmethod
    def predict(
        self,
        coords_metric: np.ndarray,
        X_urban: pd.DataFrame | None = None,
        aux_data: AuxDataMapping | None = None,
    ) -> np.ndarray:
        """Predict target values at query metric coordinates."""

    def feature_importances(self) -> dict[str, float]:
        """Return normalized feature importances when supported by the model."""
        return {}


# Alias matching docs/architecture_contract.md terminology
SpatialEstimator = SpatialModel


class IDWInterpolator(SpatialModel):
    """Vectorized Inverse Distance Weighting (IDW) interpolator in metric CRS."""

    def __init__(
        self,
        power: float = 2.0,
        k_neighbors: int = 6,
        eps: float = 1e-6,
    ) -> None:
        self.power = float(power)
        self.k_neighbors = int(k_neighbors)
        self.eps = float(eps)

    def fit(
        self,
        coords_metric: np.ndarray,
        X_urban: pd.DataFrame | None,
        y: np.ndarray,
        aux_data: AuxDataMapping | None = None,
    ) -> IDWInterpolator:
        coords = np.asarray(coords_metric, dtype=float)
        y_arr = np.asarray(y, dtype=float).ravel()
        if len(coords) == 0:
            raise ValueError("Cannot fit IDWInterpolator on empty data.")
        self.train_coords_ = coords.copy()
        self.train_y_ = y_arr.copy()
        self.tree_ = cKDTree(self.train_coords_)
        return self

    def predict(
        self,
        coords_metric: np.ndarray,
        X_urban: pd.DataFrame | None = None,
        aux_data: AuxDataMapping | None = None,
    ) -> np.ndarray:
        if not hasattr(self, "tree_"):
            raise RuntimeError("IDWInterpolator must be fitted before predict().")
        q = np.asarray(coords_metric, dtype=float)
        if len(self.train_y_) == 1:
            return np.full(len(q), float(self.train_y_[0]), dtype=float)
        k = min(self.k_neighbors, len(self.train_y_))
        dists, idxs = self.tree_.query(q, k=k)
        if dists.ndim == 1:
            dists = dists[:, None]
            idxs = idxs[:, None]
        vals = self.train_y_[idxs]

        zero_mask = dists <= 1e-12
        has_zero = np.any(zero_mask, axis=1)

        inv_d = 1.0 / np.power(np.maximum(dists, self.eps), self.power)
        weights = inv_d / np.maximum(np.sum(inv_d, axis=1, keepdims=True), 1e-15)
        preds = np.sum(weights * vals, axis=1)

        if np.any(has_zero):
            z_sub = zero_mask[has_zero]
            v_sub = vals[has_zero]
            preds[has_zero] = np.sum(v_sub * z_sub, axis=1) / np.sum(z_sub, axis=1)
        return preds.astype(float)


class OrdinaryKrigingInterpolator(SpatialModel):
    """Pure NumPy/SciPy Ordinary Kriging with empirical variogram fitting.

    Fits an isotropic empirical semivariogram on metric pairwise distances, estimates
    nugget, partial sill, and range via bounded nonlinear least squares, and solves
    the regularized Ordinary Kriging linear system with Lagrange multiplier.
    """

    def __init__(
        self,
        variogram_model: Literal["spherical", "exponential"] = "spherical",
        n_lags: int = 12,
        k_neighbors: int = 16,
    ) -> None:
        if variogram_model not in ("spherical", "exponential"):
            raise ValueError(
                f"variogram_model must be 'spherical' or 'exponential', got {variogram_model!r}"
            )
        self.variogram_model = variogram_model
        self.n_lags = int(n_lags)
        self.k_neighbors = int(k_neighbors)

    def _variogram_fn(self, h: np.ndarray) -> np.ndarray:
        if self.variogram_model == "exponential":
            return _exponential_variogram(h, self.nugget_, self.partial_sill_, self.range_)
        return _spherical_variogram(h, self.nugget_, self.partial_sill_, self.range_)

    def _spatial_covariance(self, h: np.ndarray) -> np.ndarray:
        """Structured spatial covariance C_struct(h) WITHOUT nugget (equals partial_sill at h=0)."""
        h_arr = np.asarray(h, dtype=float)
        r = max(float(self.range_), 1e-6)
        if self.variogram_model == "exponential":
            return self.partial_sill_ * np.exp(-3.0 * h_arr / r)
        ratio = np.minimum(h_arr / r, 1.0)
        return self.partial_sill_ * np.maximum(0.0, 1.0 - (1.5 * ratio - 0.5 * (ratio**3)))

    def _covariance(self, h: np.ndarray) -> np.ndarray:
        """Spatial covariance for off-diagonal / query-to-sample pairs."""
        return self._spatial_covariance(h)

    def fit(
        self,
        coords_metric: np.ndarray,
        X_urban: pd.DataFrame | None,
        y: np.ndarray,
        aux_data: AuxDataMapping | None = None,
    ) -> OrdinaryKrigingInterpolator:
        coords = np.asarray(coords_metric, dtype=float)
        y_arr = np.asarray(y, dtype=float).ravel()
        if len(coords) == 0:
            raise ValueError("Cannot fit OrdinaryKrigingInterpolator on empty data.")

        self.train_coords_ = coords.copy()
        self.train_y_ = y_arr.copy()
        self.tree_ = cKDTree(self.train_coords_)
        self.y_mean_ = float(np.mean(y_arr))
        std_y = float(np.std(y_arr))
        var_y = float(np.var(y_arr))

        if len(y_arr) < 3 or std_y < 1e-12 or var_y <= 1e-12:
            self.is_constant_ = True
            self.variogram_fit_converged_ = False
            self.nugget_ = max(var_y, 1e-6)
            self.partial_sill_ = 0.0
            self.range_ = 1000.0
            self.empirical_lags_ = np.array([], dtype=float)
            self.empirical_semivariance_ = np.array([], dtype=float)
            return self

        self.is_constant_ = False
        self.variogram_fit_converged_ = False
        pw_dists = pdist(coords, metric="euclidean")
        pw_semi = 0.5 * (pdist(y_arr[:, None], metric="euclidean") ** 2)

        pos_dists = pw_dists[pw_dists > 1e-9]
        max_dist = float(np.max(pos_dists)) if pos_dists.size > 0 else 1000.0
        min_pos = float(np.min(pos_dists)) if pos_dists.size > 0 else 100.0
        max_lag = 0.65 * max_dist

        n_bins = max(4, min(self.n_lags, len(y_arr) // 2))
        edges = np.linspace(0.0, max_lag, n_bins + 1)

        lag_centers: list[float] = []
        lag_semis: list[float] = []
        for i in range(n_bins):
            if i == n_bins - 1:
                mask = (pw_dists >= edges[i]) & (pw_dists <= edges[i + 1])
            else:
                mask = (pw_dists >= edges[i]) & (pw_dists < edges[i + 1])
            if int(np.sum(mask)) >= 3:
                lag_centers.append(float(np.mean(pw_dists[mask])))
                lag_semis.append(float(np.mean(pw_semi[mask])))

        self.empirical_lags_ = np.asarray(lag_centers, dtype=float)
        self.empirical_semivariance_ = np.asarray(lag_semis, dtype=float)

        # Heuristic defaults
        default_nugget = max(0.05 * var_y, 1e-6)
        default_psill = max(0.95 * var_y, 1e-6)
        default_range = max(0.35 * max_dist, min_pos)

        model_fn = (
            _exponential_variogram
            if self.variogram_model == "exponential"
            else _spherical_variogram
        )

        if len(self.empirical_lags_) >= 3:
            p0 = [default_nugget, default_psill, default_range]
            lower_bounds = [0.0, 1e-6 * var_y, max(min_pos * 0.5, 50.0)]
            upper_bounds = [0.85 * var_y, 3.0 * var_y, max(2.0 * max_dist, min_pos + 100.0)]
            p0 = [
                float(np.clip(p0[j], max(lower_bounds[j], 1e-12) * 1.01, upper_bounds[j] * 0.99))
                for j in range(3)
            ]
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", OptimizeWarning)
                    popt, _ = curve_fit(
                        model_fn,
                        self.empirical_lags_,
                        self.empirical_semivariance_,
                        p0=p0,
                        bounds=(lower_bounds, upper_bounds),
                        maxfev=2000,
                    )
                self.nugget_ = float(popt[0])
                self.partial_sill_ = float(popt[1])
                self.range_ = float(popt[2])
                self.variogram_fit_converged_ = True
            except (RuntimeError, ValueError):
                self.nugget_ = default_nugget
                self.partial_sill_ = default_psill
                self.range_ = default_range
        else:
            self.nugget_ = default_nugget
            self.partial_sill_ = default_psill
            self.range_ = default_range

        return self

    def predict_with_std(
        self,
        coords_metric: np.ndarray,
        X_urban: pd.DataFrame | None = None,
        aux_data: AuxDataMapping | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict kriging mean and kriging standard deviation at query points."""
        if not hasattr(self, "tree_"):
            raise RuntimeError("OrdinaryKrigingInterpolator must be fitted before predict().")
        q = np.asarray(coords_metric, dtype=float)
        n_q = len(q)
        if self.is_constant_ or len(self.train_y_) < 2:
            return (
                np.full(n_q, self.y_mean_, dtype=float),
                np.zeros(n_q, dtype=float),
            )

        k = min(self.k_neighbors, len(self.train_y_))
        q_dists, q_idxs = self.tree_.query(q, k=k)
        if q_dists.ndim == 1:
            q_dists = q_dists[:, None]
            q_idxs = q_idxs[:, None]

        nbr_coords = self.train_coords_[q_idxs]  # (n_q, k, 2)
        nbr_vals = self.train_y_[q_idxs]  # (n_q, k)

        # Pairwise distances among each query point's k neighbors: (n_q, k, k)
        diff = nbr_coords[:, :, None, :] - nbr_coords[:, None, :, :]
        pair_dists = np.hypot(diff[:, :, :, 0], diff[:, :, :, 1])

        sill = self.nugget_ + self.partial_sill_
        # Structured covariance off-diagonal (equals partial_sill for coincident distinct sensors);
        # nugget is independent measurement variance added ONLY on the true diagonal i == j!
        cov_mat = self._spatial_covariance(pair_dists)
        jitter = max(1e-7 * sill, 1e-9)
        diag_idx = np.arange(k)
        cov_mat[:, diag_idx, diag_idx] += self.nugget_ + jitter

        # Build batched Ordinary Kriging system: (n_q, k+1, k+1)
        A = np.zeros((n_q, k + 1, k + 1), dtype=float)
        A[:, :k, :k] = cov_mat
        A[:, :k, k] = 1.0
        A[:, k, :k] = 1.0

        c0 = self._spatial_covariance(q_dists)  # (n_q, k)
        rhs = np.ones((n_q, k + 1), dtype=float)
        rhs[:, :k] = c0

        try:
            sol = np.linalg.solve(A, rhs[:, :, None])[:, :, 0]
        except np.linalg.LinAlgError:
            # Ridge fallback before lstsq for near-singular neighbor configurations
            A_ridge = A.copy()
            A_ridge[:, diag_idx, diag_idx] += max(1e-4 * sill, 1e-6)
            try:
                sol = np.linalg.solve(A_ridge, rhs[:, :, None])[:, :, 0]
            except np.linalg.LinAlgError:
                sol = np.empty((n_q, k + 1), dtype=float)
                for i in range(n_q):
                    sol[i], *_ = np.linalg.lstsq(A_ridge[i], rhs[i], rcond=None)

        weights = sol[:, :k]
        mu = sol[:, k]

        preds = np.sum(weights * nbr_vals, axis=1)
        k_var = np.maximum(0.0, sill - np.sum(weights * c0, axis=1) - mu)
        stds = np.sqrt(k_var)

        # Exact interpolation at coinciding training coordinates when nugget is negligible
        # (smooth/noiseless field), averaging all coincident replicates safely
        if self.nugget_ <= 1e-4 * max(sill, 1e-12):
            zero_mask = q_dists <= 1e-12
            has_zero = np.any(zero_mask, axis=1)
            if np.any(has_zero):
                z_sub = zero_mask[has_zero]
                v_sub = nbr_vals[has_zero]
                preds[has_zero] = np.sum(v_sub * z_sub, axis=1) / np.sum(z_sub, axis=1)
                stds[has_zero] = 0.0

        return preds.astype(float), stds.astype(float)

    def predict(
        self,
        coords_metric: np.ndarray,
        X_urban: pd.DataFrame | None = None,
        aux_data: AuxDataMapping | None = None,
    ) -> np.ndarray:
        preds, _ = self.predict_with_std(coords_metric, X_urban=X_urban, aux_data=aux_data)
        return preds


class RFSIInterpolator(SpatialModel):
    """Random Forest Spatial Interpolation (RFSI; Sekulic et al., 2020).

    Combines nearest-neighbor observations, metric neighbor distances, cross-sensor
    auxiliary IDW features, and urban context covariates inside a Random Forest while
    strictly excluding self-neighbors during training.
    """

    def __init__(
        self,
        k_neighbors: int = 6,
        idw_power: float = 2.0,
        n_estimators: int = 80,
        max_depth: int | None = 8,
        min_samples_leaf: int = 2,
        random_state: int = 42,
    ) -> None:
        self.k_neighbors = int(k_neighbors)
        self.idw_power = float(idw_power)
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.min_samples_leaf = int(min_samples_leaf)
        self.random_state = int(random_state)

    def fit(
        self,
        coords_metric: np.ndarray,
        X_urban: pd.DataFrame | None,
        y: np.ndarray,
        aux_data: AuxDataMapping | None = None,
    ) -> RFSIInterpolator:
        coords = np.asarray(coords_metric, dtype=float)
        y_arr = np.asarray(y, dtype=float).ravel()
        aux_coords, aux_values = _unpack_aux_data(aux_data)

        self.neighbor_tf_ = SpatialNeighborTransformer(
            k_neighbors=self.k_neighbors,
            idw_power=self.idw_power,
            include_target_neighbors=True,
            include_individual_neighbors=True,
        )
        self.neighbor_tf_.fit(
            coords,
            y_target=y_arr,
            aux_coords_by_var=aux_coords,
            aux_values_by_var=aux_values,
        )
        spatial_train = self.neighbor_tf_.transform(coords, query_is_train=True)
        X_train = _combine_feature_frames(spatial_train, X_urban, len(coords))
        self.feature_names_ = list(X_train.columns)

        self.rf_ = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=min(self.min_samples_leaf, max(1, len(y_arr) // 4)),
            random_state=self.random_state,
            n_jobs=1,
        )
        self.rf_.fit(X_train.to_numpy(dtype=float), y_arr)
        return self

    def predict(
        self,
        coords_metric: np.ndarray,
        X_urban: pd.DataFrame | None = None,
        aux_data: AuxDataMapping | None = None,
    ) -> np.ndarray:
        coords = np.asarray(coords_metric, dtype=float)
        spatial_q = self.neighbor_tf_.transform(coords, query_is_train=False)
        X_q = _combine_feature_frames(spatial_q, X_urban, len(coords))
        X_q = X_q[self.feature_names_]
        return self.rf_.predict(X_q.to_numpy(dtype=float)).astype(float)

    def feature_importances(self) -> dict[str, float]:
        if not hasattr(self, "rf_"):
            return {}
        imp = np.asarray(self.rf_.feature_importances_, dtype=float)
        total = float(np.sum(imp))
        if total > 0:
            imp = imp / total
        pairs = sorted(
            zip(self.feature_names_, imp.tolist()),
            key=lambda kv: kv[1],
            reverse=True,
        )
        return {name: float(val) for name, val in pairs}


class HistGBSpatialInterpolator(SpatialModel):
    """Histogram Gradient Boosting spatial interpolator on neighbor + urban features."""

    def __init__(
        self,
        k_neighbors: int = 6,
        idw_power: float = 2.0,
        max_depth: int | None = 5,
        max_iter: int = 80,
        learning_rate: float = 0.08,
        random_state: int = 42,
    ) -> None:
        self.k_neighbors = int(k_neighbors)
        self.idw_power = float(idw_power)
        self.max_depth = max_depth
        self.max_iter = int(max_iter)
        self.learning_rate = float(learning_rate)
        self.random_state = int(random_state)

    def fit(
        self,
        coords_metric: np.ndarray,
        X_urban: pd.DataFrame | None,
        y: np.ndarray,
        aux_data: AuxDataMapping | None = None,
    ) -> HistGBSpatialInterpolator:
        coords = np.asarray(coords_metric, dtype=float)
        y_arr = np.asarray(y, dtype=float).ravel()
        aux_coords, aux_values = _unpack_aux_data(aux_data)

        self.neighbor_tf_ = SpatialNeighborTransformer(
            k_neighbors=self.k_neighbors,
            idw_power=self.idw_power,
            include_target_neighbors=True,
            include_individual_neighbors=True,
        )
        self.neighbor_tf_.fit(
            coords,
            y_target=y_arr,
            aux_coords_by_var=aux_coords,
            aux_values_by_var=aux_values,
        )
        spatial_train = self.neighbor_tf_.transform(coords, query_is_train=True)
        X_train = _combine_feature_frames(spatial_train, X_urban, len(coords))
        self.feature_names_ = list(X_train.columns)
        X_mat = X_train.to_numpy(dtype=float)

        min_leaf = max(2, min(5, len(y_arr) // 6))
        self.model_ = HistGradientBoostingRegressor(
            max_depth=self.max_depth,
            max_iter=self.max_iter,
            learning_rate=self.learning_rate,
            min_samples_leaf=min_leaf,
            l2_regularization=1.0,
            random_state=self.random_state,
        )
        self.model_.fit(X_mat, y_arr)
        self._X_train_ = X_mat
        self._y_train_ = y_arr
        return self

    def predict(
        self,
        coords_metric: np.ndarray,
        X_urban: pd.DataFrame | None = None,
        aux_data: AuxDataMapping | None = None,
    ) -> np.ndarray:
        coords = np.asarray(coords_metric, dtype=float)
        spatial_q = self.neighbor_tf_.transform(coords, query_is_train=False)
        X_q = _combine_feature_frames(spatial_q, X_urban, len(coords))
        X_q = X_q[self.feature_names_]
        return self.model_.predict(X_q.to_numpy(dtype=float)).astype(float)

    def feature_importances(self) -> dict[str, float]:
        if not hasattr(self, "model_"):
            return {}
        try:
            perm = permutation_importance(
                self.model_,
                self._X_train_,
                self._y_train_,
                n_repeats=5,
                random_state=self.random_state,
                n_jobs=1,
            )
            imp = np.maximum(perm.importances_mean, 0.0)
        except Exception:
            imp = np.zeros(len(self.feature_names_), dtype=float)
        total = float(np.sum(imp))
        if total > 0:
            imp = imp / total
        pairs = sorted(
            zip(self.feature_names_, imp.tolist()),
            key=lambda kv: kv[1],
            reverse=True,
        )
        return {name: float(val) for name, val in pairs}


class RegressionKrigingInterpolator(SpatialModel):
    """Hybrid Regression Kriging: ML trend model + Ordinary Kriging of residuals.

    Stage 1 fits a Random Forest trend model on urban covariates, cross-sensor
    auxiliary IDW features, and standardized metric coordinates.
    Stage 2 computes internal out-of-fold trend residuals strictly within the
    training set and fits :class:`OrdinaryKrigingInterpolator` to capture remaining
    spatial autocorrelation.
    """

    def __init__(
        self,
        k_neighbors: int = 6,
        idw_power: float = 2.0,
        n_estimators: int = 60,
        max_depth: int | None = 6,
        variogram_model: Literal["spherical", "exponential"] = "spherical",
        random_state: int = 42,
    ) -> None:
        self.k_neighbors = int(k_neighbors)
        self.idw_power = float(idw_power)
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.variogram_model = variogram_model
        self.random_state = int(random_state)

    def _coord_features(self, coords_metric: np.ndarray) -> pd.DataFrame:
        z = (coords_metric - self.coord_mean_) / self.coord_std_
        return pd.DataFrame({"x_norm": z[:, 0], "y_norm": z[:, 1]})

    def _build_trend_matrix(
        self,
        coords_metric: np.ndarray,
        X_urban: pd.DataFrame | None,
        query_is_train: bool,
    ) -> pd.DataFrame:
        coord_df = self._coord_features(coords_metric)
        aux_df = self.aux_tf_.transform(coords_metric, query_is_train=query_is_train)
        parts = [coord_df]
        if aux_df.shape[1] > 0:
            parts.append(aux_df.reset_index(drop=True))
        if X_urban is not None and X_urban.shape[1] > 0:
            parts.append(X_urban.reset_index(drop=True))
        return pd.concat(parts, axis=1)

    def fit(
        self,
        coords_metric: np.ndarray,
        X_urban: pd.DataFrame | None,
        y: np.ndarray,
        aux_data: AuxDataMapping | None = None,
    ) -> RegressionKrigingInterpolator:
        coords = np.asarray(coords_metric, dtype=float)
        y_arr = np.asarray(y, dtype=float).ravel()
        aux_coords, aux_values = _unpack_aux_data(aux_data)

        self.coord_mean_ = np.mean(coords, axis=0)
        std = np.std(coords, axis=0)
        self.coord_std_ = np.where(std > 1e-6, std, 1.0)

        self.aux_tf_ = SpatialNeighborTransformer(
            k_neighbors=self.k_neighbors,
            idw_power=self.idw_power,
            include_target_neighbors=False,
            include_individual_neighbors=False,
        )
        self.aux_tf_.fit(
            coords,
            y_target=None,
            aux_coords_by_var=aux_coords,
            aux_values_by_var=aux_values,
        )

        X_trend = self._build_trend_matrix(coords, X_urban, query_is_train=True)
        self.feature_names_ = list(X_trend.columns)
        X_mat = X_trend.to_numpy(dtype=float)

        min_leaf = min(2, max(1, len(y_arr) // 5))
        use_oob = len(y_arr) >= 5
        self.trend_model_ = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=min_leaf,
            bootstrap=True,
            oob_score=use_oob,
            random_state=self.random_state,
            n_jobs=1,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            self.trend_model_.fit(X_mat, y_arr)

        # Use out-of-bag trend residuals on training data only so the residual
        # kriging variogram is not artificially collapsed by RF in-sample fit
        in_sample_pred = self.trend_model_.predict(X_mat)
        if use_oob and hasattr(self.trend_model_, "oob_prediction_"):
            oob_pred = np.asarray(self.trend_model_.oob_prediction_, dtype=float)
            trend_for_res = np.where(np.isfinite(oob_pred), oob_pred, in_sample_pred)
            residuals = y_arr - trend_for_res
        else:
            residuals = y_arr - in_sample_pred

        self.kriging_ = OrdinaryKrigingInterpolator(
            variogram_model=self.variogram_model,
            k_neighbors=max(self.k_neighbors, 12),
        )
        self.kriging_.fit(coords, X_urban=None, y=residuals)
        return self

    def predict_with_std(
        self,
        coords_metric: np.ndarray,
        X_urban: pd.DataFrame | None = None,
        aux_data: AuxDataMapping | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        coords = np.asarray(coords_metric, dtype=float)
        X_trend = self._build_trend_matrix(coords, X_urban, query_is_train=False)
        X_trend = X_trend[self.feature_names_]
        trend_pred = self.trend_model_.predict(X_trend.to_numpy(dtype=float))
        res_pred, res_std = self.kriging_.predict_with_std(coords)
        return (trend_pred + res_pred).astype(float), res_std.astype(float)

    def predict(
        self,
        coords_metric: np.ndarray,
        X_urban: pd.DataFrame | None = None,
        aux_data: AuxDataMapping | None = None,
    ) -> np.ndarray:
        preds, _ = self.predict_with_std(coords_metric, X_urban=X_urban, aux_data=aux_data)
        return preds

    def feature_importances(self) -> dict[str, float]:
        if not hasattr(self, "trend_model_"):
            return {}
        imp = np.asarray(self.trend_model_.feature_importances_, dtype=float)
        total = float(np.sum(imp))
        if total > 0:
            imp = imp / total
        pairs = sorted(
            zip(self.feature_names_, imp.tolist()),
            key=lambda kv: kv[1],
            reverse=True,
        )
        return {name: float(val) for name, val in pairs}


_MODEL_REGISTRY: dict[ModelName, type[SpatialModel]] = {
    "idw": IDWInterpolator,
    "ordinary_kriging": OrdinaryKrigingInterpolator,
    "rfsi": RFSIInterpolator,
    "hist_gb": HistGBSpatialInterpolator,
    "regression_kriging": RegressionKrigingInterpolator,
}


def create_model(name: ModelName, **kwargs: Any) -> SpatialModel:
    """Instantiate a :class:`SpatialModel` by canonical ``ModelName``.

    Only constructor arguments accepted by the target estimator are forwarded,
    allowing experiment runners to pass shared hyperparameters uniformly.
    """
    if name not in _MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{name}'. Supported models: {list(_MODEL_REGISTRY.keys())}"
        )
    cls = _MODEL_REGISTRY[name]
    sig = inspect.signature(cls.__init__)
    accepted = set(sig.parameters.keys()) - {"self"}

    # Map shared hyperparameters safely per model
    normalized_kwargs = dict(kwargs)
    if name == "idw" and "idw_power" in normalized_kwargs and "power" not in normalized_kwargs:
        normalized_kwargs["power"] = normalized_kwargs["idw_power"]
    if name == "ordinary_kriging" and "k_neighbors" in normalized_kwargs:
        normalized_kwargs["k_neighbors"] = max(int(normalized_kwargs["k_neighbors"]), 16)

    filtered = {k: v for k, v in normalized_kwargs.items() if k in accepted}
    return cls(**filtered)
