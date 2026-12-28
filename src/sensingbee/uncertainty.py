"""Distribution-free conformal uncertainty quantification and Area of Applicability (AoA)."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform


class SplitConformalCalibrator:
    """Finite-sample Split Conformal Prediction calibrator for spatial residuals.

    Calibrates a finite-sample quantile ``q_hat`` from out-of-fold spatial CV
    residuals. When ``scale_proxy`` (e.g., metric distance to the nearest training
    sensor) is supplied, uses locally-weighted conformal nonconformity scores so
    prediction intervals widen smoothly in sparse, uncovered regions while preserving
    finite-sample marginal coverage.
    """

    def __init__(
        self,
        confidence_level: float = 0.90,
        local_scaling: bool = True,
    ) -> None:
        if not (0.50 <= confidence_level < 1.0):
            raise ValueError(
                f"confidence_level must be in [0.50, 1.0), got {confidence_level}."
            )
        self.confidence_level = float(confidence_level)
        self.local_scaling = bool(local_scaling)

    def _compute_scale(self, scale_proxy: np.ndarray | None, n: int) -> np.ndarray:
        if not self.local_scaling or scale_proxy is None or self.scale_ref_ is None:
            return np.ones(n, dtype=float)
        arr = np.asarray(scale_proxy, dtype=float).ravel()
        if len(arr) != n:
            raise ValueError(
                f"scale_proxy length ({len(arr)}) does not match prediction length ({n})."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("scale_proxy contains non-finite (NaN/Inf) values.")
        ratio = np.clip(arr / max(self.scale_ref_, 1.0), 0.0, 3.0)
        # Smooth positive scale in [0.55, 2.05] centered around 1.05 at median spacing
        return 0.55 + 0.50 * ratio

    def fit(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        scale_proxy: np.ndarray | None = None,
    ) -> SplitConformalCalibrator:
        """Fit exact finite-sample conformal quantile from out-of-fold residuals."""
        yt = np.asarray(y_true, dtype=float).ravel()
        yp = np.asarray(y_pred, dtype=float).ravel()
        if len(yt) == 0 or len(yt) != len(yp):
            raise ValueError("y_true and y_pred must be non-empty arrays of equal length.")

        valid = np.isfinite(yt) & np.isfinite(yp)
        sp_arr: np.ndarray | None = None
        if self.local_scaling and scale_proxy is not None:
            sp_arr = np.asarray(scale_proxy, dtype=float).ravel()
            if len(sp_arr) != len(yt):
                raise ValueError(
                    f"scale_proxy length ({len(sp_arr)}) does not match y_true length ({len(yt)})."
                )
            valid &= np.isfinite(sp_arr)

        if not np.any(valid):
            raise ValueError("No finite residual pairs available for conformal calibration.")

        yt_v = yt[valid]
        yp_v = yp[valid]
        sp_v = sp_arr[valid] if sp_arr is not None else None

        if self.local_scaling and sp_v is not None:
            pos = sp_v[sp_v > 0]
            self.scale_ref_ = float(np.median(pos)) if pos.size > 0 else 1.0
        else:
            self.scale_ref_ = None

        abs_residuals = np.abs(yt_v - yp_v)
        scales = self._compute_scale(sp_v, len(yt_v))
        scores = abs_residuals / scales

        n = len(scores)
        sorted_scores = np.sort(scores)
        # Exact finite-sample conformal order statistic: ceil((n + 1) * (1 - alpha)) - 1 (0-indexed)
        rank_idx = min(n - 1, max(0, int(math.ceil((n + 1) * self.confidence_level)) - 1))
        self.q_hat_ = float(max(0.0, sorted_scores[rank_idx]))
        return self

    def predict_intervals(
        self,
        y_pred: np.ndarray,
        scale_proxy: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Return ``(lower, upper, q_hat)`` strictly satisfying ``lower <= pred <= upper``."""
        if not hasattr(self, "q_hat_"):
            raise RuntimeError("SplitConformalCalibrator must be fitted first.")
        yp = np.asarray(y_pred, dtype=float).ravel()
        scales = self._compute_scale(scale_proxy, len(yp))
        half_width = np.maximum(0.0, self.q_hat_ * scales)
        lower = yp - half_width
        upper = yp + half_width
        return lower.astype(float), upper.astype(float), float(self.q_hat_)


class AreaOfApplicability:
    """Meyer & Pebesma (2021) Area of Applicability (AoA) via Dissimilarity Index (DI).

    Computes standardized (optionally importance-weighted) Euclidean distance in
    feature + metric coordinate space from each prediction location to its nearest
    training sensor, normalized by the mean pairwise distance among training sensors.
    Locations exceeding the training DI outlier threshold are flagged outside AoA.
    """

    def __init__(
        self,
        threshold_method: Literal["iqr", "p95"] = "iqr",
    ) -> None:
        if threshold_method not in ("iqr", "p95"):
            raise ValueError(
                f"threshold_method must be 'iqr' or 'p95', got {threshold_method!r}"
            )
        self.threshold_method = threshold_method

    @staticmethod
    def _to_matrix(
        X: pd.DataFrame | np.ndarray | None,
        coords_metric: np.ndarray,
    ) -> tuple[np.ndarray, int]:
        coords = np.asarray(coords_metric, dtype=float)
        if coords.ndim != 2 or coords.shape[1] != 2:
            raise ValueError(f"coords_metric must have shape (n, 2), got {coords.shape}.")
        if X is None:
            return coords.copy(), 0
        x_arr = X.to_numpy(dtype=float) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=float)
        if x_arr.size == 0 or x_arr.ndim != 2 or x_arr.shape[1] == 0:
            return coords.copy(), 0
        return np.hstack([x_arr, coords]), x_arr.shape[1]

    def fit(
        self,
        X_train: pd.DataFrame | np.ndarray | None,
        coords_metric: np.ndarray,
        feature_weights: np.ndarray | None = None,
    ) -> AreaOfApplicability:
        """Fit standardization statistics, training KD-tree, and AoA threshold."""
        mat, n_feat = self._to_matrix(X_train, coords_metric)
        n_samples, n_cols = mat.shape
        if n_samples < 2:
            raise ValueError("AreaOfApplicability requires at least 2 training samples.")
        if not np.all(np.isfinite(mat)):
            raise ValueError("AreaOfApplicability training matrix contains non-finite values.")

        self.mean_ = np.mean(mat, axis=0)
        std = np.std(mat, axis=0)
        zero_var_mask = std <= 1e-9
        self.std_ = np.where(~zero_var_mask, std, 1.0)

        weights = np.ones(n_cols, dtype=float)
        if feature_weights is not None and n_feat > 0:
            fw = np.asarray(feature_weights, dtype=float).ravel()
            if len(fw) == n_feat and np.sum(fw) > 0:
                fw_pos = np.maximum(fw, 0.0)
                fw_norm = fw_pos / np.mean(fw_pos)
                weights[:n_feat] = np.clip(fw_norm, 0.25, 3.0)
                # Keep geographic metric coordinates weighted meaningfully
                weights[n_feat:] = 1.0
        # Zero-variance training columns must not inject unscaled raw magnitudes into DI
        weights[zero_var_mask] = 0.0
        self.weights_ = weights

        Z_train = ((mat - self.mean_) / self.std_) * self.weights_
        self.tree_ = cKDTree(Z_train)

        pw = pdist(Z_train, metric="euclidean")
        pos_pw = pw[pw > 1e-9]
        self.d_bar_ = float(np.mean(pos_pw)) if pos_pw.size > 0 else 1.0

        # Compute training nearest non-identical neighbor DI so paired coincident sensors
        # never collapse q25 == q75 == 0 and drive threshold_ to 1e-6
        dist_mat = squareform(pw)
        np.fill_diagonal(dist_mat, np.inf)
        non_ident_mat = np.where(dist_mat > 1e-9, dist_mat, np.inf)
        nn_non_ident = np.min(non_ident_mat, axis=1)
        finite_nn = nn_non_ident[np.isfinite(nn_non_ident)]

        if finite_nn.size >= 2:
            di_train = finite_nn / self.d_bar_
        else:
            nn_dists, _ = self.tree_.query(Z_train, k=2)
            di_train = nn_dists[:, 1] / self.d_bar_
        self.di_train_ = di_train

        if self.threshold_method == "p95":
            self.threshold_ = float(np.quantile(di_train, 0.95))
        else:
            q25, q75 = np.percentile(di_train, [25.0, 75.0])
            iqr = float(q75 - q25)
            whisker = float(q75 + 1.5 * iqr)
            non_outliers = di_train[di_train <= whisker]
            self.threshold_ = (
                float(np.max(non_outliers)) if non_outliers.size > 0 else float(np.max(di_train))
            )

        # Fallback if all training points were completely identical in weighted space
        if not math.isfinite(self.threshold_) or self.threshold_ <= 1e-6:
            self.threshold_ = 1.0
        return self

    def score(
        self,
        X_query: pd.DataFrame | np.ndarray | None,
        coords_metric: np.ndarray,
    ) -> tuple[np.ndarray, float, np.ndarray]:
        """Score query points and return ``(di_scores, threshold, within_aoa_mask)``."""
        if not hasattr(self, "tree_"):
            raise RuntimeError("AreaOfApplicability must be fitted before score().")
        mat, _ = self._to_matrix(X_query, coords_metric)
        if mat.shape[1] != len(self.mean_):
            raise ValueError(
                f"Feature count mismatch in AreaOfApplicability.score(): expected "
                f"{len(self.mean_)} columns, got {mat.shape[1]}."
            )
        if not np.all(np.isfinite(mat)):
            raise ValueError("AreaOfApplicability query matrix contains non-finite values.")
        Z_q = ((mat - self.mean_) / self.std_) * self.weights_
        dists, _ = self.tree_.query(Z_q, k=1)
        di_scores = np.asarray(dists, dtype=float) / self.d_bar_
        within_aoa = di_scores <= self.threshold_
        return di_scores, float(self.threshold_), within_aoa.astype(bool)
