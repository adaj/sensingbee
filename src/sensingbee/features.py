"""Strictly anti-leakage vectorized spatial neighbor feature transformers."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.base import BaseEstimator, TransformerMixin


def _sanitize_var_prefix(var_name: str) -> str:
    """Normalize an auxiliary variable name into a clean snake_case identifier."""
    cleaned = var_name.strip().lower().replace(".", "")
    cleaned = re.sub(r"[^a-z0-9]+", "_", cleaned).strip("_")
    return cleaned or "aux"


def _query_k_neighbors_vectorized(
    tree: cKDTree,
    ref_coords: np.ndarray,
    ref_values: np.ndarray,
    query_coords: np.ndarray,
    k_target: int,
    exclude_self: bool,
    self_tol: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized kNN query via ``cKDTree`` with guaranteed self-exclusion and finite outputs.

    Parameters
    ----------
    tree:
        Fitted ``cKDTree`` built on ``ref_coords``.
    ref_coords:
        Training reference coordinates, shape ``(n_ref, 2)``.
    ref_values:
        Training reference values, shape ``(n_ref,)``.
    query_coords:
        Query coordinates, shape ``(n_query, 2)``.
    k_target:
        Number of neighbors to return per query point.
    exclude_self:
        When ``True``, strictly removes exact self-matches so a training sensor
        never uses its own observation as a neighbor feature.
    self_tol:
        Distance tolerance (meters) below which a match is treated as self.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(dists, vals)`` each of shape ``(n_query, k_target)`` with guaranteed
        finite values (never ``np.inf`` or ``NaN``).
    """
    n_ref = len(ref_values)
    n_query = len(query_coords)
    if n_ref == 0:
        raise ValueError("Reference coordinate array must be non-empty.")

    fallback_val = float(np.mean(ref_values))

    if n_ref == 1:
        # Compute finite Euclidean distance to the single reference point;
        # for colocated self queries, return finite distance 0.0 (never np.inf)
        d_single = np.hypot(
            query_coords[:, 0] - ref_coords[0, 0],
            query_coords[:, 1] - ref_coords[0, 1],
        )
        if exclude_self:
            d_single = np.where(d_single <= self_tol, 0.0, d_single)
        dists = np.repeat(d_single[:, None], k_target, axis=1)
        vals = np.full((n_query, k_target), fallback_val, dtype=float)
        return dists.astype(float), vals.astype(float)

    k_query = min(k_target + (1 if exclude_self else 0), n_ref)
    raw_dists, raw_idxs = tree.query(query_coords, k=k_query)
    if raw_dists.ndim == 1:
        raw_dists = raw_dists[:, None]
        raw_idxs = raw_idxs[:, None]

    if exclude_self:
        exact_same_array = (
            n_query == n_ref and np.allclose(query_coords, ref_coords, atol=self_tol)
        )
        if exact_same_array:
            row_ids = np.arange(n_query)[:, None]
            # Strictly exclude own row index (and any coincident point at distance <= self_tol
            # only if we want exact non-self; excluding exact row_id preserves genuine colocated
            # distinct sensors while guaranteeing zero self-leakage)
            is_self = raw_idxs == row_ids
        else:
            is_self = raw_dists <= self_tol

        k_keep = min(k_target, max(1, k_query - 1))
        masked_dists = np.where(is_self, np.inf, raw_dists)
        order = np.argsort(masked_dists, axis=1)[:, :k_keep]
        sel_masked = np.take_along_axis(masked_dists, order, axis=1)
        dists = np.take_along_axis(raw_dists, order, axis=1).astype(float)
        idxs = np.take_along_axis(raw_idxs, order, axis=1)
        vals = ref_values[idxs].astype(float)

        # Fallback for rows where >= k_query points coincided so masked selection hit inf
        bad_rows = np.flatnonzero(~np.all(np.isfinite(sel_masked), axis=1))
        if bad_rows.size > 0:
            all_ref_idx = np.arange(n_ref)
            for r in bad_rows:
                d_all = np.hypot(
                    ref_coords[:, 0] - query_coords[r, 0],
                    ref_coords[:, 1] - query_coords[r, 1],
                )
                if exact_same_array:
                    valid_mask = all_ref_idx != r
                else:
                    valid_mask = d_all > self_tol

                valid_indices = all_ref_idx[valid_mask]
                if valid_indices.size == 0:
                    dists[r, :] = 0.0
                    vals[r, :] = fallback_val
                else:
                    d_valid = d_all[valid_indices]
                    v_valid = ref_values[valid_indices]
                    sort_ord = np.argsort(d_valid)
                    take = min(k_keep, valid_indices.size)
                    chosen_d = d_valid[sort_ord[:take]]
                    chosen_v = v_valid[sort_ord[:take]]
                    dists[r, :take] = chosen_d
                    vals[r, :take] = chosen_v
                    if take < k_keep:
                        dists[r, take:] = chosen_d[-1]
                        vals[r, take:] = chosen_v[-1]
    else:
        dists = raw_dists[:, : min(k_target, k_query)].astype(float)
        idxs = raw_idxs[:, : min(k_target, k_query)]
        vals = ref_values[idxs].astype(float)

    # Pad columns if n_available < k_target so output dimensionality stays fixed
    k_got = dists.shape[1]
    if k_got < k_target:
        pad_n = k_target - k_got
        dists = np.hstack([dists, np.repeat(dists[:, -1:], pad_n, axis=1)])
        vals = np.hstack([vals, np.repeat(vals[:, -1:], pad_n, axis=1)])

    return dists.astype(float), vals.astype(float)


class SpatialNeighborTransformer(BaseEstimator, TransformerMixin):
    """Leakage-free scikit-learn transformer computing spatial neighbor features.

    Fits strictly on training sensor coordinates and observations using
    ``scipy.spatial.cKDTree``. Produces:
    - Inverse Distance Weighted (IDW) estimate
    - kNN mean, kNN std, nearest sensor distance, mean kNN distance
    - RFSI-style ordered neighbor values (``nn_val_1..k``) and metric distances
      (``nn_dist_1..k``)
    - Cross-sensor auxiliary variable IDW estimates and nearest distances

    When transforming training observations (``query_is_train=True``), self-matches
    are strictly excluded so no training sensor ever predicts itself.
    """

    def __init__(
        self,
        k_neighbors: int = 6,
        idw_power: float = 2.0,
        eps: float = 1e-6,
        include_target_neighbors: bool = True,
        include_individual_neighbors: bool = True,
    ) -> None:
        self.k_neighbors = int(k_neighbors)
        self.idw_power = float(idw_power)
        self.eps = float(eps)
        self.include_target_neighbors = bool(include_target_neighbors)
        self.include_individual_neighbors = bool(include_individual_neighbors)

    def fit(
        self,
        coords_metric: np.ndarray,
        y_target: np.ndarray | None = None,
        aux_coords_by_var: dict[str, np.ndarray] | None = None,
        aux_values_by_var: dict[str, np.ndarray] | None = None,
    ) -> SpatialNeighborTransformer:
        """Fit ``cKDTree`` indices strictly on training sensors."""
        coords = np.asarray(coords_metric, dtype=float)
        if coords.ndim != 2 or coords.shape[1] != 2:
            raise ValueError(
                f"coords_metric must have shape (n, 2), got {coords.shape}."
            )
        if len(coords) == 0:
            raise ValueError("coords_metric must not be empty.")

        self.train_coords_ = coords.copy()
        self.tree_ = cKDTree(self.train_coords_)

        if self.include_target_neighbors:
            if y_target is None:
                raise ValueError(
                    "y_target is required when include_target_neighbors=True."
                )
            y_arr = np.asarray(y_target, dtype=float).ravel()
            if len(y_arr) != len(coords):
                raise ValueError(
                    f"y_target length ({len(y_arr)}) does not match coords_metric ({len(coords)})."
                )
            self.train_y_ = y_arr.copy()
        else:
            self.train_y_ = None

        self.aux_vars_: list[str] = []
        self.aux_safe_names_: dict[str, str] = {}
        self.aux_coords_: dict[str, np.ndarray] = {}
        self.aux_values_: dict[str, np.ndarray] = {}
        self.aux_trees_: dict[str, cKDTree] = {}

        used_prefixes: set[str] = set()
        if aux_coords_by_var and aux_values_by_var:
            for var_name in sorted(aux_coords_by_var.keys()):
                if var_name not in aux_values_by_var:
                    continue
                a_coords = np.asarray(aux_coords_by_var[var_name], dtype=float)
                a_vals = np.asarray(aux_values_by_var[var_name], dtype=float).ravel()
                if a_coords.ndim != 2 or a_coords.shape[1] != 2 or len(a_coords) == 0:
                    continue
                if len(a_vals) != len(a_coords):
                    continue

                base_prefix = _sanitize_var_prefix(var_name)
                safe_prefix = base_prefix
                suffix = 2
                while safe_prefix in used_prefixes:
                    safe_prefix = f"{base_prefix}_{suffix}"
                    suffix += 1
                used_prefixes.add(safe_prefix)

                self.aux_vars_.append(var_name)
                self.aux_safe_names_[var_name] = safe_prefix
                self.aux_coords_[var_name] = a_coords.copy()
                self.aux_values_[var_name] = a_vals.copy()
                self.aux_trees_[var_name] = cKDTree(self.aux_coords_[var_name])

        self.feature_names_out_ = self._build_feature_names()
        return self

    def _build_feature_names(self) -> list[str]:
        names: list[str] = []
        if self.include_target_neighbors:
            names.extend(
                [
                    "idw_val",
                    "knn_mean",
                    "knn_std",
                    "nearest_sensor_m",
                    "mean_knn_dist_m",
                ]
            )
            if self.include_individual_neighbors:
                for i in range(1, self.k_neighbors + 1):
                    names.append(f"nn_val_{i}")
                    names.append(f"nn_dist_{i}")
        for var_name in self.aux_vars_:
            safe_var = self.aux_safe_names_[var_name]
            names.append(f"aux_{safe_var}_idw")
            names.append(f"aux_{safe_var}_nearest_m")
        return names

    def get_feature_names_out(self) -> list[str]:
        """Return ordered output feature column names."""
        if not hasattr(self, "feature_names_out_"):
            raise RuntimeError("SpatialNeighborTransformer must be fitted first.")
        return list(self.feature_names_out_)

    def _compute_idw(self, dists: np.ndarray, vals: np.ndarray) -> np.ndarray:
        """Vectorized IDW computation averaging all coincident zero-distance matches."""
        zero_mask = dists <= 1e-12
        has_zero = np.any(zero_mask, axis=1)

        inv_d = 1.0 / np.power(np.maximum(dists, self.eps), self.idw_power)
        weight_sum = np.sum(inv_d, axis=1, keepdims=True)
        weights = np.where(
            weight_sum > 0.0,
            inv_d / np.maximum(weight_sum, 1e-15),
            1.0 / dists.shape[1],
        )
        idw = np.sum(weights * vals, axis=1)

        if np.any(has_zero):
            z_sub = zero_mask[has_zero]
            v_sub = vals[has_zero]
            idw[has_zero] = np.sum(v_sub * z_sub, axis=1) / np.sum(z_sub, axis=1)
        return idw

    def transform(
        self,
        query_coords_metric: np.ndarray,
        query_is_train: bool = False,
    ) -> pd.DataFrame:
        """Compute spatial neighbor features for query locations.

        Parameters
        ----------
        query_coords_metric:
            Metric ``(x, y)`` query coordinates of shape ``(n_query, 2)``.
        query_is_train:
            Set to ``True`` when transforming the training sensors inside model
            ``.fit()`` to strictly exclude self-matches.
        """
        if not hasattr(self, "tree_"):
            raise RuntimeError("SpatialNeighborTransformer must be fitted before transform.")

        q_coords = np.asarray(query_coords_metric, dtype=float)
        if q_coords.ndim != 2 or q_coords.shape[1] != 2:
            raise ValueError(
                f"query_coords_metric must have shape (n, 2), got {q_coords.shape}."
            )

        data: dict[str, np.ndarray] = {}

        if self.include_target_neighbors and self.train_y_ is not None:
            dists, vals = _query_k_neighbors_vectorized(
                tree=self.tree_,
                ref_coords=self.train_coords_,
                ref_values=self.train_y_,
                query_coords=q_coords,
                k_target=self.k_neighbors,
                exclude_self=query_is_train,
            )
            data["idw_val"] = self._compute_idw(dists, vals)
            data["knn_mean"] = np.mean(vals, axis=1)
            data["knn_std"] = np.std(vals, axis=1)
            data["nearest_sensor_m"] = dists[:, 0]
            data["mean_knn_dist_m"] = np.mean(dists, axis=1)

            if self.include_individual_neighbors:
                for i in range(self.k_neighbors):
                    data[f"nn_val_{i + 1}"] = vals[:, i]
                    data[f"nn_dist_{i + 1}"] = dists[:, i]

        for var_name in self.aux_vars_:
            safe_var = self.aux_safe_names_[var_name]
            a_dists, a_vals = _query_k_neighbors_vectorized(
                tree=self.aux_trees_[var_name],
                ref_coords=self.aux_coords_[var_name],
                ref_values=self.aux_values_[var_name],
                query_coords=q_coords,
                k_target=min(self.k_neighbors, len(self.aux_values_[var_name])),
                exclude_self=query_is_train,
            )
            data[f"aux_{safe_var}_idw"] = self._compute_idw(a_dists, a_vals)
            data[f"aux_{safe_var}_nearest_m"] = a_dists[:, 0]

        if not data:
            return pd.DataFrame(index=range(len(q_coords)))

        return pd.DataFrame(data, columns=self.feature_names_out_)
