# SensingBee v2 — Principal Engineering & Geospatial ML Code Review Report

**Scope:** Line-by-line audit of all Python modules under `src/sensingbee/` (`schemas.py`, `geo.py`, `kde.py`, `dataset.py`, `features.py`, `models.py`, `uncertainty.py`, `evaluation.py`, `placement.py`, `pipeline.py`, `api/store.py`, `api/app.py`, `__init__.py`) plus `scripts/run_newcastle_study.py` and `scripts/build_static_site.py`.
**Methodology:** Static line-by-line code review combined with empirical edge-case reproduction against the current repository state (no files in `src/` or `tests/` were modified).

---

## 1. Executive Summary & Architecture Quality Score

### Overall Architecture Quality Score: **7.6 / 10**

| Dimension | Score | Assessment |
|---|---:|---|
| **Domain Architecture & Modularity** | **8.5 / 10** | Clean separation across schemas, CRS/grid utilities, KDE/placebo engine, anti-leakage neighbor transformer, spatial estimators, conformal/AoA uncertainty, CV evaluator, placement optimizer, pipeline, and FastAPI layer. |
| **Geospatial & Statistical Rigor** | **7.5 / 10** | Strong core design (true KDE in points/km² with 3.5h edge buffer, Spatial Placebo control, LOSO / spatial-block CV, cross-conformal calibration, Meyer & Pebesma AoA). However, several subtle statistical bugs were identified: sparsity stress-test bandwidth leakage, `toroidal_shift` buffer collapse, CV-vs-final temporal interaction mismatch, LOO-vs-block conformal scale proxy mismatch, OK off-diagonal nugget misspecification, and +1 conformal quantile offset. |
| **Numerical Stability & Edge Cases** | **6.5 / 10** | Happy-path Newcastle runs are solid, but non-ideal inputs trigger real failures: `np.inf` distances on 1-sensor training folds or 1-sensor auxiliary variables crash RFSI/RK; `±inf` values slip through CSV ingestion and `ExperimentSpec` validators; all-duplicate coordinates leave `oof_lower`/`oof_upper` as uninitialized C heap memory; coincident sensors break `compute_morans_i`, `AreaOfApplicability`, `exclude_self`, and OK/IDW tie-breaking. |
| **API Robustness & Production Safety** | **6.5 / 10** | Clean Pydantic contracts and FastAPI endpoints, but `ExperimentStore` grows unbounded in memory (OOM leak), CORS sets `allow_origins=["*"]` with `allow_credentials=True`, CSV/grid/resample inputs lack DoS bounds, upload errors swallow all exceptions as HTTP 400 with raw trace details, and `/api/health` shares the sync worker pool with heavy CPU endpoints. |
| **Maintainability & Hygiene** | **8.0 / 10** | Well-documented, typed, readable Python 3.11+. Minor dead code (unused `extract_urban_features` in pipeline, unused `aux_data` in `.predict()`, legacy reflection dispatch in `api/app.py` and `api/store.py`) and duplicated version strings. |

**Finding Counts:** **5 P0 Critical** | **11 P1 High** | **8 P2 Medium** | **4 P3 Polish** (28 actionable findings total).

---

## 2. Prioritized Findings

### P0 — Critical (Crashes, Memory Corruption, Severe Leakage, Security/DoS)

---

#### [P0-1] `np.inf` neighbor distances on 1-sensor reference sets crash `RFSIInterpolator` and `RegressionKrigingInterpolator`
- **Location:** `src/sensingbee/features.py:50-54`, `src/sensingbee/features.py:277-285`, `src/sensingbee/evaluation.py:94-112`
- **Failure Scenario (Empirically Verified):**
  When `exclude_self=True` and `n_ref == 1`, `_query_k_neighbors_vectorized` returns `dists = np.full((n_query, k_target), np.inf, dtype=float)`. Those `inf` values propagate directly into `nearest_sensor_m`, `mean_knn_dist_m`, `nn_dist_*`, and `aux_<var>_nearest_m`. Passing `X_train` to `RandomForestRegressor.fit()` immediately crashes with:
  `ValueError: Input X contains infinity or a value too large for dtype('float32').`
  This triggers in **two realistic production scenarios**:
  1. **Sparse auxiliary variable:** A network has 20 `NO2` sensors and 2 `CO` sensors. During CV, when one `CO` sensor is held out, `_filter_aux_for_fold` leaves 1 `CO` sensor (`n_ref == 1`). Both `RFSIInterpolator` and `RegressionKrigingInterpolator` crash immediately.
  2. **Uneven `spatial_block` CV:** With 4–5 sensors (e.g., 3–4 dense urban sensors + 1 distant suburban sensor) and `cv_strategy="spatial_block"`, `KMeans` places the 1 isolated sensor in its own cluster; when the dense cluster is held out as the test fold, `len(train_idx) == 1`, crashing `RFSIInterpolator` (verified live on a 4-sensor Newcastle subset).
- **Recommended Surgical Fix:**
  1. In `features.py:50-54`, compute actual finite Euclidean distances to the single point (or use a finite sentinel such as `0.0` when `n_ref == 1` with `exclude_self=True`, and in `SpatialNeighborTransformer.fit()` skip auxiliary variables with `< 2` training points when `include_target_neighbors` / self-exclusion is required, or compute finite distances to the single non-self point for non-colocated queries and a finite fallback for colocated queries).
  2. In `evaluation.py:iter_spatial_splits`, enforce a minimum training fold size (at least 2 sensors for spatial models) or fall back cleanly when `KMeans` creates a fold leaving `< 2` training sensors.
- **Unit Test to Add:**
  `test_rfsi_and_rk_handle_single_aux_sensor_and_single_train_fold`:
  (a) Fit/predict `RFSIInterpolator` and `RegressionKrigingInterpolator` with 5 target sensors and an auxiliary variable containing only 1 sensor; assert finite predictions with no `ValueError`.
  (b) Run `evaluate_model_cv("rfsi", ...)` with 4 clustered + 1 isolated sensor under `spatial_block` (`n_splits=2`); assert finite metrics.

---

#### [P0-2] `±Inf` and `NaN` bypass CSV ingestion, MAD outlier filtering, and `ExperimentSpec` validators
- **Location:** `src/sensingbee/dataset.py:76-78, 155-169, 206-226`, `src/sensingbee/schemas.py:118-137`, `src/sensingbee/kde.py:424-439`
- **Failure Scenario (Empirically Verified):**
  1. In `_normalize_samples_df` (`dataset.py:155, 169`), `pd.to_numeric(["10.0", "inf", "-inf"], errors="coerce")` preserves `np.inf`/`-np.inf`, which `.dropna()` **does not drop**. In `detect_outliers_mask` (`dataset.py:76-78`), `mask[~finite]` stays `False`, so even `filter_samples(..., remove_outliers=True)` retains `inf` in `target_df["Value"]` (verified live: `[10.0, inf, 12.0, 14.0, 15.0]`), crashing all estimators, metrics, and JSON serialization.
  2. In `_parse_sensors_from_csv` (`dataset.py:206-226`), `lon`/`lat` accept `"inf"`, `"-inf"`, and out-of-range coordinates (`lon=999, lat=999`), crashing UTM projection and `cKDTree`.
  3. In `ExperimentSpec._valid_bandwidths` (`schemas.py:135`), `any(bw <= 0 for bw in v)` evaluates to `False` for `float("nan")` and `float("inf")` (verified live: `ExperimentSpec(..., kde_bandwidths_m=[float("nan")])` and `[float("inf")]` both pass validation!). Passing `inf` into `pipeline.py:163` (`margin_m = max(3500.0, 3.5 * max(spec.kde_bandwidths_m))`) feeds `inf` into `city_poly.buffer(inf)`.
  4. `ExperimentSpec.sparsity_fractions` (`schemas.py:118`) has no validator at all; passing `[float("nan")]` crashes `run_sparsity_stress_test` at `evaluation.py:457` (`int(round(nan * n_total))`).
- **Recommended Surgical Fix:**
  1. In `dataset.py:_normalize_samples_df`, filter `out = out[np.isfinite(out["Value"])]` after `pd.to_numeric`.
  2. In `dataset.py:_parse_sensors_from_csv` and `_parse_sensors_from_geojson`, filter finite `lon`/`lat` and validate `-180.0 <= lon <= 180.0` and `-90.0 <= lat <= 90.0` (raising `ValueError` if invalid/empty).
  3. In `dataset.py:detect_outliers_mask`, set `mask[~finite] = True` so non-finite values are always flagged as outliers.
  4. In `schemas.py:ExperimentSpec`:
     - Update `_valid_bandwidths` to check `not math.isfinite(bw) or bw <= 0 or bw > 100_000.0`.
     - Add a validator for `sparsity_fractions` requiring non-empty finite floats in `(0.0, 1.0]`.
  5. In `kde.py:compute_kde_intensity_km2`, validate `math.isfinite(h) and h > 0.0` and finite coordinates.
- **Unit Test to Add:**
  `test_inf_and_nan_rejected_in_uploads_and_spec`:
  (a) Upload CSV containing `"inf"`, `"-inf"`, `"NaN"` in `Value` and `lon`/`lat` (`999`, `inf`); assert non-finite rows are dropped/rejected and `filter_samples` returns strictly finite values.
  (b) Assert `ExperimentSpec` raises `ValidationError` for `kde_bandwidths_m=[float("nan")]`, `[float("inf")]`, and `sparsity_fractions=[float("nan")]` or `[-0.5]`.

---

#### [P0-3] Empty CV splits under coincident coordinates leave `oof_lower`/`oof_upper` as uninitialized heap memory
- **Location:** `src/sensingbee/evaluation.py:94-112, 345-363`
- **Failure Scenario (Empirically Verified):**
  When all sensors share identical coordinates (or `KMeans` collapses to 1 cluster), `iter_spatial_splits(..., strategy="spatial_block")` yields **zero** splits because `len(train_idx) == 0` for the single cluster (`evaluation.py:109`).
  `evaluate_model_cv` never checks `if not splits:`:
  - `oof_preds` stays all-`NaN` (silently overwritten with `mean(y)` at line 347).
  - `np.nanmedian(oof_nearest_m)` emits `RuntimeWarning: All-NaN slice encountered` and returns `NaN`.
  - Lines 351–352 allocate `oof_lower = np.empty(n)` and `oof_upper = np.empty(n)`. Because `for _, test_idx in splits:` executes **0 times**, `oof_lower` and `oof_upper` retain **uninitialized C heap memory** (verified live: `[0.0e+000, 4.9e-324, 9.9e-324, ...]`, which can also contain arbitrary `NaN` or `1e308`), corrupting `picp` and `mpiw` or crashing JSON serialization!
- **Recommended Surgical Fix:**
  1. In `evaluation.py:iter_spatial_splits` (`spatial_block`), count distinct unique coordinates; if fewer than 2 distinct coordinates exist, raise a clear `ValueError("spatial_block requires at least 2 distinct sensor coordinates.")` (and cap `k_eff = min(k_eff, n_distinct_coords)` to avoid `KMeans` `ConvergenceWarning`).
  2. In `evaluation.py:evaluate_model_cv`, immediately assert `if not splits: raise ValueError(...)`, initialize `oof_lower = np.full(n, np.nan)` and `oof_upper = np.full(n, np.nan)`, and verify `np.all(np.isfinite(oof_lower))` after calibration.
- **Unit Test to Add:**
  `test_spatial_block_all_coincident_coords_raises_clean_value_error`:
  Call `evaluate_model_cv("idw", np.tile([100.0, 100.0], (5, 1)), None, y, names, strategy="spatial_block")` and assert `ValueError` is raised instead of returning uninitialized memory.

---

#### [P0-4] Data leakage & evaluation inconsistency in `run_sparsity_stress_test` (RQ2)
- **Location:** `src/sensingbee/pipeline.py:424-441`, `src/sensingbee/evaluation.py:394-510`
- **Failure Scenario (Empirically Verified):**
  1. **Bandwidth-selection leakage from dropped sensors and outer test folds:** `pipeline.py:426` passes `X_urban=X_final_sensors` into `run_sparsity_stress_test`. `X_final_sensors` was computed at `pipeline.py:272-292` using `selected_bandwidth_m` tuned on **100% of sensors**. `run_sparsity_stress_test` never receives `kde_poi_catalog`, `kde_bandwidths_m`, or `tune_bandwidth_nested=True`. Therefore:
     - At `retained_fraction = 0.25`, the KDE bandwidth was tuned using the 75% removed sensors.
     - Even at `retained_fraction = 1.0`, the bandwidth was tuned globally (leaking test folds), causing `sparsity_curve(1.0)` RMSE to disagree with primary nested-CV `metrics` (verified live on Newcastle NO2: RFSI `9.9038` vs `9.7543`, RK `6.9962` vs `7.0284`).
  2. **Auxiliary sensor leakage on 2-tuple `aux_data`:** At `evaluation.py:476-482`, when `aux_data` entries are 2-tuples `(a_coords, a_vals)` without sensor names, `run_sparsity_stress_test` keeps **100% of auxiliary sensors** even when thinning to 25%, leaking dropped sensors' auxiliary readings into the thinned network.
  3. **Row-level instead of sensor-level subsampling & duplicate `n_keep`:** `perm = rng.permutation(n_total)` (`evaluation.py:453`) subsamples rows rather than unique sensors, and small datasets clamp multiple fractions to `n_keep=4` (running duplicate evaluations under different `retained_fraction` labels).
- **Recommended Surgical Fix:**
  1. Extend `run_sparsity_stress_test` to accept `kde_poi_catalog`, `kde_categories`, `kde_bandwidths_m`, `kde_kernel`, and `tune_bandwidth_nested` and forward them to `evaluate_model_cv`, passing `X_urban=X_static_sensors` (NOT `X_final_sensors`) from `pipeline.py:426`.
  2. Subsample unique sensor names (`unique_sensors = sorted(set(names))`) rather than row indices.
  3. For 2-tuple `aux_data` without names, filter auxiliary points by coordinate match (`cKDTree` distance `<= 1e-6`) against the retained sensor coordinates (or drop dropped-sensor coordinates).
- **Unit Test to Add:**
  `test_sparsity_stress_test_matches_primary_cv_at_100pct_and_retunes_bandwidth`:
  Run `run_experiment` with `run_sparsity_stress_test=True, sparsity_fractions=[1.0, 0.5], tune_bandwidth_nested=True` and assert `sparsity_curve(1.0)` RMSE equals primary CV RMSE for every model; also assert 2-tuple `aux_data` is thinned proportionally to retained sensors.

---

#### [P0-5] Unbounded memory leak, DoS vectors, and invalid CORS policy in FastAPI backend
- **Location:** `src/sensingbee/api/store.py:45-131`, `src/sensingbee/api/app.py:39-45, 255-331`, `src/sensingbee/dataset.py:171-180`, `src/sensingbee/geo.py:109-120`
- **Failure Scenario:**
  1. **Unbounded OOM cache (`store.py:47-48`):** `self._datasets` and `self._experiments` grow forever with no LRU cap, TTL, or delete endpoint. Every `ExperimentResult` stores full `grid_predictions`, `grid_kde_layers`, and `city_geojson` (~1–5 MB each); repeated runs or uploads inevitably OOM the process.
  2. **CORS spec violation (`app.py:39-45`):** `allow_origins=["*"]` combined with `allow_credentials=True` is an OWASP security misconfiguration (Starlette reflects arbitrary `Origin` headers with `Access-Control-Allow-Credentials: true`).
  3. **Trivial memory/CPU DoS vectors:**
     - `DatasetUploadRequest` (`schemas.py:60-78`) has no size limit on `samples_csv`/`sensors_csv`.
     - `resample_freq="1ms"` on a 5-day dataset (`dataset.py:175`) tries to materialize 432M rows -> instant OOM.
     - Uploading a country-sized `city_geojson` (or two sensors 1,000 km apart) with `grid_resolution_m=100.0` causes `np.meshgrid` (`geo.py:115`) to allocate billions of points -> instant OOM.
- **Recommended Surgical Fix:**
  1. Replace plain `dict` in `ExperimentStore` with `OrderedDict` LRU caches (`max_datasets: int = 32`, `max_experiments: int = 128`, pinning `DEMO_DATASET_ID` from eviction).
  2. In `app.py:41`, set `allow_credentials=False` (or load explicit origins from `SENSINGBEE_CORS_ORIGINS` env var).
  3. Enforce payload size limits on `DatasetUploadRequest` (e.g., `max_length=10_000_000` on CSV strings), validate `resample_freq` against an explicit allowlist (`{"15min", "30min", "h", "6h", "12h", "D", "W", "ME"}`), and guard `build_metric_grid` with `MAX_GRID_CELLS = 250_000` before calling `np.meshgrid`.
- **Unit Test to Add:**
  `test_store_lru_eviction_and_dos_guards`:
  (a) Insert `max_experiments + 5` results into `ExperimentStore` and assert oldest entries are evicted while `newcastle-demo` stays pinned.
  (b) Assert `build_metric_grid` raises `ValueError` for a 500 km × 500 km polygon at `resolution_m=100.0`, and `DatasetUploadRequest` / `_normalize_samples_df` rejects `resample_freq="1ms"`.

---

### P1 — High (Scientific/Statistical Bugs, Coincident-Sensor Defects, Concurrency Bugs)

---

#### [P1-1] Ordinary Kriging mis-specifies off-diagonal covariance for coincident sensors (`C(0) = sill` instead of `partial_sill`) and jumps discontinuously
- **Location:** `src/sensingbee/models.py:153-155, 185-187, 299-341`, `src/sensingbee/features.py:234-236`
- **Failure Scenario (Empirically Verified):**
  1. In `OrdinaryKrigingInterpolator`, `_variogram_fn(0.0)` returns `0.0`, so `_covariance(0.0)` returns `sill = nugget_ + partial_sill_`. For two **distinct** sensors `i != j` at identical coordinates (`pair_dists[i, j] == 0.0`), the covariance matrix gets `cov_mat[i, j] = sill` instead of `partial_sill_` (violating geostatistical theory where nugget variance is uncorrelated measurement error on the diagonal only). Verified live: with a single duplicate pair `(0,0)` having `y=10` and `y=50`, `cov[0, 1] = 150.14 = sill` (vs `partial_sill = 142.63`), driving `cond(A) = 2.00e+07`!
  2. At `models.py:338-341`, `exact_mask` overwrites the prediction with `nbr_vals[exact_mask, 0]` and sets `stds[exact_mask] = 0.0`. Verified live: at `(1.0, 0.0)` OK predicts `29.75 ± 3.98` (average of 10 and 50), then jumps discontinuously to **`10.0 ± 0.0`** at `(0.0, 0.0)`!
  3. The same arbitrary `first_zero` tie-breaking occurs in `IDWInterpolator.predict` (`models.py:153-155`) and `SpatialNeighborTransformer._compute_idw` (`features.py:234-236`): at `(0,0)`, OK returned `10.0` while IDW returned `50.0` instead of the mean `30.0`!
- **Recommended Surgical Fix:**
  1. In `OrdinaryKrigingInterpolator._covariance`, add `nugget_` ONLY on the true diagonal (`i == j`) of `cov_mat`; evaluate off-diagonal `d == 0` entries as `partial_sill_` (and `c0` at `d == 0` as `partial_sill_` unless exact noiseless interpolation with `nugget == 0`).
  2. For coincident exact matches in `IDWInterpolator.predict` and `SpatialNeighborTransformer._compute_idw`, average ALL zero-distance observations per row: `np.sum(vals * zero_mask, axis=1) / np.sum(zero_mask, axis=1)`. For OK, average coincident observations or retain the nugget-consistent kriging estimate and variance.
- **Unit Test to Add:**
  `test_coincident_sensors_averaged_consistently_in_idw_and_ok`:
  Fit `IDWInterpolator` and `OrdinaryKrigingInterpolator` with two colocated sensors at `(0,0)` (`y=10, 50`) plus 4 surrounding sensors; assert IDW predicts `30.0` at `(0,0)`, OK matrix has `cov[0,1] == partial_sill_` (well-conditioned), and OK prediction at `(0,0)` is continuous with `(1e-3, 0)`.

---

#### [P1-2] `exclude_self=True` silently leaks self-matches when `>= k_query` sensors are coincident
- **Location:** `src/sensingbee/features.py:62-84`
- **Failure Scenario (Empirically Verified):**
  When `exclude_self=True` and `exact_same_array=False` (e.g., querying auxiliary variables during training, or querying a subset of training coordinates), `is_self = raw_dists <= self_tol`. If `>= k_query` reference points coincide at distance `<= self_tol` (e.g., 3 colocated sensors with `k_target=2`, `k_query=3`), `masked_dists` becomes `[inf, inf, inf]`. `np.argsort(masked_dists)[:, :2]` selects columns `[0, 1]`, and `np.take_along_axis(raw_dists, order, axis=1)` pulls back the original `raw_dists = 0.0` and colocated values (verified live: returned `dists=[[0.0, 0.0]], vals=[[20.0, 30.0]]`), defeating self-exclusion.
- **Recommended Surgical Fix:**
  If any selected entry in `np.take_along_axis(masked_dists, order, axis=1)` is `inf` and `k_query < n_ref`, fall back for those rows to querying `k=n_ref` (or `query_ball_point` / full distance vector) so genuine non-coincident neighbors are retrieved; if literally all `n_ref` points are coincident with the query, return a deterministic finite fallback (global mean of `ref_values` and finite distance) rather than leaking zero-distance self-matches.
- **Unit Test to Add:**
  `test_exclude_self_with_three_colocated_points_excludes_all_zero_distance_matches`:
  Call `_query_k_neighbors_vectorized` with 3 points at `(0,0)` (`vals=[10, 20, 30]`) and 1 point at `(100,0)` (`val=99`), querying `(0,0)` with `k_target=2, exclude_self=True`; assert returned `dists` are `[[100.0, 100.0]]` and `vals` are `[[99.0, 99.0]]`.

---

#### [P1-3] `compute_morans_i` includes self-correlation under duplicate sensor coordinates and lacks `k >= 1` / finite-coords guards
- **Location:** `src/sensingbee/evaluation.py:118-156`
- **Failure Scenario (Empirically Verified):**
  Line 144 comments `# Exclude self (column 0, or row index match)` but only slices `nbr_idxs = idxs[:, 1 : k_eff + 1]`. When two sensors share identical coordinates, `cKDTree` can return `[j, i, ...]` for row `i`, leaving `i` (self!) inside `nbr_idxs` and adding `z_i^2 > 0` to the numerator.
  Verified live: on 3 pairs of anti-correlated colocated sensors `([10, -10], [10, -10], [10, -10])`, true `k=1` Moran's I is **`-1.0`**, yet `compute_morans_i` returned **`0.0`**!
  Additionally, `k <= 0` raises `ZeroDivisionError` (`weight = 1.0 / 0.0`), and `NaN`/`Inf` in `coords` raises an unhandled `ValueError` from `cKDTree`.
- **Recommended Surgical Fix:**
  Return `None` if `k < 1` or `not np.all(np.isfinite(coords))`. Explicitly exclude `idxs == np.arange(n)[:, None]` (masking self-index to the end before slicing `:k_eff`), matching the comment's stated intent.
- **Unit Test to Add:**
  `test_morans_i_excludes_self_on_duplicate_coordinates`:
  Construct 3 pairs of colocated points with opposite residuals `[+10, -10, +10, -10, +10, -10]` and assert `compute_morans_i(coords, res, k=1) == pytest.approx(-1.0)`.

---

#### [P1-4] `toroidal_shift` Spatial Placebo folds the 3.5 km exterior buffer into the unbuffered city box, inflating density 1.6x and breaking edge protection
- **Location:** `src/sensingbee/kde.py:648-650`, `src/sensingbee/pipeline.py:160, 191-196`, `src/sensingbee/evaluation.py:604-609`
- **Failure Scenario (Empirically Verified):**
  `poi_catalog` is generated over `city_poly.buffer(margin_m)` (`margin_m >= 3500 m`), but `study_bounds_metric` passed to `generate_fake_poi_catalog` is the **unbuffered** city bounding box. In `toroidal_shift`:
  `new_x = minx + np.mod((xs - minx) + shift_x, span_x)`
  Every exterior buffer POI is wrapped **inside** `[minx, maxx] x [miny, maxy]`. Verified live on Newcastle `primary_roads`: POI count inside the city bounding box jumped from **242 to 386 (1.60x inflation)** while exterior buffer POIs dropped to **0**, simultaneously distorting intensity magnitude and re-introducing border edge effects that the real map avoids!
- **Recommended Surgical Fix:**
  Wrap modulo the **buffered** domain bounding box (`buffered_bounds` derived from the union of `poi_catalog` extents or `city_poly.buffer(margin_m).bounds`), preserving both the interior POI density distribution and exterior edge-effect buffer.
- **Unit Test to Add:**
  `test_toroidal_shift_preserves_exterior_buffer_and_interior_density`:
  Apply `generate_fake_poi_catalog(..., method="toroidal_shift")` to a buffered POI catalog and assert that POIs still exist in the exterior buffer outside `city_poly.bounds` and that interior POI density remains within ±25% of the original catalog (not 1.6x inflated).

---

#### [P1-5] `include_temporal_interactions=True` causes CV-vs-final-model feature mismatch under `kde` and `fake_map_control` (and omits `cos_dow`)
- **Location:** `src/sensingbee/pipeline.py:70-85, 185-196, 204-212, 307-310`
- **Failure Scenario (Empirically Verified):**
  - Under `geo_feature_mode="cell_count"`, `_apply_temporal_interactions` runs BEFORE primary CV (`pipeline.py:185-187`), so both CV and the final model see `4 * n_cat` columns.
  - Under `geo_feature_mode in ("kde", "fake_map_control")`, `evaluate_model_cv` computes KDE features inside each fold **without** calling `_apply_temporal_interactions` (`n_cat` columns), whereas `pipeline.py:307-310` DOES call `_apply_temporal_interactions` before fitting the final grid model (`4 * n_cat` columns — verified live: 12 `_x_` interaction columns appeared in `feature_importances` even though CV never trained on them!).
  - Consequently, reported CV metrics and conformal calibration residuals belong to a different feature set than the deployed grid predictions.
  - Furthermore, `_apply_temporal_interactions` adds `sin_hour`, `cos_hour`, `sin_dow`, omitting **`cos_dow`** (incomplete cyclical encoding), and produces all-`NaN` columns if `timestamp_used == ""`.
- **Recommended Surgical Fix:**
  1. Pass `include_temporal_interactions` and `timestamp_used` into `evaluate_model_cv` (and `select_bandwidth_nested_cv` / `evaluate_geo_ablation`), or apply interactions via a shared transform callback so CV and final refit use identical columns.
  2. Add `cos_dow = math.cos(2.0 * math.pi * (ts.dayofweek / 7.0))` and raise `ValueError` if `pd.isna(ts)`.
- **Unit Test to Add:**
  `test_temporal_interactions_applied_identically_in_cv_and_final_fit`:
  Spy on `SpatialModel.fit` feature counts during `run_experiment(..., geo_feature_mode="kde", include_temporal_interactions=True)` and assert CV folds and final refit receive identical column lists including `cos_dow`.

---

#### [P1-6] Conformal calibration: LOO-vs-block `scale_proxy` mismatch, `NaN` collapse to `q_hat = 0`, and +1 order-statistic offset
- **Location:** `src/sensingbee/pipeline.py:362-375`, `src/sensingbee/uncertainty.py:33-66`
- **Failure Scenario (Empirically Verified):**
  1. **LOO vs. block scale mismatch (`pipeline.py:362-375`):** Under `spatial_block` CV, `best_oof_preds` are out-of-block predictions made at inter-block distances (~1.5–3 km), while `pipeline.py` calibrates `SplitConformalCalibrator` using `train_nearest_m` (leave-one-out within-block distance ~200–400 m, or `0.0` for coincident sensors!). Meanwhile `evaluation.py:338-360` used fold-wise `oof_nearest_m`. This inflates nonconformity scores `|r| / scale` for dense sensors and makes grid intervals inconsistent with the reported cross-conformal PICP/MPIW.
  2. **`NaN` silently collapses `q_hat_` to `0.0` (`uncertainty.py:66`):** `np.quantile(scores, q_level, method="higher")` returns `NaN` if even one score is `NaN`; then Python's `max(0.0, float('nan'))` evaluates to **`0.0`** (verified live!), producing zero-width intervals `[pred, pred]` everywhere!
  3. **+1 order-statistic bias (`uncertainty.py:65-66`):** With `q_level = ceil((n+1)*cl) / n`, NumPy's `method="higher"` picks index `ceil(q_level * (n - 1)) = k` instead of `k - 1` (0-indexed) whenever `0 < k < n`. Verified live: for `n=19, cl=0.90`, the exact finite-sample rank is `ceil(20*0.90) = 18` (`18.0`), but `SplitConformalCalibrator` returns **`19.0`** (always 1 rank too wide).
  4. `_compute_scale` (`uncertainty.py:36`) does not validate `len(arr) == n` or finite values in `scale_proxy`.
- **Recommended Surgical Fix:**
  1. Return `oof_nearest_m` from `evaluate_model_cv` (or store it alongside `oof_preds`) and pass `scale_proxy=best_oof_nearest_m` to `calibrator.fit()` in `pipeline.py:372`.
  2. In `SplitConformalCalibrator.fit()`, validate `np.all(np.isfinite(yt))` and `np.all(np.isfinite(yp))` (or filter finite pairs and raise if empty) and validate `len(arr) == n` and finite `scale_proxy` in `_compute_scale`.
  3. Compute the exact finite-sample conformal quantile directly:
     `rank_idx = min(n - 1, max(0, int(math.ceil((n + 1) * self.confidence_level)) - 1))`
     `self.q_hat_ = float(max(0.0, np.sort(scores)[rank_idx]))`
- **Unit Test to Add:**
  `test_conformal_exact_rank_and_nan_rejection`:
  (a) Fit `SplitConformalCalibrator(0.90, local_scaling=False)` on `scores = np.arange(1, 20)` and assert `q_hat_ == 18.0`.
  (b) Pass a `NaN` prediction and assert `ValueError` (never `q_hat_ == 0.0`).
  (c) Assert `scale_proxy` length mismatch raises `ValueError`.

---

#### [P1-7] `AreaOfApplicability` threshold collapses to `1e-6` under coincident sensor pairs and explodes on zero-variance features
- **Location:** `src/sensingbee/uncertainty.py:137-172`
- **Failure Scenario (Empirically Verified):**
  1. When sensors occur in coincident pairs (e.g., dual instruments at the same site), `nn_dists[:, 1] == 0.0` for all paired sensors. Consequently `q25 == q75 == iqr == 0.0`, and `self.threshold_` collapses to `1e-6`. Verified live: a query point just **10 meters** away (`DI = 0.011`) is flagged **`within_aoa = False`**, collapsing `aoa_coverage_fraction` to `0.0`!
  2. At line 138, constant training columns (e.g., an empty POI layer at sensors, or a zero-valued temporal interaction) get `self.std_ = 1.0` instead of zero weight. If grid cells have non-zero values (e.g., `500 pts/km²`), raw unscaled values dominate Euclidean `di_scores` by orders of magnitude.
  3. `score()` does not validate that `X_query` has the same feature count as `X_train` or finite values.
- **Recommended Surgical Fix:**
  1. Compute `di_train` over deduplicated unique rows (or distance to the nearest *non-identical* training point `dist > 1e-9`, falling back to `p95` of positive distances if most points are duplicated).
  2. Set `weights[std <= 1e-9] = 0.0` so zero-variance training features do not distort `di_scores` with raw unscaled magnitudes.
  3. Validate `mat.shape[1] == len(self.mean_)` and finite values in `fit()` and `score()`.
- **Unit Test to Add:**
  `test_aoa_handles_paired_coincident_sensors_and_constant_feature`:
  Fit `AreaOfApplicability` on 3 pairs of colocated sensors with a constant zero column; assert `threshold_ > 0.1` and a query point 10m from a sensor is `within_aoa == True`.

---

#### [P1-8] `ensure_metric_crs` accepts non-metric projected CRSs (feet) and severely distorted Web Mercator (`EPSG:3857`)
- **Location:** `src/sensingbee/geo.py:56-58`
- **Failure Scenario (Empirically Verified):**
  `ensure_metric_crs` checks only `if crs_obj.is_projected: return working, crs_obj.to_string()`.
  Verified live:
  - `EPSG:2263` (New York State Plane in **US survey feet**) is returned untouched as `crs_metric`, causing a **3.28x error** in every distance, grid spacing, and KDE bandwidth, and a **10.76x error** in `points/km²` KDE intensities!
  - `EPSG:3857` (Web Mercator) is returned untouched as `crs_metric`; at Newcastle's latitude (55°N), Web Mercator inflates distances by **1.74x** and areas by **3.04x**, corrupting bandwidths, buffers, and KDE intensities!
- **Recommended Surgical Fix:**
  Only short-circuit when `crs_obj.is_projected`, `crs_obj.to_epsg() != 3857`, and all planar axes have unit conversion factor `≈ 1.0` meter (`abs(axis.unit_conversion_factor - 1.0) < 1e-6`). Otherwise reproject via `wgs84.estimate_utm_crs()` / `_fallback_utm_crs`. Also guard `_fallback_utm_crs` against non-finite `lon`/`lat`.
- **Unit Test to Add:**
  `test_ensure_metric_crs_reprojects_feet_and_web_mercator`:
  Pass GeoDataFrames in `EPSG:2263` and `EPSG:3857` to `ensure_metric_crs` and assert both are reprojected to local UTM metric CRSs.

---

#### [P1-9] Global pre-CV statistical outlier removal leaks test distribution and masks errors on real spikes
- **Location:** `src/sensingbee/dataset.py:553-573`, `src/sensingbee/pipeline.py:121-125`
- **Failure Scenario:**
  `filter_samples(remove_outliers=True)` runs `detect_outliers_mask` (global median + MAD across **all** sensors at that timestamp) *before* cross-validation splits are constructed, deleting unflagged statistical outlier sensors from both training and test folds.
  - Dropping hardware-flagged `suspect` rows pre-CV is valid deterministic QA filtering.
  - Dropping unflagged extreme values pre-CV (a) uses held-out test sensors to compute global median/MAD (mild distributional leakage) and (b) **silently removes real pollution peaks from the test set**, making CV RMSE, MAE, and conformal PICP artificially optimistic compared to real-world deployment.
- **Recommended Surgical Fix:**
  Split `remove_outliers` into (1) pre-CV hardware `suspect` filtering (`remove_suspect=True`) and (2) optional in-fold training-only statistical outlier filtering inside `evaluate_model_cv` (fit MAD threshold strictly on `y[train_idx]`, drop outliers from `train_idx` only, evaluate on all non-suspect test sensors). If pre-CV statistical removal is retained for backward compatibility, explicitly log how many sensors were dropped in `summary_notes` and `ModelMetrics`.
- **Unit Test to Add:**
  `test_statistical_outlier_filtering_does_not_leak_test_fold_distribution`:
  Verify that changing an unflagged extreme value on a held-out test sensor does not alter which training sensors are retained inside its CV fold.

---

#### [P1-10] `compute_cell_count_features` crashes on empty `categories=[]` and drops POIs on shared cell edges
- **Location:** `src/sensingbee/kde.py:489, 524-536, 595`
- **Failure Scenario (Empirically Verified):**
  1. Calling `compute_cell_count_features(..., categories=[])` produces `grid_df = pd.DataFrame({})` with **0 rows** (`shape (0, 0)`). Line 595 `grid_df.iloc[matched_cells]` immediately crashes with `IndexError: positional indexers are out-of-bounds` (verified live).
  2. Calling `compute_kde_feature_matrix(..., categories=[])` similarly returns shape `(0, 0)` instead of `(n_query, 0)` (verified live).
  3. Line 527 uses `predicate="within"` for POIs against adjacent square `box(...)` polygons. Any POI lying exactly on the shared edge between two grid cells is **excluded from both cells** (`within` is strict interior containment).
  4. Line 525 (`pois_work.to_crs(crs_m)`) crashes with `ValueError: Cannot transform naive geometries` if a POI GeoDataFrame has `crs=None`.
- **Recommended Surgical Fix:**
  1. Construct `pd.DataFrame(grid_counts, index=range(n_grid))` in `compute_cell_count_features` and `pd.DataFrame(cols, index=range(len(q)))` in `compute_kde_feature_matrix`.
  2. Change `predicate="within"` at line 527 to `predicate="intersects"` (line 529 already calls `drop_duplicates(subset=["_poi_id"], keep="first")`, ensuring boundary POIs are counted exactly once without double-counting).
  3. Guard `if pois_work.crs is None: pois_work = pois_work.set_crs(crs_m)`.
- **Unit Test to Add:**
  `test_empty_categories_and_boundary_pois_in_kde_and_cell_count`:
  Assert `compute_kde_feature_matrix(..., [])` has shape `(n_q, 0)`, `compute_cell_count_features(..., [])` returns `(n_s, 0)` and `(n_g, 0)` without raising, and a POI placed exactly on a shared cell boundary is counted once (total count conserved).

---

#### [P1-11] Concurrency, thread-safety, and error-handling defects in API & OSM loader
- **Location:** `src/sensingbee/api/app.py:217-220, 250, 274-289, 302, 327`, `src/sensingbee/api/store.py:55-91`, `src/sensingbee/kde.py:328-365`
- **Failure Scenario:**
  1. **Swallowing internal bugs as HTTP 400 & leaking exception internals (`app.py:274-289`):** Both branches in `upload_dataset`'s `except Exception` block return HTTP `400` (so `MemoryError` or internal `AttributeError` masquerades as client error), and raw `{exc}` strings are exposed in HTTP responses (`app.py:250, 286, 327`).
  2. **Health-check threadpool starvation (`app.py:217`):** `health_check()` is a sync `def`, sharing AnyIO's threadpool with CPU-heavy `run_experiment_endpoint()`. Under concurrent experiment load, `/api/health` stalls and triggers orchestrator restarts.
  3. **Lock contention & repeated recomputation (`store.py:55-91`):** `list_datasets()` and `_ensure_demo_loaded()` execute heavy work (`load_newcastle_demo_dataset()`, `summarize_dataset()` with `cKDTree` + MAD) **while holding `self._lock`**, blocking all concurrent reads. `summarize_dataset()` is also recomputed on every single `GET /api/datasets`, `GET /api/datasets/{id}`, and `POST /api/experiments/run` (`app.py:302`).
  4. **Global state race in OSM loader (`kde.py:328-365`):** `_try_load_osm_poi_catalog` mutates module-global `ox.settings.overpass_settings` without synchronization; concurrent calls with different `osm_date` values corrupt each other's queries.
- **Recommended Surgical Fix:**
  1. Change `health_check` to `async def`.
  2. In `upload_dataset`, only map known parsing/validation errors (`ValueError`, `KeyError`, `UnicodeDecodeError`, `pd.errors.ParserError`, `shapely.errors.GEOSException`) to HTTP `400`; log unexpected exceptions server-side and return HTTP `500` with a sanitized message.
  3. Cache the immutable `DatasetSummary` in `ExperimentStore` alongside each dataset; build `load_newcastle_demo_dataset()` outside the lock (or with a dedicated init lock) so reads never block.
  4. Protect `ox.settings.overpass_settings` mutation in `kde.py` with a module-level `threading.Lock()`.
- **Unit Test to Add:**
  `test_upload_internal_error_returns_500_and_summary_is_cached`:
  Monkeypatch `SensorDataset.from_upload` to raise `RuntimeError("internal")` and assert `/api/datasets/upload` returns `500` (not `400`); assert repeated `store.get_dataset_summary()` calls do not recompute `summarize()`.

---

### P2 — Medium (Validation Gaps, Model/Script Subtle Bugs, Silent Fallbacks)

---

#### [P2-1] Non-Point `sensors_geojson`, unvalidated `city_geojson`, duplicate sensor indices, pandas 2.x `"nan"` names, and `summarize()` outlier discrepancy
- **Location:** `src/sensingbee/dataset.py:152-153, 205, 251, 271-289, 321-355, 410-427, 487-490`, `src/sensingbee/pipeline.py:138`
- **Failure Scenario (Empirically Verified):**
  1. A Polygon/LineString feature in `sensors_geojson` crashes `_parse_sensors_from_geojson` at line 251 with `ValueError: x attribute access only provided for Point geometries` (verified live).
  2. `_parse_city_geojson` accepts Point/LineString geometries or invalid self-intersecting polygons without `make_valid` or geometry-type validation.
  3. `SensorDataset.create` (`dataset.py:321-355`) and `from_newcastle_folder` (`dataset.py:410-427`) do not deduplicate `sensors.index` or strip whitespace; duplicate sensor names cause `dataset.sensors_metric.loc[sensor_names.tolist()]` (`pipeline.py:138`) to return more rows than `len(sensor_names)`, crashing downstream joins.
  4. On pandas 2.x (`pyproject.toml` supports `pandas>=2.1`), `df[col].astype(str)` converts missing `NaN` cells to literal `"nan"` instead of dropping them (on pandas 3.0 `StringDtype` hides this, creating a version-dependent bug!).
  5. `summarize()` (`dataset.py:487-490`) pools all timestamps per variable when counting `outliers_detected`, whereas `filter_samples()` screens per single timestamp — causing summary warnings to contradict actual modeling removal counts.
- **Recommended Surgical Fix:**
  Validate Point geometries in `_parse_sensors_from_geojson` (or take `.centroid` with warning / reject non-Points with clear `ValueError`), validate Polygon/MultiPolygon + `shapely.make_valid` in `_parse_city_geojson`, deduplicate & strip `sensors.index` in `SensorDataset.create`, drop NA before `.astype(str)` in `_normalize_samples_df` and `_parse_sensors_from_csv`, and compute `summarize()` outliers per `(Variable, Timestamp)` group.
- **Unit Test to Add:**
  `test_dataset_validation_non_point_duplicate_index_and_missing_names`:
  Test Polygon in `sensors_geojson` (clean `ValueError`), duplicate `Sensor Name` index in `SensorDataset.create` (deduplicated cleanly), and `None`/`np.nan` in `object`-dtype `Sensor Name` column (dropped, never `"nan"`).

---

#### [P2-2] `ExperimentSpec` missing duplicate-model check & `OrdinaryKrigingInterpolator` silently handicapped by shared `k_neighbors=6`
- **Location:** `src/sensingbee/schemas.py:94-137`, `src/sensingbee/models.py:173, 659, 729`, `src/sensingbee/pipeline.py:174`
- **Failure Scenario:**
  1. `models=["idw", "idw"]` passes validation, runs `idw` twice, duplicates `metrics` entries, and overwrites keys in `{m.model: m for m in res.leakage_comparison}` (`scripts/run_newcastle_study.py:140`).
  2. `OrdinaryKrigingInterpolator` defaults to `k_neighbors=16` (`models.py:173`), and `RegressionKrigingInterpolator` explicitly uses `max(self.k_neighbors, 12)` (`models.py:659`). However, `pipeline.py:174` passes `k_neighbors=spec.k_neighbors` (default `6`, tuned for IDW/RFSI) to `create_model("ordinary_kriging", ...)`, silently restricting Ordinary Kriging to 6 neighbors in all benchmarks and putting it at an unfair disadvantage vs. Regression Kriging!
- **Recommended Surgical Fix:**
  Deduplicate `models` (preserving order) in `ExperimentSpec._non_empty_models`. In `OrdinaryKrigingInterpolator` or `create_model`, either expose `kriging_k_neighbors` separately or apply `max(self.k_neighbors, 12)` consistently with `RegressionKrigingInterpolator`.
- **Unit Test to Add:**
  `test_spec_deduplicates_models_and_ok_uses_sufficient_neighbors`:
  Assert `ExperimentSpec(..., models=["idw", "idw"]).models == ["idw"]` and verify `OrdinaryKrigingInterpolator` neighbor count consistency.

---

#### [P2-3] `select_bandwidth_nested_cv` ignores `X_urban`, loses sensor-name aux filtering in inner folds, and fails on 1 unique sensor
- **Location:** `src/sensingbee/kde.py:684-804`, `src/sensingbee/evaluation.py:169-192, 289-305`
- **Failure Scenario:**
  1. `evaluate_model_cv` supports passing both `X_urban` and `kde_poi_catalog`, concatenating them at lines 322–323, yet `select_bandwidth_nested_cv` does not accept `X_urban` — tuning bandwidth without the other covariates.
  2. `_filter_aux_for_fold` (`evaluation.py:189`) strips the 3rd tuple element (`a_names`), returning `(a_coords[keep], a_vals[keep])`. When `select_bandwidth_nested_cv` calls `_filter_aux_for_fold` on inner folds, name-based exclusion is silently disabled and only coordinate distance (`> 1e-6`) remains.
  3. If `len(y) >= 4` but `len(set(names)) == 1`, `select_bandwidth_nested_cv` passes line 714 and crashes inside `iter_spatial_splits`.
- **Recommended Surgical Fix:**
  Preserve `a_names[keep]` as a 3-tuple in `_filter_aux_for_fold`; guard `len(set(names)) < 2` at the top of `select_bandwidth_nested_cv`; optionally accept `X_base: pd.DataFrame | None = None` in `select_bandwidth_nested_cv` and concatenate with `X_kde`.
- **Unit Test to Add:**
  `test_filter_aux_preserves_names_and_bandwidth_selector_handles_single_sensor`:
  Assert `_filter_aux_for_fold` returns 3-tuples when given 3-tuples, and `select_bandwidth_nested_cv` returns `bw_list[0]` without crashing when `len(set(sensor_names)) == 1`.

---

#### [P2-4] Broad `except Exception:` swallowing hides real defects & query-dependent normalization in `geo.py`
- **Location:** `src/sensingbee/geo.py:63, 163-166, 191, 214, 240`, `src/sensingbee/kde.py:368`, `src/sensingbee/models.py:268, 526`
- **Failure Scenario:**
  1. `_try_load_osm_poi_catalog` (`kde.py:368`) catches all `Exception` and returns `None`, silently masking missing `pyarrow` (required by `gdf.to_parquet`, yet **absent from `pyproject.toml`**!) and corrupt cache files.
  2. `_try_extract_osm_proxies` (`geo.py:191, 240`) catches all `Exception`, hashes only `city_poly_wgs84.bounds` (ignoring `crs_metric` even though it caches projected `road_xy`), and `_kde_proxy_from_points` (`geo.py:163-166`) divides by `np.max(raw)` **of the query points** — causing train/test covariate shift whenever called separately on sensors vs. grid cells!
  3. `HistGBSpatialInterpolator.feature_importances()` (`models.py:516-530`) computes `permutation_importance` on in-sample `_X_train_, _y_train_` (inflating overfitted feature scores) and silently swallows all exceptions into an all-zero dict.
  4. `OrdinaryKrigingInterpolator.fit()` (`models.py:268`) silently swallows all exceptions during `curve_fit` without logging or exposing whether the variogram fit converged or fell back to heuristics.
- **Recommended Surgical Fix:**
  Narrow `except` clauses (`(ImportError, OSError, RuntimeError, ValueError)`), log warnings via `logging.getLogger(__name__)`, include `crs_metric` in `_try_extract_osm_proxies` cache key, remove query-dependent `max` scaling (or normalize by a fixed reference scale), expose `self.variogram_fit_converged_: bool` on `OrdinaryKrigingInterpolator`, and add `pyarrow` to the `[osm]` optional dependency group in `pyproject.toml`.
- **Unit Test to Add:**
  `test_ok_exposes_variogram_convergence_and_osm_cache_key_includes_crs`:
  Verify `ok.variogram_fit_converged_` is set accurately and `_kde_proxy_from_points` does not change sensor values when evaluated alongside grid points.

---

#### [P2-5] `recommend_new_sensors` tie-breaking contradicts docstring/comment and breaks on `NaN`
- **Location:** `src/sensingbee/placement.py:13-20, 47, 82-84`
- **Failure Scenario:**
  1. Line 82 comments `# Deterministic tie-breaking: highest score, then largest distance, then lowest cell_id`, but line 83 executes `best_pos = int(np.argmax(scores))`, breaking ties by arbitrary array order instead of largest distance then lowest `cell_id`.
  2. If `interval_width` contains `NaN`, `_normalize_01` returns all-`NaN` and `np.argmax` picks index `0`.
  3. `sensor_xy` shape validation checks `sensor_xy.ndim == 2` but omits `sensor_xy.shape[1] == 2`.
- **Recommended Surgical Fix:**
  Validate finite widths and `sensor_xy.shape[1] == 2`; implement the documented tie-breaker with `np.lexsort((cell_ids[eligible_idx], -dists_m[eligible_idx], -scores))[0]`.
- **Unit Test to Add:**
  `test_recommend_new_sensors_tie_breaking_uses_distance_then_cell_id`:
  Create 3 grid cells with identical scores, different distances and `cell_id`s; assert tie-breaking selects largest distance, then lowest `cell_id`.

---

#### [P2-6] Auxiliary feature-name collision in `SpatialNeighborTransformer` & dead `aux_data` parameter on `SpatialModel.predict`
- **Location:** `src/sensingbee/features.py:209-213`, `src/sensingbee/models.py:88-93, 134, 281, 411, 507, 665`
- **Failure Scenario:**
  1. If a dataset contains auxiliary variables `"PM2.5"` and `"PM25"` (or `"NO 2"` and `"NO_2"`), `safe_var` normalizes both to `"pm25"` / `"no_2"`. `self.feature_names_out_` accumulates duplicate column names while `data` overwrites the dict key, creating duplicate columns in `pd.DataFrame(data, columns=self.feature_names_out_)`.
  2. Every `SpatialModel.predict(..., aux_data=None)` accepts `aux_data` and completely ignores it (models correctly use only training-fitted `aux` to prevent leakage), misleading callers into thinking new `aux_data` passed to `predict()` is evaluated.
- **Recommended Surgical Fix:**
  Disambiguate colliding `safe_var` names with a deterministic suffix (`_2`, `_3`) in `SpatialNeighborTransformer._build_feature_names()`; document explicitly (or deprecate) `aux_data` on `.predict()`.
- **Unit Test to Add:**
  `test_spatial_neighbor_transformer_disambiguates_colliding_aux_names`:
  Fit `SpatialNeighborTransformer` with `aux_coords_by_var` keys `"PM2.5"` and `"PM25"`; assert `get_feature_names_out()` has unique column names and `transform()` returns matching distinct columns.

---

#### [P2-7] `pipeline.py` misleading config (`include_urban_features` vs unused `extract_urban_features`, hardcoded `use_osm=False`), `experiment_id` collision, and wasted geo ablation on pure-spatial models
- **Location:** `src/sensingbee/pipeline.py:50-54, 141-143, 163-169, 331-338, 512`
- **Failure Scenario:**
  1. `extract_urban_features` (`geo.py:244`) is **never called** by `pipeline.py` (only by `load_newcastle_demo_dataset`). `spec.include_urban_features=False` actually overrides `geo_feature_mode` to `"none"`.
  2. `pipeline.py:168` hardcodes `use_osm=False` with no option on `ExperimentSpec`, even though `osm_categories` implies OSM extraction.
  3. `_build_experiment_id` (`pipeline.py:50-54`) hashes `spec.dataset_id` (not dataset content/sample hash). Two different `SensorDataset` objects sharing a `dataset_id` (or after mutating/resetting a dataset) produce identical `experiment_id`s and overwrite each other in `ExperimentStore`.
  4. When `spec.models=["idw", "ordinary_kriging"]` and `spec.run_geo_ablation=True` (`pipeline.py:331-338`), `evaluate_geo_ablation` runs 6 full CV passes on a pure-spatial model that completely ignores geographic features, emitting zero warning.
  5. `city_geojson = json.loads(dataset.city.to_json())` (`pipeline.py:512`) can contain `NaN` property values (GeoPandas writes non-standard `NaN` tokens), which pass `json.loads` but crash FastAPI's strict JSON serializer (`ValueError: Out of range float values are not JSON compliant`).
- **Recommended Surgical Fix:**
  Include a lightweight dataset content hash (sensor count + sample count + value checksum) in `_build_experiment_id`; emit a `geo_warnings` entry (or skip/warn) when `run_geo_ablation=True` with no covariate-aware model in `spec.models`; sanitize `dataset.city` properties before `.to_json()` (e.g., keep only geometry + finite JSON-safe attributes); document `include_urban_features` / offline POI mode clearly or wire `use_osm` into `ExperimentSpec`.
- **Unit Test to Add:**
  `test_city_geojson_with_nan_property_serializes_cleanly_and_ablation_warns_on_idw_only`:
  Attach a `NaN` column to `dataset.city`, run `run_experiment(..., models=["idw"], run_geo_ablation=True)`, assert `json.dumps(result.model_dump(), allow_nan=False)` succeeds and `geo_warnings` notes that `idw` ignores geographic covariates.

---

#### [P2-8] Edge-case & CLI bugs in `scripts/run_newcastle_study.py` and `scripts/build_static_site.py`
- **Location:** `scripts/run_newcastle_study.py:42-67, 140-156, 181-217, 260`, `scripts/build_static_site.py:105-118, 157`
- **Failure Scenario:**
  1. `run_newcastle_study.py:181, 205`: Indexing `rq1_df[["variable", ...]]` / `rq3_df[...]` raises `KeyError` when the DataFrame is empty (before `_format_latex_table` can run its `if df.empty:` guard).
  2. `run_newcastle_study.py:42-67`: `_format_latex_table` only escapes `_`, leaving `%`, `&`, `#`, `$`, `^` unescaped (breaks LaTeX compilation on variable names like `PM2.5 (%)`).
  3. `run_newcastle_study.py:140-156`: Running with `--cv-strategy random_kfold` (explicitly allowed by argparse!) labels `random_kfold` as `spatial_cv` / `spatial_rmse` and `spatial_block` as `ablation_cv` / `ablation_rmse`, inverting the sign and meaning of `optimism_gap_rmse`.
  4. `build_static_site.py:105`: `shutil.rmtree(out_dir)` executes *before* checking `STATIC_SRC.exists()` and without guarding against dangerous paths like `--out .` or `--out /`.
  5. `build_static_site.py:115-116`: String replace `href="/static/` / `src="/static/` only matches double-quoted HTML attributes and silently misses single quotes or CSS `url(/static/...)`.
- **Recommended Surgical Fix:**
  Guard `if not rq1_df.empty:` before column slicing; escape `% & # $ ^` in `_format_latex_table`; compute `spatial_rmse` vs `random_rmse` by explicit strategy name rather than assuming primary is spatial; in `build_static_site.py`, verify `STATIC_SRC.exists()` and reject `out_dir.resolve() in {Path("/"), REPO_ROOT}` before `rmtree`, and use regex `r'(["\'])/static/'` for path rewriting.
- **Unit Test to Add:**
  `test_study_script_random_kfold_column_alignment_and_latex_escaping`:
  Verify `_format_latex_table` escapes `% & #` and `run_study(..., cv_strategy="random_kfold")` assigns `spatial_rmse` to `spatial_block` and `ablation_rmse` to `random_kfold`.

---

### P3 — Polish (Dead Code, Hygiene, Minor Precision)

---

#### [P3-1] Legacy reflection scaffolding in `api/app.py` and `api/store.py`
- **Location:** `src/sensingbee/api/app.py:58-100`, `src/sensingbee/api/store.py:15-36`
- **Issue:** `_load_dataset_from_upload` uses 43 lines of `inspect.signature` branching to probe 4 hypothetical signatures of `SensorDataset.from_upload`, and `store.py` probes `("summarize", "summary", "to_summary")` via `hasattr`, even though both live in the same package.
- **Fix:** Call `SensorDataset.from_upload(payload, dataset_id=dataset_id)` and `dataset.summarize()` directly so static type checkers (`mypy`/`pyright`) can verify contracts.
- **Unit Test:** Existing `test_api_and_ui.py` covers upload & summary endpoints.

#### [P3-2] Hardcoded version string duplicated across 4 files
- **Location:** `pyproject.toml:7`, `src/sensingbee/__init__.py:68`, `src/sensingbee/api/app.py:25`, `scripts/build_static_site.py:157`
- **Issue:** `"2.0.0a1"` is hardcoded in four separate files, creating version drift risk on release bumps.
- **Fix:** Import `__version__` from `sensingbee` in `app.py` and `build_static_site.py`.
- **Unit Test:** `assert app.API_VERSION == sensingbee.__version__`.

#### [P3-3] Runtime `assert` used for data integrity invariant in `kde.py`
- **Location:** `src/sensingbee/kde.py:556`
- **Issue:** `assert joined_s["_sensor_pos"].is_unique` is stripped when Python runs with `-O`.
- **Fix:** Replace with `if not joined_s["_sensor_pos"].is_unique: raise RuntimeError(...)`.
- **Unit Test:** Verify uniqueness check still raises under `python -O` (or unit-test the invariant helper).

#### [P3-4] Minor defensive inconsistencies & deployment caveats
- **Locations:**
  - `src/sensingbee/geo.py:281`: `extract_urban_features` assumes `crs_metric` when `coords_metric_gdf.crs is None`, whereas `ensure_metric_crs` (`geo.py:51`) assumes `EPSG:4326`.
  - `src/sensingbee/geo.py:376`: `build_buffered_city_polygon` crashes with `ValueError: not enough values to unpack` on an empty GeoDataFrame.
  - `src/sensingbee/dataset.py:176`: `resample_freq` computes `median` over valid + suspect readings *then* marks the entire resampled bin `suspect=True` via `"suspect": "max"`, discarding valid readings in the same bin.
  - `src/sensingbee/evaluation.py:625-674`: `evaluate_geo_ablation` computes `delta_rmse_vs_*` from pre-rounded 4-decimal `m.rmse` values (minor 0.0001 rounding drift).
  - `src/sensingbee/models.py:138`: `IDWInterpolator.predict` raises `AttributeError` before `fit()` instead of `RuntimeError` (inconsistent with `SpatialNeighborTransformer` and `SplitConformalCalibrator`).
  - `src/sensingbee/api/store.py:55-64`: Redundant `if not self._demo_initialized:` check after `if self._demo_initialized and DEMO_DATASET_ID in self._datasets: return`; also document that `ExperimentStore` is process-local (incompatible with `uvicorn --workers > 1` without an external store).
- **Fix:** Standardize CRS/empty checks, filter `suspect` before median or warn on resampling, compute deltas before rounding, raise `RuntimeError` on unfitted `IDWInterpolator`, and document single-worker requirement in `run_server`.
- **Unit Test:** `test_unfitted_idw_raises_runtime_error_and_empty_city_polygon_raises_value_error`.

---

## 3. Specific Edge-Case Audit Checklist

| Edge-Case Area | Audited Modules & Lines | Status | Summary of Findings |
|---|---|---|---|
| **Duplicate / coincident sensor coordinates** | `models.py:153-155, 185-187, 299-341`; `features.py:62-84, 234-236`; `evaluation.py:94-112, 139-145`; `uncertainty.py:155-172` | **FAIL (6 bugs)** | **P0-3:** All-coincident coords produce empty `spatial_block` splits & uninitialized `oof_lower`/`oof_upper`. **P1-1:** OK sets off-diagonal `cov=sill` (`cond=2e7`) & discontinuous exact match; IDW/OK pick arbitrary `first_zero` instead of mean. **P1-2:** `exclude_self` fails when `>= k_query` points coincide. **P1-3:** `compute_morans_i` includes self-correlation (`0.0` instead of `-1.0`). **P1-7:** AoA threshold collapses to `1e-6` on paired sensors. |
| **Constant targets (`std(y) == 0`)** | `models.py:203-210`; `evaluation.py:134, 368`; `uncertainty.py:65-66`; `pipeline.py` | **PASS (with 1 caveat)** | `OrdinaryKrigingInterpolator` (`is_constant_=True`), `compute_morans_i` (returns `None`), `r2` (`0.0`), and `SplitConformalCalibrator` (`q_hat=0.0`) all handle constant `y` cleanly on LOSO (verified live: all 5 models achieved `RMSE=0.0`). Caveat: crashes under `spatial_block` if `n_sensors=4` triggers P0-1. |
| **Tiny sensor counts (`n < k_neighbors`, `n < n_splits`)** | `features.py:50-54, 88-95`; `models.py:138, 289, 403, 490, 636`; `evaluation.py:55, 89, 303, 485`; `kde.py:740-748` | **FAIL (2 bugs)** | `n < k_neighbors` is safely padded/clamped in IDW/OK/RFSI/HistGB. **P0-1:** `spatial_block` with `n=4` (or uneven clustering) can yield `len(train_idx) == 1`, crashing RFSI/HistGB with `inf` distances (verified live). **P2-3:** `select_bandwidth_nested_cv` crashes if `len(y) >= 4` with only 1 unique sensor. |
| **`NaN` / `Inf` in uploaded CSVs & specs** | `dataset.py:76-78, 155-169, 206-226`; `schemas.py:118-137`; `uncertainty.py:66`; `placement.py:13-20` | **FAIL (3 bugs)** | **P0-2:** `±inf` survives CSV `pd.to_numeric` + `dropna` + MAD screening; `NaN`/`Inf` bypass `ExperimentSpec.kde_bandwidths_m` and `sparsity_fractions`. **P1-6:** Single `NaN` collapses conformal `q_hat_` to `0.0`. **P2-1:** Missing string cells become literal `"nan"` on pandas 2.x. |
| **Empty POI categories in `kde.py`** | `kde.py:438, 475-494, 520-596` | **FAIL (1 bug)** | Empty `gdf` for a present category is handled cleanly (`0.0` column). **P1-10:** Empty `categories=[]` crashes `compute_cell_count_features` with `IndexError` and returns `(0, 0)` from `compute_kde_feature_matrix`. |
| **`include_temporal_interactions=True` edge cases** | `pipeline.py:70-85, 148-152, 185-196, 307-310` | **FAIL (1 bug)** | **P1-5:** Applied in CV for `cell_count`, skipped in CV for `kde`/`fake_map_control` yet applied to final model (CV-vs-final feature mismatch, verified live); omits `cos_dow`; returns all-`NaN` on empty `timestamp_used`. |
| **Data leakage audit** | `pipeline.py:121-125, 362-375, 424-441`; `evaluation.py:159-192, 394-510`; `kde.py:648-650, 684-804` | **FAIL (4 issues)** | Core outer CV (`evaluate_model_cv`) and nested bandwidth tuning (`select_bandwidth_nested_cv`) are genuinely leak-free for primary CV. **P0-4:** `run_sparsity_stress_test` leaks full-dataset `selected_bandwidth_m` via `X_final_sensors` and leaks 2-tuple `aux_data`. **P1-9:** Pre-CV MAD outlier removal leaks test distribution & hides peak errors. **P1-4:** `toroidal_shift` wraps exterior buffer into city box. **P2-3:** `_filter_aux_for_fold` drops sensor names before inner CV. |
| **API robustness, thread safety & store growth** | `api/store.py:45-131`; `api/app.py:39-45, 217-331`; `geo.py:109-120`; `dataset.py:171-180` | **FAIL (3 bugs)** | **P0-5:** Unbounded LRU-less memory growth in `ExperimentStore`, invalid wildcard+credentials CORS, no CSV/resample/grid-cell DoS bounds. **P1-11:** All upload exceptions swallowed as HTTP 400 with raw messages, sync `/api/health` shares heavy CPU pool, lock held during demo synthesis & summary recomputation, unguarded `ox.settings` mutation. |
| **Dead code, unused parameters & silent exceptions** | `geo.py:63, 214, 240, 244`; `kde.py:368`; `models.py:88-93, 268, 526`; `pipeline.py:168`; `api/app.py:58-100`; `api/store.py:15-36` | **WARN (4 items)** | **P2-4:** Broad `except Exception:` in OSM loaders (hiding missing `pyarrow`), OK `curve_fit`, and HistGB permutation importance. **P2-6:** Unused `aux_data` parameter across all `.predict()` methods. **P2-7:** `extract_urban_features` unused in `pipeline.py`; `use_osm=False` hardcoded. **P3-1/P3-2:** Legacy reflection dispatch & 4x duplicated version string. |

---

## 4. Recommended Fix Order

1. **Immediate (Ship-Blocking — P0):**
   - Fix `features.py:50-54` (`n_ref == 1` `inf` crash) and `evaluation.py:iter_spatial_splits` / `oof_lower` initialization (**P0-1, P0-3**).
   - Enforce finite validation across `dataset.py` CSV/GeoJSON loaders and `schemas.py` validators (**P0-2**).
   - Wire nested bandwidth selection & sensor-level thinning into `run_sparsity_stress_test` (**P0-4**).
   - Add LRU eviction to `ExperimentStore`, fix CORS `allow_credentials=False`, and add CSV/resample/grid-cell DoS bounds (**P0-5**).
2. **Next Sprint (Scientific & API Integrity — P1):**
   - Fix OK off-diagonal nugget covariance + coincident-sensor averaging in OK/IDW (**P1-1**), `exclude_self` multi-coincident fallback (**P1-2**), `compute_morans_i` self-exclusion (**P1-3**), and AoA coincident-pair threshold (**P1-7**).
   - Fix `toroidal_shift` buffered wrapping (**P1-4**), `include_temporal_interactions` CV consistency (**P1-5**), conformal `oof_nearest_m` / `NaN` / exact quantile rank (**P1-6**), `ensure_metric_crs` unit/Mercator checks (**P1-8**), empty categories / boundary POIs (**P1-10**), and API error/locking hygiene (**P1-11**).
   - Separate hardware `suspect` filtering from in-fold statistical outlier filtering (**P1-9**).
3. **Hardening & Cleanup (P2–P3):**
   - Address dataset geometry/index validation (**P2-1**), OK default neighbor count (**P2-2**), narrow exception handling & add `pyarrow` to `[osm]` (**P2-4**), placement tie-breaking (**P2-5**), scripts (**P2-8**), and dead reflection/version cleanup (**P3-1..P3-4**).
