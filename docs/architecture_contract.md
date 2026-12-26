# SensingBee v2 — Architecture & Interface Contract

This contract coordinates parallel development across three specialized engineering roles:
- **Core Geo-ML Engineer** (`src/sensingbee/` excluding `api/`, `ui/`, `schemas.py`, plus `scripts/`)
- **UI & API Architect** (`src/sensingbee/api/`, `src/sensingbee/ui/`)
- **QA & Scientific Verifier** (`tests/`)

## 1. File Ownership (Disjoint Boundaries)
- `pyproject.toml`, `src/sensingbee/schemas.py`, `docs/architecture_contract.md`: Orchestrator-owned (do not break existing fields).
- `src/sensingbee/`:
  - `__init__.py`
  - `dataset.py` — `SensorDataset` class, CSV/GeoJSON/Newcastle Urban Observatory loaders, realistic Newcastle benchmark generator (`load_newcastle_demo_dataset()`), QA diagnostics (`DatasetSummary`), outlier filtering (`iqr` / `mad` / suspect flag).
  - `geo.py` — Metric CRS projection (`ensure_metric_crs`, auto UTM via `estimate_utm_crs`), metric grid generation inside city polygon (`build_metric_grid`), urban context features helper (`extract_urban_features`).
  - `kde.py` — **Geohunter-inspired KDE Density & Spatial Placebo Engine**:
    - `MECHANISM_CATEGORIES`: mechanism-guided POI category mapping per target variable (`NO2`, `PM2.5`, `CO`, `Noise`, `Temperature`, `Humidity`).
    - `load_poi_catalog(city_metric, categories=None, margin_m=3000.0, use_osm=False, osm_date=None, cache_dir=None)` -> `dict[str, gpd.GeoDataFrame]` in metric CRS with mandatory **edge-effect buffer** (`margin_m >= 3 * max(bandwidths)`).
    - `compute_kde_intensity_km2(query_coords_metric, poi_coords_metric, bandwidth_m, kernel="gaussian", cutoff_sigma=3.5) -> np.ndarray` — true **points/km²** intensity (NOT probability density normalized to sum 1!), vectorized via `scipy.spatial.cKDTree`. Supports `"gaussian"` and `"quartic"` kernels.
    - `compute_kde_feature_matrix(query_coords_metric, poi_catalog, categories, bandwidth_m, kernel="gaussian") -> pd.DataFrame` — exact calculation at sensor coordinates (for training) and grid centroids (for prediction with identical `bandwidth_m`). Columns named `kde_<category>_km2`.
    - `compute_cell_count_features(sensor_gdf_metric, grid_gdf_metric, poi_catalog, categories, resolution_m) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]` — cell polygon counting + `gpd.sjoin(predicate="within")` with strict sensor-index uniqueness assertion, boundary-sensor warning, and optional `sjoin_nearest(max_distance=...)` fallback. Columns named `count_<category>`.
    - `generate_fake_poi_catalog(poi_catalog, study_bounds_metric, method="rotate_shift", seed=42) -> dict[str, gpd.GeoDataFrame]` — **Spatial Placebo / Fake Map Control** preserving total POI count and internal spatial autocorrelation while breaking true geographic alignment with sensors.
    - `select_bandwidth_nested_cv(...) -> float` — inner spatial CV selecting optimal `bandwidth_m` strictly on training-fold sensors (zero outer test leakage).
    - `check_geo_degrees_of_freedom(n_categories, n_sensors) -> list[str]` — emits warning when `n_categories / max(n_sensors, 1) > 0.20`.
  - `features.py` — Strictly leakage-free scikit-learn transformers (`BaseEstimator, TransformerMixin`) using `scipy.spatial.cKDTree`.
  - `models.py` — Unified `SpatialModel` interface (`IDWInterpolator`, `OrdinaryKrigingInterpolator`, `RFSIInterpolator`, `HistGBSpatialInterpolator`, `RegressionKrigingInterpolator`, `create_model`).
  - `uncertainty.py` — `SplitConformalCalibrator`, `AreaOfApplicability`.
  - `evaluation.py` — `iter_spatial_splits`, `compute_morans_i`, `evaluate_model_cv(...) -> tuple[ModelMetrics, np.ndarray, np.ndarray, np.ndarray]`, `evaluate_geo_ablation(...) -> list[GeoAblationRow]`, `run_sparsity_stress_test(...) -> list[SparsityPoint]`.
  - `placement.py` — `recommend_new_sensors(grid_predictions, grid_coords_metric, sensor_coords_metric, n_suggestions, min_spacing_m) -> list[SensorRecommendation]`.
  - `pipeline.py` — High-level `run_experiment(dataset: SensorDataset, spec: ExperimentSpec) -> ExperimentResult` orchestrating QA, geo feature mode (`none`, `cell_count`, `kde`, `fake_map_control`), nested bandwidth tuning, spatial CV, leakage comparison, optional `geo_ablation`, conformal calibration, AoA, grid prediction, `grid_kde_layers`, and sensor placement.
- `scripts/run_newcastle_study.py` — Reproducible CLI benchmark script generating CSV/JSON/LaTeX-ready tables for RQ1 (geo ablation), RQ2 (sparsity stress-test), and RQ3 (leakage ablation).
- `src/sensingbee/api/`: `store.py`, `app.py` (all REST routes + GeoJSON export including optional KDE layer properties).
- `src/sensingbee/ui/static/`: `index.html`, `styles.css`, `api.js`, `map.js`, `charts.js`, `app.js` (includes Geo Feature Mode selector, bandwidths, Nested CV toggle, Run Geo Ablation toggle, KDE Density map layer switcher in points/km², and Geo Ablation verdict + comparison table).

## 2. REST API Contract (`src/sensingbee/api/app.py`)
- `GET /api/health` -> `{"status": "ok", "version": "2.0.0a1"}`
- `GET /api/datasets` -> `list[DatasetSummary]`
- `GET /api/datasets/{dataset_id}` -> `DatasetSummary`
- `POST /api/datasets/demo/newcastle` -> `DatasetSummary`
- `POST /api/datasets/upload` (body: `DatasetUploadRequest`) -> `DatasetSummary`
- `POST /api/experiments/run` (body: `ExperimentSpec`) -> `ExperimentResult`
- `GET /api/experiments/{experiment_id}` -> `ExperimentResult`
- `GET /api/experiments/{experiment_id}/geojson` -> GeoJSON FeatureCollection of interpolated grid points (+ uncertainty + AoA + KDE layers when present) + sensors + recommended sensors
- `GET /` -> serves `src/sensingbee/ui/static/index.html`

## 3. Core Scientific Invariants (Verified by QA Agent)
1. **Zero spatial leakage (including nested bandwidth tuning):** Under `loso` and `spatial_block`, perturbing a held-out test sensor's target value by `+1e5` produces ZERO change in training features, selected `bandwidth_m`, and OOF predictions for that test fold.
2. **Metric CRS:** All spatial distances, KDE kernels, edge buffers, variograms, grids, and spacing thresholds are computed in meters in an automatically estimated UTM projection.
3. **True KDE intensity (points/km²):** Doubling the POI points at identical coordinates doubles the KDE intensity linearly (unlike probability-normalized `gaussian_kde`).
4. **Edge-effect protection:** POIs in the exterior buffer zone (outside city polygon, within kernel reach) contribute to border cell/sensor KDE estimates.
5. **Spatial Placebo integrity:** `generate_fake_poi_catalog` preserves total POI count and internal spatial cluster structure while breaking geographic alignment with sensors.
6. **Deterministic reproducibility & offline resilience:** Same `ExperimentSpec` + `random_state` yields identical results with zero network access required.
