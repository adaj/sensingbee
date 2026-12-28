"""Shared Pydantic data contracts for SensingBee core, API, UI, and tests."""

from __future__ import annotations

import math
from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator


ALLOWED_RESAMPLE_FREQS: frozenset[str] = frozenset(
    {"15min", "30min", "h", "H", "2h", "6h", "12h", "D", "W", "ME", "M"}
)


ModelName = Literal[
    "idw",
    "ordinary_kriging",
    "rfsi",
    "hist_gb",
    "regression_kriging",
]

CVStrategy = Literal[
    "loso",
    "spatial_block",
    "random_kfold",  # Strictly for leakage ablation studies (RQ3)
]

GeoFeatureMode = Literal[
    "none",
    "cell_count",
    "kde",
    "fake_map_control",
]

FakeMapMethod = Literal[
    "rotate_shift",
    "toroidal_shift",
]

KDEKernel = Literal[
    "gaussian",
    "quartic",
]


class DatasetSummary(BaseModel):
    """Diagnostic summary of a loaded urban sensor dataset."""

    dataset_id: str
    name: str
    n_sensors: int
    n_samples: int
    variables: list[str]
    timestamps: list[str]
    crs_source: str = "EPSG:4326"
    crs_metric: str
    bbox_wgs84: list[float] = Field(
        ..., description="[min_lon, min_lat, max_lon, max_lat]"
    )
    suspect_readings_count: int = 0
    outliers_detected: int = 0
    median_nearest_sensor_m: float = 0.0
    max_nearest_sensor_m: float = 0.0
    warnings: list[str] = Field(default_factory=list)


class DatasetUploadRequest(BaseModel):
    """JSON upload payload (avoids python-multipart dependency while supporting browser FileReader)."""

    name: str = Field(..., min_length=1, max_length=120)
    samples_csv: str = Field(
        ...,
        max_length=16_000_000,
        description="CSV with columns: Variable, Sensor Name, Timestamp, Value (optional: Flagged as Suspect Reading)",
    )
    sensors_csv: str | None = Field(
        default=None,
        max_length=16_000_000,
        description="CSV with columns: Sensor Name, lon, lat (or Sensor Centroid Longitude/Latitude)",
    )
    sensors_geojson: dict[str, Any] | None = Field(
        default=None,
        description="GeoJSON FeatureCollection of Point sensors with Sensor Name property",
    )
    city_geojson: dict[str, Any] | None = Field(
        default=None,
        description="Optional GeoJSON Polygon/MultiPolygon boundary of the city",
    )
    resample_freq: str | None = Field(
        default=None,
        description="Optional pandas resample frequency (e.g. 'h', '6h', 'D', 'W', 'ME')",
    )

    @field_validator("resample_freq")
    @classmethod
    def _valid_resample_freq(cls, v: str | None) -> str | None:
        if v is None:
            return None
        cleaned = v.strip()
        if not cleaned:
            return None
        if cleaned not in ALLOWED_RESAMPLE_FREQS:
            raise ValueError(
                f"Unsupported resample_freq {v!r}. Allowed frequencies: "
                f"{sorted(ALLOWED_RESAMPLE_FREQS)}"
            )
        return cleaned


class ExperimentSpec(BaseModel):
    """Declarative, reproducible specification for a spatial interpolation experiment."""

    dataset_id: str
    target_variable: str
    timestamp: str | None = Field(
        default=None,
        description="Specific ISO timestamp to map; if None, uses latest available timestamp.",
    )
    models: list[ModelName] = Field(
        default_factory=lambda: [
            "idw",
            "ordinary_kriging",
            "rfsi",
            "regression_kriging",
        ]
    )
    cv_strategy: CVStrategy = "loso"
    n_splits: int = Field(default=5, ge=2, le=20)
    include_cross_sensor_features: bool = True
    include_urban_features: bool = True
    geo_feature_mode: GeoFeatureMode = "kde"
    kde_kernel: KDEKernel = "gaussian"
    kde_bandwidths_m: list[float] = Field(
        default_factory=lambda: [100.0, 300.0, 1000.0],
        description="Candidate kernel bandwidths in meters selected strictly on training folds.",
    )
    tune_bandwidth_nested: bool = True
    run_geo_ablation: bool = False
    fake_map_method: FakeMapMethod = "rotate_shift"
    n_fake_map_replicates: int = Field(default=3, ge=1, le=10)
    osm_categories: list[str] | None = Field(
        default=None,
        description="Optional mechanism-guided POI categories; defaults to variable-specific set.",
    )
    include_temporal_interactions: bool = False
    k_neighbors: int = Field(default=6, ge=2, le=30)
    idw_power: float = Field(default=2.0, gt=0.0, le=6.0)
    grid_resolution_m: float = Field(default=500.0, ge=100.0, le=5000.0)
    confidence_level: float = Field(default=0.90, ge=0.50, le=0.99)
    suggest_new_sensors: int = Field(default=5, ge=0, le=25)
    run_sparsity_stress_test: bool = False
    sparsity_fractions: list[float] = Field(default_factory=lambda: [1.0, 0.75, 0.50, 0.25])
    remove_outliers: bool = True
    random_state: int = 42

    @field_validator("models")
    @classmethod
    def _non_empty_models(cls, v: list[ModelName]) -> list[ModelName]:
        if not v:
            raise ValueError("At least one model must be specified.")
        return list(dict.fromkeys(v))

    @field_validator("kde_bandwidths_m")
    @classmethod
    def _valid_bandwidths(cls, v: list[float]) -> list[float]:
        if not v or any(
            (not math.isfinite(float(bw))) or float(bw) <= 0.0 or float(bw) > 100_000.0
            for bw in v
        ):
            raise ValueError(
                "kde_bandwidths_m must contain finite positive metric bandwidths (<= 100000 m)."
            )
        return sorted(set(float(bw) for bw in v))

    @field_validator("sparsity_fractions")
    @classmethod
    def _valid_sparsity_fractions(cls, v: list[float]) -> list[float]:
        if not v or any(
            (not math.isfinite(float(f))) or float(f) <= 0.0 or float(f) > 1.0
            for f in v
        ):
            raise ValueError(
                "sparsity_fractions must be non-empty finite values in (0.0, 1.0]."
            )
        return sorted(set(float(f) for f in v), reverse=True)


class ModelMetrics(BaseModel):
    """Evaluation metrics for a single model under a CV strategy."""

    model: ModelName
    cv_strategy: CVStrategy
    rmse: float
    mae: float
    r2: float
    bias: float
    morans_i_residuals: float | None = None
    picp: float | None = Field(
        default=None, description="Prediction Interval Coverage Probability"
    )
    mpiw: float | None = Field(
        default=None, description="Mean Prediction Interval Width"
    )
    fit_seconds: float = 0.0
    n_eval_points: int = 0


class GeoAblationRow(BaseModel):
    """Controlled comparison of no-geography vs cell-count vs KDE (points/km²) vs fake-map placebo."""

    geo_mode: GeoFeatureMode
    model: ModelName
    cv_strategy: CVStrategy
    rmse: float
    rmse_std: float | None = Field(
        default=None, description="Std across fake-map replicates when geo_mode=='fake_map_control'"
    )
    mae: float
    r2: float
    selected_bandwidth_m: float | None = None
    delta_rmse_vs_none: float | None = Field(
        default=None, description="Negative indicates error reduction over no-geography baseline."
    )
    delta_rmse_vs_fake_map: float | None = Field(
        default=None, description="Negative indicates genuine geographic gain over fake-map placebo."
    )


class SparsityPoint(BaseModel):
    """Performance and uncertainty degradation at a given fraction of retained sensors."""

    retained_fraction: float
    n_sensors: int
    model: ModelName
    rmse: float
    mae: float
    r2: float
    mean_interval_width: float | None = None


class FeatureImportanceItem(BaseModel):
    feature: str
    importance: float


class SensorRecommendation(BaseModel):
    rank: int
    lon: float
    lat: float
    uncertainty_width: float
    nearest_sensor_m: float
    score: float
    outside_aoa: bool


class GridCellPrediction(BaseModel):
    cell_id: int
    lon: float
    lat: float
    prediction: float
    lower: float
    upper: float
    interval_width: float
    nearest_sensor_m: float
    di_score: float = Field(
        ..., description="Dissimilarity Index for Area of Applicability (AoA)"
    )
    within_aoa: bool


class SensorObservationPoint(BaseModel):
    sensor_name: str
    lon: float
    lat: float
    observed: float
    oof_prediction: float | None = None
    residual: float | None = None


class ExperimentResult(BaseModel):
    """Complete serializable output of an experiment run for UI rendering and export."""

    experiment_id: str
    spec: ExperimentSpec
    timestamp_used: str
    best_model: ModelName
    metrics: list[ModelMetrics]
    leakage_comparison: list[ModelMetrics] = Field(
        default_factory=list,
        description="Optional side-by-side comparison of spatial CV vs random K-Fold",
    )
    geo_ablation: list[GeoAblationRow] = Field(
        default_factory=list,
        description="Controlled comparison: none vs cell_count vs kde (points/km²) vs fake_map_control",
    )
    selected_bandwidth_m: float | None = None
    geo_categories_used: list[str] = Field(default_factory=list)
    kde_layer_names: list[str] = Field(default_factory=list)
    grid_kde_layers: dict[str, list[float]] = Field(
        default_factory=dict,
        description="Per-category KDE intensity (points/km²) aligned with grid_predictions order",
    )
    geo_warnings: list[str] = Field(default_factory=list)
    sparsity_curve: list[SparsityPoint] = Field(default_factory=list)
    feature_importances: list[FeatureImportanceItem] = Field(default_factory=list)
    sensors: list[SensorObservationPoint]
    grid_predictions: list[GridCellPrediction]
    city_geojson: dict[str, Any]
    recommended_sensors: list[SensorRecommendation] = Field(default_factory=list)
    aoa_coverage_fraction: float
    aoa_threshold: float
    summary_notes: list[str] = Field(default_factory=list)
