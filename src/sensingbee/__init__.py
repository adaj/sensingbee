"""SensingBee: Uncertainty-aware spatial interpolation of urban sensor networks."""

from __future__ import annotations

from sensingbee.dataset import (
    SensorDataset,
    detect_outliers_mask,
    load_newcastle_demo_dataset,
)
from sensingbee.evaluation import (
    compute_morans_i,
    evaluate_geo_ablation,
    evaluate_model_cv,
    iter_spatial_splits,
    run_sparsity_stress_test,
)
from sensingbee.features import SpatialNeighborTransformer
from sensingbee.geo import (
    URBAN_FEATURE_COLUMNS,
    build_metric_grid,
    ensure_metric_crs,
    extract_urban_features,
)
from sensingbee.kde import (
    ALL_SUPPORTED_CATEGORIES,
    DEFAULT_POI_CATEGORIES,
    MECHANISM_CATEGORIES,
    check_geo_degrees_of_freedom,
    compute_cell_count_features,
    compute_kde_feature_matrix,
    compute_kde_intensity_km2,
    generate_fake_poi_catalog,
    get_mechanism_categories,
    load_poi_catalog,
    select_bandwidth_nested_cv,
)
from sensingbee.models import (
    HistGBSpatialInterpolator,
    IDWInterpolator,
    OrdinaryKrigingInterpolator,
    RegressionKrigingInterpolator,
    RFSIInterpolator,
    SpatialEstimator,
    SpatialModel,
    create_model,
)
from sensingbee.pipeline import run_experiment
from sensingbee.placement import recommend_new_sensors
from sensingbee.schemas import (
    CVStrategy,
    DatasetSummary,
    DatasetUploadRequest,
    ExperimentResult,
    ExperimentSpec,
    FakeMapMethod,
    FeatureImportanceItem,
    GeoAblationRow,
    GeoFeatureMode,
    GridCellPrediction,
    KDEKernel,
    ModelMetrics,
    ModelName,
    SensorObservationPoint,
    SensorRecommendation,
    SparsityPoint,
)
from sensingbee.uncertainty import AreaOfApplicability, SplitConformalCalibrator

__version__ = "2.0.0a1"

__all__ = [
    "__version__",
    # Dataset & ingestion
    "SensorDataset",
    "detect_outliers_mask",
    "load_newcastle_demo_dataset",
    # Geo utilities
    "URBAN_FEATURE_COLUMNS",
    "ensure_metric_crs",
    "build_metric_grid",
    "extract_urban_features",
    # Geohunter KDE & Spatial Placebo
    "MECHANISM_CATEGORIES",
    "DEFAULT_POI_CATEGORIES",
    "ALL_SUPPORTED_CATEGORIES",
    "get_mechanism_categories",
    "load_poi_catalog",
    "compute_kde_intensity_km2",
    "compute_kde_feature_matrix",
    "compute_cell_count_features",
    "generate_fake_poi_catalog",
    "check_geo_degrees_of_freedom",
    "select_bandwidth_nested_cv",
    # Features
    "SpatialNeighborTransformer",
    # Models
    "SpatialModel",
    "SpatialEstimator",
    "IDWInterpolator",
    "OrdinaryKrigingInterpolator",
    "RFSIInterpolator",
    "HistGBSpatialInterpolator",
    "RegressionKrigingInterpolator",
    "create_model",
    # Uncertainty & AoA
    "SplitConformalCalibrator",
    "AreaOfApplicability",
    # Evaluation
    "iter_spatial_splits",
    "compute_morans_i",
    "evaluate_model_cv",
    "evaluate_geo_ablation",
    "run_sparsity_stress_test",
    # Placement
    "recommend_new_sensors",
    # Pipeline
    "run_experiment",
    # Schemas
    "CVStrategy",
    "DatasetSummary",
    "DatasetUploadRequest",
    "ExperimentResult",
    "ExperimentSpec",
    "FakeMapMethod",
    "FeatureImportanceItem",
    "GeoAblationRow",
    "GeoFeatureMode",
    "GridCellPrediction",
    "KDEKernel",
    "ModelMetrics",
    "ModelName",
    "SensorObservationPoint",
    "SensorRecommendation",
    "SparsityPoint",
]
