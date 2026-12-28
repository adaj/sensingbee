"""FastAPI application and CLI server entry point for SensingBee v2."""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import os
import re
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pyproj.exceptions import CRSError
from shapely.errors import GEOSException

from sensingbee.api.store import ExperimentStore
from sensingbee.schemas import (
    DatasetSummary,
    DatasetUploadRequest,
    ExperimentResult,
    ExperimentSpec,
)

logger = logging.getLogger(__name__)

API_VERSION = "2.0.0a1"
MAX_UPLOAD_CHARS = 15_000_000
STATIC_DIR = Path(__file__).resolve().parent.parent / "ui" / "static"

_UPLOAD_CLIENT_ERRORS: tuple[type[BaseException], ...] = (
    ValueError,
    KeyError,
    UnicodeDecodeError,
    json.JSONDecodeError,
    pd.errors.ParserError,
    pd.errors.EmptyDataError,
    GEOSException,
    CRSError,
)

store = ExperimentStore()

app = FastAPI(
    title="SensingBee",
    version=API_VERSION,
    description=(
        "Uncertainty-aware spatial interpolation of urban sensor networks "
        "with machine learning and geostatistics."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _make_dataset_id(name: str) -> str:
    """Generate a URL-safe unique dataset_id from a user-supplied dataset name."""
    slug = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    slug = slug[:36] or "dataset"
    return f"{slug}-{uuid.uuid4().hex[:8]}"


def _load_dataset_from_upload(payload: DatasetUploadRequest) -> Any:
    """Invoke SensorDataset.from_upload handling both (req, dataset_id) and kwargs signatures."""
    from sensingbee.dataset import SensorDataset

    from_upload = SensorDataset.from_upload
    sig = inspect.signature(from_upload)
    params = list(sig.parameters.values())
    param_names = [p.name for p in params]
    dataset_id = _make_dataset_id(payload.name)

    # Signature: from_upload(req: DatasetUploadRequest, dataset_id: str)
    if (
        len(params) >= 2
        and param_names[0] not in {"samples_csv", "name", "sensors_csv", "sensors_geojson"}
        and "dataset_id" in param_names
    ):
        return from_upload(payload, dataset_id=dataset_id)

    # Signature: from_upload(req: DatasetUploadRequest)
    if len(params) == 1 and param_names[0] not in {
        "samples_csv",
        "name",
        "sensors_csv",
        "sensors_geojson",
    }:
        return from_upload(payload)

    # Otherwise pass matching keyword arguments from DatasetUploadRequest
    raw_kwargs = payload.model_dump()
    raw_kwargs["dataset_id"] = dataset_id
    accepted = {
        p.name
        for p in params
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    }
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
    if has_var_kw:
        return from_upload(**raw_kwargs)
    filtered_kwargs = {k: v for k, v in raw_kwargs.items() if k in accepted}
    if filtered_kwargs:
        return from_upload(**filtered_kwargs)
    return from_upload(payload)


def _experiment_to_geojson(result: ExperimentResult) -> dict[str, Any]:
    """Convert an ExperimentResult into an RFC 7946 GeoJSON FeatureCollection."""
    features: list[dict[str, Any]] = []
    kde_layers = result.grid_kde_layers or {}

    for idx, cell in enumerate(result.grid_predictions):
        props: dict[str, Any] = {
            "feature_type": "grid_cell",
            "cell_id": int(cell.cell_id),
            "prediction": float(cell.prediction),
            "lower": float(cell.lower),
            "upper": float(cell.upper),
            "interval_width": float(cell.interval_width),
            "within_aoa": bool(cell.within_aoa),
            "di_score": float(cell.di_score),
            "nearest_sensor_m": float(cell.nearest_sensor_m),
        }
        for layer_name, values in kde_layers.items():
            if idx < len(values):
                prop_key = (
                    layer_name
                    if (layer_name.startswith("kde_") and layer_name.endswith("_km2"))
                    else f"kde_{layer_name}_km2"
                )
                props[prop_key] = float(values[idx])

        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [float(cell.lon), float(cell.lat)],
                },
                "properties": props,
            }
        )

    for sensor in result.sensors:
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [float(sensor.lon), float(sensor.lat)],
                },
                "properties": {
                    "feature_type": "sensor",
                    "sensor_name": sensor.sensor_name,
                    "observed": float(sensor.observed),
                    "oof_prediction": (
                        float(sensor.oof_prediction)
                        if sensor.oof_prediction is not None
                        else None
                    ),
                    "residual": (
                        float(sensor.residual) if sensor.residual is not None else None
                    ),
                },
            }
        )

    for rec in result.recommended_sensors:
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [float(rec.lon), float(rec.lat)],
                },
                "properties": {
                    "feature_type": "recommended_sensor",
                    "rank": int(rec.rank),
                    "uncertainty_width": float(rec.uncertainty_width),
                    "nearest_sensor_m": float(rec.nearest_sensor_m),
                    "score": float(rec.score),
                    "outside_aoa": bool(rec.outside_aoa),
                },
            }
        )

    return {
        "type": "FeatureCollection",
        "metadata": {
            "experiment_id": result.experiment_id,
            "dataset_id": result.spec.dataset_id,
            "target_variable": result.spec.target_variable,
            "timestamp_used": result.timestamp_used,
            "best_model": result.best_model,
            "cv_strategy": result.spec.cv_strategy,
            "confidence_level": result.spec.confidence_level,
            "aoa_coverage_fraction": result.aoa_coverage_fraction,
            "aoa_threshold": result.aoa_threshold,
            "selected_bandwidth_m": result.selected_bandwidth_m,
            "geo_feature_mode": result.spec.geo_feature_mode,
            "geo_categories_used": list(result.geo_categories_used),
        },
        "features": features,
    }


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    """Serve the interactive SensingBee web application."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(
            status_code=404,
            detail="SensingBee UI assets not found.",
        )
    return FileResponse(index_path, media_type="text/html")


@app.get("/api/health")
async def health_check() -> dict[str, str]:
    """Non-blocking health probe returning application status and version."""
    return {"status": "ok", "version": API_VERSION}


@app.get("/api/datasets", response_model=list[DatasetSummary])
def list_datasets() -> list[DatasetSummary]:
    """List all currently loaded datasets (auto-initializing the Newcastle demo)."""
    return store.list_datasets()


@app.get("/api/datasets/{dataset_id}", response_model=DatasetSummary)
def get_dataset(dataset_id: str) -> DatasetSummary:
    """Fetch diagnostic summary for a specific dataset."""
    summary = store.get_dataset_summary(dataset_id)
    if summary is None:
        raise HTTPException(
            status_code=404,
            detail=f"Dataset '{dataset_id}' not found.",
        )
    return summary


@app.post("/api/datasets/demo/newcastle", response_model=DatasetSummary)
def load_newcastle_demo() -> DatasetSummary:
    """Load or reset the built-in realistic Newcastle Urban Observatory demo dataset."""
    try:
        return store.reset_newcastle_demo()
    except Exception as exc:
        logger.exception("Failed to load Newcastle demo dataset")
        raise HTTPException(
            status_code=500,
            detail="Failed to load Newcastle demo dataset.",
        ) from exc


@app.post("/api/datasets/upload", response_model=DatasetSummary)
def upload_dataset(payload: DatasetUploadRequest) -> DatasetSummary:
    """Parse and register a user-uploaded urban sensor dataset from JSON payloads."""
    if not payload.samples_csv or not payload.samples_csv.strip():
        raise HTTPException(
            status_code=400,
            detail="samples_csv must be a non-empty CSV string.",
        )
    if payload.sensors_csv is None and payload.sensors_geojson is None:
        raise HTTPException(
            status_code=400,
            detail="Either sensors_csv or sensors_geojson must be provided.",
        )

    total_csv_chars = len(payload.samples_csv) + len(payload.sensors_csv or "")
    if (
        len(payload.samples_csv) > MAX_UPLOAD_CHARS
        or (payload.sensors_csv is not None and len(payload.sensors_csv) > MAX_UPLOAD_CHARS)
        or total_csv_chars > MAX_UPLOAD_CHARS
    ):
        raise HTTPException(
            status_code=413,
            detail=(
                f"Uploaded CSV payload exceeds maximum allowed size of "
                f"{MAX_UPLOAD_CHARS:,} characters."
            ),
        )

    try:
        dataset = _load_dataset_from_upload(payload)
        return store.add_dataset(dataset)
    except HTTPException:
        raise
    except _UPLOAD_CLIENT_ERRORS as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid dataset upload: {exc}",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected internal error while processing dataset upload '%s'", payload.name)
        raise HTTPException(
            status_code=500,
            detail="Internal server error while processing uploaded dataset.",
        ) from exc


@app.post("/api/experiments/run", response_model=ExperimentResult)
def run_experiment_endpoint(spec: ExperimentSpec) -> ExperimentResult:
    """Execute a spatial interpolation experiment and cache its full result."""
    dataset = store.get_dataset(spec.dataset_id)
    if dataset is None:
        raise HTTPException(
            status_code=404,
            detail=f"Dataset '{spec.dataset_id}' not found.",
        )

    summary = store.get_dataset_summary(spec.dataset_id)
    if summary is not None and summary.variables and spec.target_variable not in summary.variables:
        available = ", ".join(summary.variables)
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unknown target_variable '{spec.target_variable}'. "
                f"Available variables: {available}"
            ),
        )

    try:
        from sensingbee.pipeline import run_experiment

        result = run_experiment(dataset, spec)
    except HTTPException:
        raise
    except (ValueError, KeyError, LookupError) as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception(
            "Unexpected internal error running experiment for dataset '%s'",
            spec.dataset_id,
        )
        raise HTTPException(
            status_code=500,
            detail="Internal server error during experiment execution.",
        ) from exc

    return store.save_experiment(result)


@app.get("/api/experiments/{experiment_id}", response_model=ExperimentResult)
def get_experiment(experiment_id: str) -> ExperimentResult:
    """Retrieve a previously executed experiment result by its ID."""
    result = store.get_experiment(experiment_id)
    if result is None:
        raise HTTPException(
            status_code=404,
            detail=f"Experiment '{experiment_id}' not found.",
        )
    return result


@app.get("/api/experiments/{experiment_id}/geojson")
def get_experiment_geojson(experiment_id: str) -> dict[str, Any]:
    """Export interpolated grid cells, sensor residuals, and recommended sensors as GeoJSON."""
    result = store.get_experiment(experiment_id)
    if result is None:
        raise HTTPException(
            status_code=404,
            detail=f"Experiment '{experiment_id}' not found.",
        )
    return _experiment_to_geojson(result)


def run_server(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Launch the SensingBee FastAPI server via uvicorn (entry point for `sensingbee-ui`)."""
    import uvicorn

    resolved_host = os.environ.get("SENSINGBEE_HOST", host)
    resolved_port = int(os.environ.get("SENSINGBEE_PORT", str(port)))
    uvicorn.run(app, host=resolved_host, port=resolved_port, log_level="info")


def _main() -> None:
    parser = argparse.ArgumentParser(description="Run the SensingBee v2 web UI server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    args = parser.parse_args()
    run_server(host=args.host, port=args.port)


if __name__ == "__main__":
    _main()
