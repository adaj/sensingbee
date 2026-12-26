"""End-to-end REST API and static UI verification tests for SensingBee v2."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from sensingbee.api.app import STATIC_DIR, app
from sensingbee.schemas import DatasetSummary, ExperimentResult


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload == {"status": "ok", "version": "2.0.0a1"}


def test_datasets_list_get_and_demo_reset(client: TestClient) -> None:
    # GET /api/datasets auto-initializes newcastle-demo
    resp_list = client.get("/api/datasets")
    assert resp_list.status_code == 200
    datasets = [DatasetSummary.model_validate(d) for d in resp_list.json()]
    assert any(d.dataset_id == "newcastle-demo" for d in datasets)

    # GET /api/datasets/newcastle-demo
    resp_demo = client.get("/api/datasets/newcastle-demo")
    assert resp_demo.status_code == 200
    summary = DatasetSummary.model_validate(resp_demo.json())
    assert summary.dataset_id == "newcastle-demo"
    assert summary.n_sensors == 38
    assert summary.crs_metric == "EPSG:32630"
    assert "NO2" in summary.variables

    # GET /api/datasets/nonexistent -> 404
    resp_404 = client.get("/api/datasets/nonexistent-dataset-xyz")
    assert resp_404.status_code == 404

    # POST /api/datasets/demo/newcastle -> 200
    resp_reset = client.post("/api/datasets/demo/newcastle")
    assert resp_reset.status_code == 200
    reset_summary = DatasetSummary.model_validate(resp_reset.json())
    assert reset_summary.dataset_id == "newcastle-demo"
    assert reset_summary.n_sensors == 38


def test_dataset_upload_valid_and_malformed(client: TestClient) -> None:
    valid_payload = {
        "name": "API Upload Test Network",
        "samples_csv": (
            "Variable,Sensor Name,Timestamp,Value\n"
            "NO2,U1,2024-06-01T12:00:00,22.0\n"
            "NO2,U2,2024-06-01T12:00:00,28.5\n"
            "NO2,U3,2024-06-01T12:00:00,31.0\n"
            "NO2,U4,2024-06-01T12:00:00,19.4\n"
            "NO2,U5,2024-06-01T12:00:00,25.2\n"
        ),
        "sensors_csv": (
            "Sensor Name,lon,lat\n"
            "U1,-1.630,54.972\n"
            "U2,-1.615,54.978\n"
            "U3,-1.600,54.975\n"
            "U4,-1.620,54.988\n"
            "U5,-1.605,54.985\n"
        ),
    }
    resp = client.post("/api/datasets/upload", json=valid_payload)
    assert resp.status_code == 200, resp.text
    uploaded = DatasetSummary.model_validate(resp.json())
    assert uploaded.name == "API Upload Test Network"
    assert uploaded.n_sensors == 5
    assert uploaded.n_samples == 5

    # Newly uploaded dataset must be retrievable by its assigned ID
    resp_get = client.get(f"/api/datasets/{uploaded.dataset_id}")
    assert resp_get.status_code == 200
    assert resp_get.json()["dataset_id"] == uploaded.dataset_id

    # Malformed CSV (missing required columns) -> 400
    bad_csv_payload = {
        "name": "Malformed CSV",
        "samples_csv": "col_a,col_b\n1,2\n",
        "sensors_csv": valid_payload["sensors_csv"],
    }
    resp_bad_csv = client.post("/api/datasets/upload", json=bad_csv_payload)
    assert resp_bad_csv.status_code == 400

    # Empty samples_csv -> 400
    resp_empty = client.post(
        "/api/datasets/upload",
        json={
            "name": "Empty CSV",
            "samples_csv": "   ",
            "sensors_csv": valid_payload["sensors_csv"],
        },
    )
    assert resp_empty.status_code == 400

    # Missing both sensors_csv and sensors_geojson -> 400
    resp_no_sensors = client.post(
        "/api/datasets/upload",
        json={
            "name": "No Sensors",
            "samples_csv": valid_payload["samples_csv"],
        },
    )
    assert resp_no_sensors.status_code == 400


def test_experiments_run_loso_sparsity_geojson_and_errors(client: TestClient) -> None:
    # Full LOSO run with sparsity stress test enabled
    spec_payload = {
        "dataset_id": "newcastle-demo",
        "target_variable": "NO2",
        "models": ["idw", "ordinary_kriging", "rfsi", "regression_kriging"],
        "cv_strategy": "loso",
        "n_splits": 5,
        "grid_resolution_m": 1000.0,
        "confidence_level": 0.90,
        "suggest_new_sensors": 4,
        "run_sparsity_stress_test": True,
        "sparsity_fractions": [1.0, 0.5],
        "remove_outliers": True,
        "random_state": 42,
    }
    resp_run = client.post("/api/experiments/run", json=spec_payload)
    assert resp_run.status_code == 200, resp_run.text
    result = ExperimentResult.model_validate(resp_run.json())

    assert result.experiment_id.startswith("exp-")
    assert result.best_model in spec_payload["models"]
    assert len(result.metrics) == 4
    assert len(result.leakage_comparison) == 4
    assert len(result.sparsity_curve) == 4 * 2  # 4 models x 2 sparsity fractions
    assert len(result.grid_predictions) > 0
    assert len(result.sensors) >= 35
    assert len(result.recommended_sensors) > 0
    assert 0.0 <= result.aoa_coverage_fraction <= 1.0

    # GET /api/experiments/{id}
    resp_get = client.get(f"/api/experiments/{result.experiment_id}")
    assert resp_get.status_code == 200
    fetched = ExperimentResult.model_validate(resp_get.json())
    assert fetched.experiment_id == result.experiment_id
    assert fetched.best_model == result.best_model

    # GET /api/experiments/nonexistent -> 404
    resp_missing = client.get("/api/experiments/exp-doesnotexist")
    assert resp_missing.status_code == 404

    # GET /api/experiments/{id}/geojson
    resp_geo = client.get(f"/api/experiments/{result.experiment_id}/geojson")
    assert resp_geo.status_code == 200
    fc = resp_geo.json()
    assert fc["type"] == "FeatureCollection"
    assert fc["metadata"]["experiment_id"] == result.experiment_id
    assert isinstance(fc["features"], list) and len(fc["features"]) > 0

    feature_types = {f["properties"]["feature_type"] for f in fc["features"]}
    assert {"grid_cell", "sensor", "recommended_sensor"}.issubset(feature_types)

    for feat in fc["features"]:
        assert feat["type"] == "Feature"
        assert feat["geometry"]["type"] == "Point"
        lon, lat = feat["geometry"]["coordinates"]
        assert -180.0 <= lon <= 180.0
        assert -90.0 <= lat <= 90.0

    # GET /api/experiments/nonexistent/geojson -> 404
    assert client.get("/api/experiments/exp-doesnotexist/geojson").status_code == 404

    # POST /api/experiments/run with unknown dataset -> 404
    resp_unknown_ds = client.post(
        "/api/experiments/run",
        json={**spec_payload, "dataset_id": "unknown-dataset-999"},
    )
    assert resp_unknown_ds.status_code == 404

    # POST /api/experiments/run with invalid variable -> 400
    resp_bad_var = client.post(
        "/api/experiments/run",
        json={**spec_payload, "target_variable": "CO2_DOES_NOT_EXIST"},
    )
    assert resp_bad_var.status_code == 400

    # POST /api/experiments/run with invalid timestamp -> 400
    resp_bad_ts = client.post(
        "/api/experiments/run",
        json={**spec_payload, "timestamp": "1999-01-01T00:00:00"},
    )
    assert resp_bad_ts.status_code == 400


def test_experiments_run_geohunter_kde_ablation_and_geojson_export(
    client: TestClient,
) -> None:
    """POST /api/experiments/run and /geojson expose Geohunter KDE layers and geo ablation."""
    spec_payload = {
        "dataset_id": "newcastle-demo",
        "target_variable": "NO2",
        "models": ["rfsi", "regression_kriging"],
        "cv_strategy": "spatial_block",
        "n_splits": 5,
        "geo_feature_mode": "kde",
        "kde_kernel": "gaussian",
        "kde_bandwidths_m": [100.0, 300.0, 1000.0],
        "tune_bandwidth_nested": True,
        "run_geo_ablation": True,
        "fake_map_method": "rotate_shift",
        "n_fake_map_replicates": 2,
        "grid_resolution_m": 1000.0,
        "suggest_new_sensors": 3,
        "remove_outliers": True,
        "random_state": 42,
    }
    resp = client.post("/api/experiments/run", json=spec_payload)
    assert resp.status_code == 200, resp.text
    raw = resp.json()
    result = ExperimentResult.model_validate(raw)

    assert result.selected_bandwidth_m in spec_payload["kde_bandwidths_m"]
    assert len(result.geo_categories_used) > 0
    assert result.kde_layer_names == result.geo_categories_used
    assert list(result.grid_kde_layers.keys()) == result.kde_layer_names
    for cat, vals in result.grid_kde_layers.items():
        assert len(vals) == len(result.grid_predictions), f"Mismatch in grid_kde_layers[{cat}]"

    ablation_modes = {row.geo_mode for row in result.geo_ablation}
    assert ablation_modes == {"none", "cell_count", "kde", "fake_map_control"}

    # Verify GeoJSON export includes kde_<cat>_km2 on grid_cell features & geo metadata
    resp_geo = client.get(f"/api/experiments/{result.experiment_id}/geojson")
    assert resp_geo.status_code == 200
    fc = resp_geo.json()
    meta = fc["metadata"]
    assert meta["selected_bandwidth_m"] == result.selected_bandwidth_m
    assert meta["geo_feature_mode"] == "kde"
    assert meta["geo_categories_used"] == result.geo_categories_used

    grid_features = [
        f for f in fc["features"] if f["properties"].get("feature_type") == "grid_cell"
    ]
    assert len(grid_features) == len(result.grid_predictions)
    expected_kde_keys = {f"kde_{cat}_km2" for cat in result.geo_categories_used}
    for feat in grid_features[:10]:
        props = feat["properties"]
        assert expected_kde_keys.issubset(props.keys())
        for k in expected_kde_keys:
            assert isinstance(props[k], (int, float)) and props[k] >= 0.0


def test_ui_static_assets_serving(client: TestClient) -> None:
    resp_index = client.get("/")
    assert resp_index.status_code == 200
    assert "text/html" in resp_index.headers.get("content-type", "")
    html = resp_index.text
    assert "SensingBee" in html
    assert "/static/app.js" in html

    # Verify Geohunter KDE controls and Geo Ablation tab elements exist in index.html
    for expected_token in (
        'id="cfg-geo-mode"',
        'id="cfg-kde-kernel"',
        'id="cfg-kde-bandwidths"',
        'id="cfg-tune-nested"',
        'id="cfg-geo-ablation"',
        'data-layer="kde"',
        'id="kde-layer-select"',
        'data-tab="geo-ablation"',
        'id="pane-geo-ablation"',
        'id="geo-ablation-container"',
    ):
        assert expected_token in html, f"Missing UI element {expected_token} in index.html"

    expected_assets = [
        "/static/app.js",
        "/static/map.js",
        "/static/charts.js",
        "/static/api.js",
        "/static/styles.css",
    ]
    for path in expected_assets:
        resp = client.get(path)
        assert resp.status_code == 200, f"Failed to serve static asset {path}"
        assert len(resp.text.strip()) > 0, f"Empty static asset {path}"


def test_ui_javascript_files_pass_node_syntax_check() -> None:
    """Every JS asset in src/sensingbee/ui/static/ parses cleanly with `node --check`."""
    node_bin = shutil.which("node")
    assert node_bin is not None, "node executable not found on PATH"

    js_files = sorted(Path(STATIC_DIR).glob("*.js"))
    assert len(js_files) >= 4, f"Expected UI JS files in {STATIC_DIR}, found {js_files}"

    for js_file in js_files:
        proc = subprocess.run(
            [node_bin, "--check", str(js_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, (
            f"Syntax error in {js_file.name}:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
        )
