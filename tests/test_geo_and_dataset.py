"""Tests for geospatial projections, metric grids, urban features, and dataset loaders."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pytest
from pyproj import CRS
from shapely.geometry import Point, Polygon

from sensingbee.dataset import (
    SensorDataset,
    detect_outliers_mask,
    load_newcastle_demo_dataset,
)
from sensingbee.geo import (
    URBAN_FEATURE_COLUMNS,
    build_metric_grid,
    ensure_metric_crs,
    extract_urban_features,
)
from sensingbee.schemas import DatasetUploadRequest


def test_ensure_metric_crs_newcastle_utm_and_meters() -> None:
    """Newcastle WGS84 coordinates project to metric UTM (EPSG:32630) with distances in meters."""
    # Two Newcastle landmarks roughly ~1.1 km apart (Centre & Quayside)
    pts = gpd.GeoDataFrame(
        {"name": ["centre", "quayside"]},
        geometry=[Point(-1.6178, 54.9783), Point(-1.6080, 54.9690)],
        crs="EPSG:4326",
    )

    projected, crs_str = ensure_metric_crs(pts)
    crs_obj = CRS.from_user_input(crs_str)

    assert crs_obj.is_projected, f"Expected projected CRS, got {crs_str}"
    assert crs_str == "EPSG:32630"
    assert crs_obj.axis_info[0].unit_name.lower() in {"metre", "meter"}

    # Metric Euclidean distance must be ~1200 m (definitely not ~0.013 degrees)
    p0 = projected.geometry.iloc[0]
    p1 = projected.geometry.iloc[1]
    dist_m = float(np.hypot(p1.x - p0.x, p1.y - p0.y))
    assert 900.0 < dist_m < 1600.0

    # Passing an already projected GeoDataFrame preserves its metric CRS
    projected_again, crs_again = ensure_metric_crs(projected)
    assert crs_again == crs_str
    assert np.allclose(projected_again.geometry.x, projected.geometry.x)
    assert np.allclose(projected_again.geometry.y, projected.geometry.y)


def test_ensure_metric_crs_southern_hemisphere_and_missing_crs() -> None:
    """Auto UTM works in Southern Hemisphere and defaults missing CRS to EPSG:4326."""
    pts = gpd.GeoDataFrame(
        {"name": ["sp1", "sp2"]},
        geometry=[Point(-46.6333, -23.5505), Point(-46.6233, -23.5505)],
    )  # Deliberately crs=None
    projected, crs_str = ensure_metric_crs(pts)
    crs_obj = CRS.from_user_input(crs_str)

    assert crs_obj.is_projected
    assert crs_str == "EPSG:32723"
    dist_m = float(
        np.hypot(
            projected.geometry.iloc[1].x - projected.geometry.iloc[0].x,
            projected.geometry.iloc[1].y - projected.geometry.iloc[0].y,
        )
    )
    assert 900.0 < dist_m < 1200.0


def test_build_metric_grid_inside_polygon_and_finite() -> None:
    """Metric grid cells lie strictly inside the city polygon with finite metric & WGS84 coords."""
    ds = load_newcastle_demo_dataset()
    res_m = 500.0
    grid = build_metric_grid(ds.city, resolution_m=res_m)

    assert len(grid) > 20
    assert list(grid.columns) == ["cell_id", "x", "y", "lon", "lat", "geometry"]
    assert CRS.from_user_input(grid.crs).is_projected
    assert grid.attrs["crs_metric"] == ds.crs_metric

    for col in ("x", "y", "lon", "lat"):
        vals = grid[col].to_numpy(dtype=float)
        assert np.all(np.isfinite(vals)), f"Non-finite values in grid column {col}"

    # Verify WGS84 coordinates stay in Newcastle bounding range
    assert np.all((grid["lon"] > -1.75) & (grid["lon"] < -1.50))
    assert np.all((grid["lat"] > 54.90) & (grid["lat"] < 55.05))

    # Every cell centroid is covered by the metric city polygon
    city_poly = ds.city_metric.geometry.union_all()
    assert bool(grid.geometry.apply(city_poly.covers).all())

    # Nearest-neighbor spacing among metric grid cells must match resolution_m (500 m, not degrees)
    xs = grid["x"].to_numpy(dtype=float)
    ys = grid["y"].to_numpy(dtype=float)
    coords = np.column_stack([xs, ys])
    from scipy.spatial import cKDTree

    dists, _ = cKDTree(coords).query(coords, k=2)
    assert np.isclose(np.median(dists[:, 1]), res_m, atol=1e-6)

    with pytest.raises(ValueError, match="positive"):
        build_metric_grid(ds.city, resolution_m=0.0)


def test_extract_urban_features_alignment_and_offline() -> None:
    """Urban context extractor produces identical finite feature schemas for sensors and grid."""
    ds = load_newcastle_demo_dataset()
    grid = build_metric_grid(ds.city_metric, resolution_m=750.0)

    f_sensors = extract_urban_features(ds.sensors_metric, ds.city_metric, use_osm=False)
    f_grid = extract_urban_features(grid, ds.city_metric, use_osm=False)

    assert list(f_sensors.columns) == list(URBAN_FEATURE_COLUMNS)
    assert list(f_grid.columns) == list(URBAN_FEATURE_COLUMNS)
    assert len(f_sensors) == len(ds.sensors_metric)
    assert len(f_grid) == len(grid)
    assert np.all(np.isfinite(f_sensors.to_numpy(dtype=float)))
    assert np.all(np.isfinite(f_grid.to_numpy(dtype=float)))
    assert (f_sensors["dist_city_center_m"] >= 0.0).all()
    assert (f_grid["dist_city_boundary_m"] >= 0.0).all()


def test_load_newcastle_demo_dataset_deterministic_and_qa() -> None:
    """Newcastle demo loader is deterministic and exposes realistic QA diagnostics."""
    ds1 = load_newcastle_demo_dataset()
    ds2 = load_newcastle_demo_dataset()

    s1 = ds1.summarize()
    s2 = ds2.summarize()
    assert s1.model_dump() == s2.model_dump()
    assert ds1.samples.equals(ds2.samples)

    assert s1.dataset_id == "newcastle-demo"
    assert s1.n_sensors == 38
    assert s1.n_samples == 38 * 4 * 5
    assert set(s1.variables) == {"Humidity", "NO2", "PM2.5", "Temperature"}
    assert len(s1.timestamps) == 5
    assert CRS.from_user_input(s1.crs_metric).is_projected
    assert s1.crs_metric == "EPSG:32630"

    # Injected QA anomalies: 1 suspect-flagged glitch + at least 1 unflagged statistical outlier
    assert s1.suspect_readings_count == 1
    assert s1.outliers_detected >= 1
    assert s1.median_nearest_sensor_m > 0.0
    assert 100.0 < s1.median_nearest_sensor_m < 3000.0
    assert s1.max_nearest_sensor_m >= s1.median_nearest_sensor_m
    assert len(s1.warnings) >= 2

    # Filtering with remove_outliers=True excludes both anomalies on latest NO2 timestamp
    clean_df, aux_df = ds1.filter_samples("NO2", timestamp=None, remove_outliers=True)
    raw_df, _ = ds1.filter_samples("NO2", timestamp=None, remove_outliers=False)
    assert len(raw_df) == 38
    assert len(clean_df) <= 36
    assert "NCL_A167M_S_08" not in set(clean_df["Sensor Name"])
    assert "NCL_BYKER_15" not in set(clean_df["Sensor Name"])
    assert set(aux_df["Variable"].unique()) == {"Humidity", "PM2.5", "Temperature"}


def test_detect_outliers_mask_mad_and_iqr() -> None:
    """Outlier detector flags extreme spikes under both MAD and IQR methods."""
    values = np.array([20.0, 21.5, 19.8, 22.1, 20.4, 21.0, 20.7, 250.0])
    mad_mask = detect_outliers_mask(values, method="mad")
    iqr_mask = detect_outliers_mask(values, method="iqr")
    assert mad_mask[-1] and not np.any(mad_mask[:-1])
    assert iqr_mask[-1] and not np.any(iqr_mask[:-1])


def test_from_upload_valid_csv_auto_hull_and_resample() -> None:
    """SensorDataset.from_upload() supports valid CSVs with auto-generated city hull."""
    sensors_csv = (
        "Sensor Name,lon,lat\n"
        "S1,-1.620,54.975\n"
        "S2,-1.610,54.978\n"
        "S3,-1.605,54.970\n"
        "S4,-1.618,54.984\n"
        "S5,-1.598,54.980\n"
    )
    samples_csv = (
        "Variable,Sensor Name,Timestamp,Value,Flagged as Suspect Reading\n"
        "NO2,S1,2024-04-01T08:00:00,32.5,false\n"
        "NO2,S1,2024-04-01T14:00:00,34.5,false\n"
        "NO2,S2,2024-04-01T12:00:00,28.1,false\n"
        "NO2,S3,2024-04-01T12:00:00,25.0,false\n"
        "NO2,S4,2024-04-01T12:00:00,22.4,false\n"
        "NO2,S5,2024-04-01T12:00:00,190.0,true\n"
    )
    req = DatasetUploadRequest(
        name="Custom CSV Upload",
        samples_csv=samples_csv,
        sensors_csv=sensors_csv,
        resample_freq="D",
    )
    ds = SensorDataset.from_upload(req, dataset_id="upload-csv-1")
    summary = ds.summarize()

    assert summary.dataset_id == "upload-csv-1"
    assert summary.n_sensors == 5
    assert summary.n_samples == 5  # S1 resampled daily from 2 readings -> 1
    assert summary.suspect_readings_count == 1
    assert summary.median_nearest_sensor_m > 0.0
    assert CRS.from_user_input(summary.crs_metric).is_projected

    # Auto-buffered hull covers all sensors
    hull_poly = ds.city_metric.geometry.union_all()
    assert bool(ds.sensors_metric.geometry.apply(hull_poly.covers).all())


def test_from_upload_sensors_geojson_and_city_geojson() -> None:
    """SensorDataset.from_upload() accepts GeoJSON Point sensors and Polygon city boundary."""
    sensors_geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"Sensor Name": "G1"},
                "geometry": {"type": "Point", "coordinates": [-1.62, 54.975]},
            },
            {
                "type": "Feature",
                "properties": {"Sensor Name": "G2"},
                "geometry": {"type": "Point", "coordinates": [-1.60, 54.978]},
            },
            {
                "type": "Feature",
                "properties": {"Sensor Name": "G3"},
                "geometry": {"type": "Point", "coordinates": [-1.61, 54.990]},
            },
            {
                "type": "Feature",
                "properties": {"Sensor Name": "G4"},
                "geometry": {"type": "Point", "coordinates": [-1.59, 54.972]},
            },
        ],
    }
    city_poly = Polygon(
        [
            (-1.64, 54.96),
            (-1.57, 54.96),
            (-1.57, 55.00),
            (-1.64, 55.00),
            (-1.64, 54.96),
        ]
    )
    city_geojson = {
        "type": "Polygon",
        "coordinates": [list(city_poly.exterior.coords)],
    }
    samples_csv = (
        "Variable,Sensor Name,Timestamp,Value\n"
        "PM2.5,G1,2024-05-01T12:00:00,12.2\n"
        "PM2.5,G2,2024-05-01T12:00:00,14.8\n"
        "PM2.5,G3,2024-05-01T12:00:00,10.5\n"
        "PM2.5,G4,2024-05-01T12:00:00,15.1\n"
    )
    req = DatasetUploadRequest(
        name="GeoJSON Upload",
        samples_csv=samples_csv,
        sensors_geojson=sensors_geojson,
        city_geojson=city_geojson,
    )
    ds = SensorDataset.from_upload(req, dataset_id="upload-geo-1")
    summary = ds.summarize()
    assert summary.n_sensors == 4
    assert summary.variables == ["PM2.5"]
    assert summary.crs_metric == "EPSG:32630"


def test_from_upload_invalid_payloads_raise_value_error() -> None:
    """Invalid CSV columns, missing sensors, or unmatched sensor IDs raise ValueError."""
    valid_sensors_csv = "Sensor Name,lon,lat\nS1,-1.62,54.97\nS2,-1.61,54.98\n"

    # Missing required columns in samples_csv
    with pytest.raises(ValueError, match="missing required column"):
        SensorDataset.from_upload(
            DatasetUploadRequest(
                name="Bad Samples",
                samples_csv="Foo,Bar\n1,2\n",
                sensors_csv=valid_sensors_csv,
            ),
            dataset_id="bad-1",
        )

    # Missing both sensors_csv and sensors_geojson
    with pytest.raises(ValueError, match="sensors_csv"):
        SensorDataset.from_upload(
            DatasetUploadRequest(
                name="No Sensors",
                samples_csv="Variable,Sensor Name,Timestamp,Value\nNO2,S1,2024-01-01,10.0\n",
            ),
            dataset_id="bad-2",
        )

    # Mismatched sensor names (0 overlap between samples and sensors)
    with pytest.raises(ValueError, match="matched"):
        SensorDataset.from_upload(
            DatasetUploadRequest(
                name="No Match",
                samples_csv="Variable,Sensor Name,Timestamp,Value\nNO2,OTHER,2024-01-01,10.0\n",
                sensors_csv=valid_sensors_csv,
            ),
            dataset_id="bad-3",
        )

    # Malformed sensors_csv missing lon/lat
    with pytest.raises(ValueError, match="Sensors CSV"):
        SensorDataset.from_upload(
            DatasetUploadRequest(
                name="Bad Sensors",
                samples_csv="Variable,Sensor Name,Timestamp,Value\nNO2,S1,2024-01-01,10.0\n",
                sensors_csv="Sensor Name,foo,bar\nS1,1,2\n",
            ),
            dataset_id="bad-4",
        )

    # Unsupported city_geojson geometry type
    with pytest.raises(ValueError, match="Unsupported city_geojson"):
        SensorDataset.from_upload(
            DatasetUploadRequest(
                name="Bad City",
                samples_csv="Variable,Sensor Name,Timestamp,Value\nNO2,S1,2024-01-01,10.0\n",
                sensors_csv=valid_sensors_csv,
                city_geojson={"type": "Point", "coordinates": [-1.62, 54.97]},
            ),
            dataset_id="bad-5",
        )
