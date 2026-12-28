"""Urban sensor dataset ingestion, validation, QA diagnostics, and Newcastle benchmark."""

from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import shapely
from shapely.geometry import Polygon, shape

from sensingbee.geo import (
    build_buffered_city_polygon,
    ensure_metric_crs,
    extract_urban_features,
)
from sensingbee.schemas import (
    ALLOWED_RESAMPLE_FREQS,
    DatasetSummary,
    DatasetUploadRequest,
)

MAX_CSV_ROWS: int = 500_000


SAMPLE_COLUMNS: tuple[str, ...] = (
    "Variable",
    "Sensor Name",
    "Timestamp",
    "Value",
    "suspect",
)

# Realistic Newcastle upon Tyne urban boundary (54.94..55.02 N, -1.70..-1.54 W)
_NEWCASTLE_POLYGON_COORDS: list[tuple[float, float]] = [
    (-1.695, 54.968),
    (-1.682, 54.955),
    (-1.652, 54.950),
    (-1.622, 54.955),
    (-1.596, 54.956),
    (-1.568, 54.952),
    (-1.546, 54.960),
    (-1.544, 54.982),
    (-1.556, 55.002),
    (-1.582, 55.016),
    (-1.618, 55.018),
    (-1.654, 55.014),
    (-1.684, 55.002),
    (-1.696, 54.986),
    (-1.695, 54.968),
]


def _parse_bool_series(series: pd.Series) -> pd.Series:
    """Robustly coerce CSV boolean/flag values into a clean boolean Series."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    truthy = {"true", "1", "yes", "y", "t"}
    return (
        series.fillna(False)
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(truthy)
    )


def detect_outliers_mask(
    values: np.ndarray,
    method: str = "mad",
    mad_threshold: float = 3.5,
    iqr_multiplier: float = 2.5,
) -> np.ndarray:
    """Return a boolean mask marking robust statistical outliers.

    Uses modified Z-score via Median Absolute Deviation (MAD) by default with an
    IQR fallback when MAD is degenerate (near zero).
    """
    arr = np.asarray(values, dtype=float)
    mask = np.zeros(len(arr), dtype=bool)
    finite = np.isfinite(arr)
    mask[~finite] = True
    if int(np.sum(finite)) < 5:
        return mask

    valid = arr[finite]
    if method == "iqr":
        q1, q3 = np.percentile(valid, [25.0, 75.0])
        iqr = float(q3 - q1)
        if iqr > 1e-12:
            lo = q1 - iqr_multiplier * iqr
            hi = q3 + iqr_multiplier * iqr
            mask[finite] = (valid < lo) | (valid > hi)
        return mask

    med = float(np.median(valid))
    mad = float(np.median(np.abs(valid - med)))
    if mad > 1e-9:
        mod_z = 0.6745 * np.abs(valid - med) / mad
        mask[finite] = mod_z > mad_threshold
    else:
        q1, q3 = np.percentile(valid, [25.0, 75.0])
        iqr = float(q3 - q1)
        if iqr > 1e-12:
            lo = q1 - iqr_multiplier * iqr
            hi = q3 + iqr_multiplier * iqr
            mask[finite] = (valid < lo) | (valid > hi)
    return mask


def _find_column(columns: pd.Index, candidates: list[str]) -> str | None:
    """Find the first matching column name (exact first, then case-insensitive)."""
    col_list = list(columns)
    for cand in candidates:
        if cand in col_list:
            return cand
    lower_map = {str(c).strip().lower(): str(c) for c in col_list}
    for cand in candidates:
        key = cand.strip().lower()
        if key in lower_map:
            return lower_map[key]
    return None


def _normalize_samples_df(
    df: pd.DataFrame,
    resample_freq: str | None = None,
) -> pd.DataFrame:
    """Normalize raw observation dataframe into canonical SensingBee columns."""
    var_col = _find_column(df.columns, ["Variable", "variable", "pollutant", "metric"])
    sensor_col = _find_column(
        df.columns, ["Sensor Name", "sensor_name", "Sensor", "sensor", "station_id"]
    )
    ts_col = _find_column(df.columns, ["Timestamp", "timestamp", "datetime", "date", "time"])
    val_col = _find_column(df.columns, ["Value", "value", "reading", "measurement"])
    suspect_col = _find_column(
        df.columns,
        ["Flagged as Suspect Reading", "suspect", "is_suspect", "flagged"],
    )

    missing = [
        label
        for label, col in [
            ("Variable", var_col),
            ("Sensor Name", sensor_col),
            ("Timestamp", ts_col),
            ("Value", val_col),
        ]
        if col is None
    ]
    if missing:
        raise ValueError(
            f"Samples CSV is missing required column(s): {', '.join(missing)}. "
            f"Found columns: {list(df.columns)}"
        )

    if len(df) > MAX_CSV_ROWS:
        raise ValueError(
            f"Samples CSV contains {len(df):,} rows, exceeding maximum limit ({MAX_CSV_ROWS:,})."
        )
    if resample_freq is not None:
        freq_clean = str(resample_freq).strip()
        if freq_clean and freq_clean not in ALLOWED_RESAMPLE_FREQS:
            raise ValueError(
                f"Unsupported resample_freq {resample_freq!r}. Allowed: {sorted(ALLOWED_RESAMPLE_FREQS)}"
            )
        resample_freq = freq_clean or None

    # Drop missing Variable / Sensor Name BEFORE converting to str (prevents pandas 2.x literal 'nan')
    valid_str_mask = df[var_col].notna() & df[sensor_col].notna()
    df_valid = df.loc[valid_str_mask].copy()

    out = pd.DataFrame(
        {
            "Variable": df_valid[var_col].astype(str).str.strip(),
            "Sensor Name": df_valid[sensor_col].astype(str).str.strip(),
            "Timestamp": pd.to_datetime(df_valid[ts_col], errors="coerce"),
            "Value": pd.to_numeric(df_valid[val_col], errors="coerce"),
            "suspect": (
                _parse_bool_series(df_valid[suspect_col])
                if suspect_col is not None
                else pd.Series(False, index=df_valid.index, dtype=bool)
            ),
        }
    )

    # Strip timezone if tz-aware so ISO timestamps compare cleanly
    if isinstance(out["Timestamp"].dtype, pd.DatetimeTZDtype):
        out["Timestamp"] = out["Timestamp"].dt.tz_convert("UTC").dt.tz_localize(None)

    out = out.dropna(subset=["Variable", "Sensor Name", "Timestamp", "Value"]).copy()
    out = out[np.isfinite(out["Value"].to_numpy(dtype=float))].copy()
    out = out[
        (out["Variable"] != "")
        & (out["Sensor Name"] != "")
        & (out["Variable"].str.lower() != "nan")
        & (out["Sensor Name"].str.lower() != "nan")
    ].copy()

    if resample_freq:
        out = (
            out.set_index("Timestamp")
            .groupby(["Variable", "Sensor Name"], sort=False)
            .resample(resample_freq)
            .agg({"Value": "median", "suspect": "max"})
            .dropna(subset=["Value"])
            .reset_index()
        )
        out["suspect"] = out["suspect"].fillna(False).astype(bool)

    out = out[list(SAMPLE_COLUMNS)].sort_values(
        ["Timestamp", "Variable", "Sensor Name"]
    ).reset_index(drop=True)
    return out


def _validate_lon_lat(work: pd.DataFrame, source_label: str) -> pd.DataFrame:
    """Validate finite WGS84 longitude/latitude coordinates in range."""
    lons = work["lon"].to_numpy(dtype=float)
    lats = work["lat"].to_numpy(dtype=float)
    finite_mask = np.isfinite(lons) & np.isfinite(lats)
    if not np.all(finite_mask):
        raise ValueError(
            f"{source_label} contains non-finite (NaN/Inf) longitude or latitude values."
        )
    in_bounds = (lons >= -180.0) & (lons <= 180.0) & (lats >= -90.0) & (lats <= 90.0)
    if not np.all(in_bounds):
        raise ValueError(
            f"{source_label} contains out-of-range coordinates (require lon in [-180, 180], lat in [-90, 90])."
        )
    if len(work) == 0:
        raise ValueError(f"{source_label} contains no valid sensors.")
    return work


def _parse_sensors_from_csv(csv_text: str) -> gpd.GeoDataFrame:
    """Parse sensors CSV with flexible longitude/latitude column names."""
    df = pd.read_csv(io.StringIO(csv_text))
    if len(df) > MAX_CSV_ROWS:
        raise ValueError(
            f"Sensors CSV contains {len(df):,} rows, exceeding maximum limit ({MAX_CSV_ROWS:,})."
        )
    name_col = _find_column(
        df.columns, ["Sensor Name", "sensor_name", "name", "id", "station_id"]
    )
    lon_col = _find_column(
        df.columns,
        ["lon", "longitude", "Sensor Centroid Longitude", "lng", "x"],
    )
    lat_col = _find_column(
        df.columns,
        ["lat", "latitude", "Sensor Centroid Latitude", "y"],
    )
    if name_col is None or lon_col is None or lat_col is None:
        raise ValueError(
            "Sensors CSV must contain Sensor Name, lon/longitude (or Sensor Centroid Longitude), "
            f"and lat/latitude (or Sensor Centroid Latitude). Found: {list(df.columns)}"
        )

    df_valid = df.loc[df[name_col].notna()].copy()
    work = pd.DataFrame(
        {
            "Sensor Name": df_valid[name_col].astype(str).str.strip(),
            "lon": pd.to_numeric(df_valid[lon_col], errors="coerce"),
            "lat": pd.to_numeric(df_valid[lat_col], errors="coerce"),
        }
    )

    elev_col = _find_column(
        df_valid.columns, ["elevation_m", "Ground Height Above Sea Level", "elevation"]
    )
    if elev_col is not None:
        work["elevation_m"] = pd.to_numeric(df_valid[elev_col], errors="coerce")

    height_col = _find_column(
        df_valid.columns, ["sensor_height_m", "Sensor Height Above Ground"]
    )
    if height_col is not None:
        work["sensor_height_m"] = pd.to_numeric(df_valid[height_col], errors="coerce")

    broker_col = _find_column(df_valid.columns, ["broker", "Broker Name"])
    if broker_col is not None:
        work["broker"] = df_valid[broker_col].fillna("").astype(str)

    work = work[
        (work["Sensor Name"] != "") & (work["Sensor Name"].str.lower() != "nan")
    ].drop_duplicates(subset=["Sensor Name"], keep="first")
    work = _validate_lon_lat(work, "Sensors CSV")

    geom = shapely.points(work["lon"].to_numpy(dtype=float), work["lat"].to_numpy(dtype=float))
    gdf = gpd.GeoDataFrame(work, geometry=geom, crs="EPSG:4326")
    return gdf.set_index("Sensor Name")


def _parse_sensors_from_geojson(geojson_obj: dict[str, Any]) -> gpd.GeoDataFrame:
    """Parse sensors GeoJSON FeatureCollection into a WGS84 GeoDataFrame."""
    features = geojson_obj.get("features")
    if not isinstance(features, list) or len(features) == 0:
        raise ValueError("sensors_geojson must be a non-empty GeoJSON FeatureCollection.")

    gdf = gpd.GeoDataFrame.from_features(features, crs="EPSG:4326")
    gdf = gdf[~gdf.geometry.is_empty & gdf.geometry.notna()].copy()
    if len(gdf) == 0:
        raise ValueError("sensors_geojson contains no valid geometries.")

    non_point_types = set(gdf.geometry.geom_type.unique()) - {"Point"}
    if non_point_types:
        raise ValueError(
            f"sensors_geojson must contain only Point geometries, found: {sorted(non_point_types)}."
        )

    name_col = _find_column(
        gdf.columns, ["Sensor Name", "sensor_name", "name", "id", "station_id"]
    )
    if name_col is None:
        gdf["Sensor Name"] = [f"sensor_{i}" for i in range(len(gdf))]
    else:
        gdf = gdf.loc[gdf[name_col].notna()].copy()
        if name_col != "Sensor Name":
            gdf = gdf.rename(columns={name_col: "Sensor Name"})

    gdf["Sensor Name"] = gdf["Sensor Name"].astype(str).str.strip()
    gdf = gdf[
        (gdf["Sensor Name"] != "") & (gdf["Sensor Name"].str.lower() != "nan")
    ].drop_duplicates(subset=["Sensor Name"], keep="first")
    gdf["lon"] = gdf.geometry.x.astype(float)
    gdf["lat"] = gdf.geometry.y.astype(float)
    _validate_lon_lat(gdf, "sensors_geojson")

    keep_cols = ["Sensor Name", "lon", "lat", "geometry"]
    for opt_src, opt_dst in [
        ("elevation_m", "elevation_m"),
        ("Ground Height Above Sea Level", "elevation_m"),
        ("Sensor Height Above Ground", "sensor_height_m"),
        ("Broker Name", "broker"),
        ("broker", "broker"),
    ]:
        if opt_src in gdf.columns and opt_dst not in keep_cols:
            gdf[opt_dst] = gdf[opt_src]
            keep_cols.append(opt_dst)

    return gdf[keep_cols].set_index("Sensor Name")


def _parse_city_geojson(city_geojson: dict[str, Any]) -> gpd.GeoDataFrame:
    """Parse GeoJSON FeatureCollection, Feature, or Geometry into WGS84 GeoDataFrame."""
    gtype = city_geojson.get("type")
    if gtype == "FeatureCollection":
        features = city_geojson.get("features", [])
        if not features:
            raise ValueError("city_geojson FeatureCollection is empty.")
        gdf = gpd.GeoDataFrame.from_features(features, crs="EPSG:4326")
    elif gtype == "Feature":
        gdf = gpd.GeoDataFrame.from_features([city_geojson], crs="EPSG:4326")
    elif gtype in {"Polygon", "MultiPolygon"}:
        geom = shape(city_geojson)
        gdf = gpd.GeoDataFrame({"name": ["city"]}, geometry=[geom], crs="EPSG:4326")
    else:
        raise ValueError(f"Unsupported city_geojson type: {gtype!r}")

    gdf = gdf[~gdf.geometry.is_empty & gdf.geometry.notna()].copy()
    if len(gdf) == 0:
        raise ValueError("city_geojson contains no valid geometries.")
    bad_types = set(gdf.geometry.geom_type.unique()) - {"Polygon", "MultiPolygon"}
    if bad_types:
        raise ValueError(
            f"city_geojson must contain Polygon or MultiPolygon geometries, found: {sorted(bad_types)}."
        )
    gdf["geometry"] = shapely.make_valid(gdf.geometry.to_numpy())

    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    else:
        gdf = gdf.to_crs("EPSG:4326")
    return gdf


@dataclass
class SensorDataset:
    """Canonical urban sensor network dataset in both WGS84 and metric UTM CRS."""

    dataset_id: str
    name: str
    samples: pd.DataFrame
    sensors: gpd.GeoDataFrame
    city: gpd.GeoDataFrame
    sensors_metric: gpd.GeoDataFrame
    city_metric: gpd.GeoDataFrame
    crs_metric: str

    @classmethod
    def create(
        cls,
        dataset_id: str,
        name: str,
        samples: pd.DataFrame,
        sensors_wgs84: gpd.GeoDataFrame,
        city_wgs84: gpd.GeoDataFrame | None = None,
    ) -> SensorDataset:
        """Construct a validated, metric-projected :class:`SensorDataset`."""
        sensors = sensors_wgs84.copy()
        if sensors.crs is None:
            sensors = sensors.set_crs("EPSG:4326")
        else:
            sensors = sensors.to_crs("EPSG:4326")

        if sensors.index.name != "Sensor Name":
            if "Sensor Name" in sensors.columns:
                sensors = sensors.set_index("Sensor Name")
            else:
                sensors.index.name = "Sensor Name"

        # Strip and deduplicate sensor index names cleanly
        sensors = sensors[sensors.index.notna()].copy()
        sensors.index = sensors.index.astype(str).str.strip()
        sensors.index.name = "Sensor Name"
        sensors = sensors[
            (sensors.index != "")
            & (sensors.index.str.lower() != "nan")
            & (~sensors.index.duplicated(keep="first"))
        ].copy()

        sensors["lon"] = sensors.geometry.x.astype(float)
        sensors["lat"] = sensors.geometry.y.astype(float)
        _validate_lon_lat(sensors, "Sensor metadata")

        if city_wgs84 is None or len(city_wgs84) == 0:
            city = build_buffered_city_polygon(sensors)
        else:
            city = city_wgs84.copy()
            city = city.set_crs("EPSG:4326") if city.crs is None else city.to_crs("EPSG:4326")

        city_metric, crs_metric = ensure_metric_crs(city)
        sensors_metric = sensors.to_crs(crs_metric)
        sensors_metric["x"] = sensors_metric.geometry.x.astype(float)
        sensors_metric["y"] = sensors_metric.geometry.y.astype(float)

        # Restrict samples to sensors present in metadata
        valid_names = set(sensors.index.astype(str))
        clean_samples = samples.copy()
        clean_samples["Sensor Name"] = clean_samples["Sensor Name"].astype(str)
        clean_samples = clean_samples[clean_samples["Sensor Name"].isin(valid_names)].reset_index(
            drop=True
        )

        return cls(
            dataset_id=dataset_id,
            name=name,
            samples=clean_samples,
            sensors=sensors,
            city=city,
            sensors_metric=sensors_metric,
            city_metric=city_metric,
            crs_metric=crs_metric,
        )

    @classmethod
    def from_upload(
        cls,
        req: DatasetUploadRequest,
        dataset_id: str,
    ) -> SensorDataset:
        """Load a :class:`SensorDataset` from a validated :class:`DatasetUploadRequest`."""
        raw_samples = pd.read_csv(io.StringIO(req.samples_csv))
        samples = _normalize_samples_df(raw_samples, resample_freq=req.resample_freq)

        if req.sensors_geojson is not None:
            sensors = _parse_sensors_from_geojson(req.sensors_geojson)
        elif req.sensors_csv is not None:
            sensors = _parse_sensors_from_csv(req.sensors_csv)
        else:
            raise ValueError(
                "Upload must include either 'sensors_csv' or 'sensors_geojson'."
            )

        city = _parse_city_geojson(req.city_geojson) if req.city_geojson is not None else None
        dataset = cls.create(
            dataset_id=dataset_id,
            name=req.name,
            samples=samples,
            sensors_wgs84=sensors,
            city_wgs84=city,
        )
        if len(dataset.samples) == 0:
            raise ValueError(
                "No sample rows matched any Sensor Name in the uploaded sensor metadata."
            )
        return dataset

    @classmethod
    def from_newcastle_folder(
        cls,
        folder_path: str | Path,
        dataset_id: str = "newcastle-uo",
        name: str = "Newcastle Urban Observatory",
        resample_freq: str | None = None,
    ) -> SensorDataset:
        """Load a dataset from a Newcastle Urban Observatory directory.

        Supports both processed directories (``samples.csv``, ``sensors.geojson`` or
        ``sensors/`` shapefile, ``city.geojson``) and raw UO CSV dumps.
        """
        folder = Path(folder_path)
        if not folder.exists() or not folder.is_dir():
            raise FileNotFoundError(f"Dataset folder does not exist: {folder}")

        # 1. Load sensors
        sensors_geojson_path = folder / "sensors.geojson"
        sensors_dir_path = folder / "sensors"
        sensors_csv_path = folder / "sensors.csv"

        if sensors_geojson_path.exists():
            sensors = gpd.read_file(sensors_geojson_path)
            if sensors.crs is None:
                sensors = sensors.set_crs("EPSG:4326")
            else:
                sensors = sensors.to_crs("EPSG:4326")
            name_col = _find_column(sensors.columns, ["Sensor Name", "sensor_name", "name"])
            if name_col is None:
                raise ValueError("sensors.geojson missing Sensor Name column.")
            sensors = sensors.rename(columns={name_col: "Sensor Name"}).set_index("Sensor Name")
        elif sensors_dir_path.exists():
            sensors = gpd.read_file(sensors_dir_path)
            if sensors.crs is None:
                sensors = sensors.set_crs("EPSG:4326")
            else:
                sensors = sensors.to_crs("EPSG:4326")
            name_col = _find_column(
                sensors.columns, ["Sensor Name", "Sensor Nam", "sensor_name", "name"]
            )
            if name_col is None:
                raise ValueError("sensors shapefile missing Sensor Name column.")
            sensors = sensors.rename(columns={name_col: "Sensor Name"}).set_index("Sensor Name")
        elif sensors_csv_path.exists():
            sensors = _parse_sensors_from_csv(sensors_csv_path.read_text(encoding="utf-8"))
        else:
            raise FileNotFoundError(
                f"No sensors.geojson, sensors/, or sensors.csv found in {folder}"
            )

        # 2. Load samples
        samples_csv_path = folder / "samples.csv"
        if samples_csv_path.exists():
            raw_samples = pd.read_csv(samples_csv_path)
        else:
            csv_files = sorted(
                p for p in folder.glob("*.csv") if p.name.lower() != "sensors.csv"
            )
            if not csv_files:
                raise FileNotFoundError(f"No observation CSV files found in {folder}")
            frames = [pd.read_csv(p) for p in csv_files]
            raw_samples = pd.concat(frames, ignore_index=True)

        samples = _normalize_samples_df(raw_samples, resample_freq=resample_freq)

        # 3. Load optional city boundary
        city_path = folder / "city.geojson"
        city: gpd.GeoDataFrame | None = None
        if city_path.exists():
            city = gpd.read_file(city_path)
            city = city.set_crs("EPSG:4326") if city.crs is None else city.to_crs("EPSG:4326")

        return cls.create(
            dataset_id=dataset_id,
            name=name,
            samples=samples,
            sensors_wgs84=sensors,
            city_wgs84=city,
        )

    def summarize(self) -> DatasetSummary:
        """Compute spatial, temporal, and QA diagnostics for this dataset."""
        variables = sorted(self.samples["Variable"].unique().tolist())
        ts_unique = sorted(pd.to_datetime(self.samples["Timestamp"]).unique())
        timestamps = [pd.Timestamp(ts).isoformat() for ts in ts_unique]

        suspect_count = int(self.samples["suspect"].sum())

        # Count statistical outliers per (Variable, Timestamp) across non-suspect observations
        non_suspect = self.samples[~self.samples["suspect"]]
        outliers_count = 0
        for _, grp in non_suspect.groupby(["Variable", "Timestamp"], sort=False):
            outliers_count += int(detect_outliers_mask(grp["Value"].to_numpy(dtype=float)).sum())

        # Nearest-sensor spacing in meters
        n_sensors = len(self.sensors_metric)
        if n_sensors >= 2:
            coords = self.sensors_metric[["x", "y"]].to_numpy(dtype=float)
            tree = cKDTree(coords)
            dists, _ = tree.query(coords, k=2)
            nn_dists = dists[:, 1]
            median_nn = float(np.median(nn_dists))
            max_nn = float(np.max(nn_dists))
        else:
            median_nn = 0.0
            max_nn = 0.0

        min_lon, min_lat, max_lon, max_lat = self.city.total_bounds
        bbox = [float(min_lon), float(min_lat), float(max_lon), float(max_lat)]

        warnings: list[str] = []
        if suspect_count > 0:
            warnings.append(
                f"{suspect_count} reading(s) flagged as suspect; enable outlier filtering before modeling."
            )
        if outliers_count > 0:
            warnings.append(
                f"{outliers_count} statistical outlier(s) detected via robust MAD screening."
            )
        if max_nn > 2000.0:
            warnings.append(
                f"Large spatial coverage gap detected (max nearest-sensor spacing {max_nn:.0f} m)."
            )
        if n_sensors < 10:
            warnings.append(
                f"Low sensor count ({n_sensors}); spatial cross-validation and variogram estimates may have high variance."
            )

        return DatasetSummary(
            dataset_id=self.dataset_id,
            name=self.name,
            n_sensors=n_sensors,
            n_samples=len(self.samples),
            variables=variables,
            timestamps=timestamps,
            crs_source="EPSG:4326",
            crs_metric=self.crs_metric,
            bbox_wgs84=bbox,
            suspect_readings_count=suspect_count,
            outliers_detected=outliers_count,
            median_nearest_sensor_m=round(median_nn, 2),
            max_nearest_sensor_m=round(max_nn, 2),
            warnings=warnings,
        )

    def filter_samples(
        self,
        variable: str,
        timestamp: str | None = None,
        remove_outliers: bool = True,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Filter and clean sensor observations for modeling at a target timestamp.

        Parameters
        ----------
        variable:
            Target variable name to interpolate.
        timestamp:
            ISO timestamp string. If ``None``, selects the latest timestamp available
            for ``variable``.
        remove_outliers:
            When ``True``, excludes readings flagged as ``suspect`` and robust MAD
            outliers.

        Returns
        -------
        tuple[pd.DataFrame, pd.DataFrame]
            - ``target_df``: columns ``["Sensor Name", "Timestamp", "Value", "lon", "lat", "x", "y"]``
              with ``target_df.attrs["timestamp_used"]`` set to the matched ISO timestamp.
            - ``aux_df``: auxiliary cross-sensor observations at the same timestamp with
              columns ``["Variable", "Sensor Name", "Value", "x", "y"]``.
        """
        available_vars = sorted(self.samples["Variable"].unique().tolist())
        if variable not in available_vars:
            raise ValueError(
                f"Variable '{variable}' not found in dataset '{self.dataset_id}'. "
                f"Available variables: {available_vars}"
            )

        var_slice = self.samples[self.samples["Variable"] == variable].copy()
        var_timestamps = sorted(pd.to_datetime(var_slice["Timestamp"]).unique())
        if not var_timestamps:
            raise ValueError(f"No timestamps available for variable '{variable}'.")

        if timestamp is None:
            selected_ts = pd.Timestamp(var_timestamps[-1])
        else:
            parsed_ts = pd.Timestamp(timestamp)
            if parsed_ts.tzinfo is not None:
                parsed_ts = parsed_ts.tz_convert("UTC").tz_localize(None)
            matches = [pd.Timestamp(t) for t in var_timestamps if pd.Timestamp(t) == parsed_ts]
            if not matches:
                iso_choices = [pd.Timestamp(t).isoformat() for t in var_timestamps]
                raise ValueError(
                    f"Timestamp '{timestamp}' not available for variable '{variable}'. "
                    f"Available: {iso_choices}"
                )
            selected_ts = matches[0]

        ts_iso = selected_ts.isoformat()

        def _clean_slice(df_in: pd.DataFrame) -> pd.DataFrame:
            sub = df_in.copy()
            if remove_outliers:
                sub = sub[~sub["suspect"]].copy()
            if len(sub) == 0:
                return sub
            # Aggregate multiple readings per sensor at identical timestamp via median
            agg = (
                sub.groupby("Sensor Name", as_index=False)["Value"]
                .median()
                .sort_values("Sensor Name")
                .reset_index(drop=True)
            )
            if remove_outliers and len(agg) >= 5:
                out_mask = detect_outliers_mask(agg["Value"].to_numpy(dtype=float))
                agg = agg[~out_mask].reset_index(drop=True)
            return agg

        ts_all = self.samples[pd.to_datetime(self.samples["Timestamp"]) == selected_ts]
        target_clean = _clean_slice(ts_all[ts_all["Variable"] == variable])

        sensor_meta = self.sensors_metric[["lon", "lat", "x", "y"]].reset_index()
        target_df = target_clean.merge(sensor_meta, on="Sensor Name", how="inner")
        target_df["Timestamp"] = ts_iso
        target_df = target_df[
            ["Sensor Name", "Timestamp", "Value", "lon", "lat", "x", "y"]
        ].sort_values("Sensor Name").reset_index(drop=True)
        target_df.attrs["timestamp_used"] = ts_iso

        # Auxiliary cross-sensor variables at the exact same timestamp
        aux_frames: list[pd.DataFrame] = []
        for aux_var in available_vars:
            if aux_var == variable:
                continue
            aux_slice = ts_all[ts_all["Variable"] == aux_var]
            if len(aux_slice) == 0:
                continue
            aux_clean = _clean_slice(aux_slice)
            if len(aux_clean) == 0:
                continue
            aux_merged = aux_clean.merge(
                sensor_meta[["Sensor Name", "x", "y"]], on="Sensor Name", how="inner"
            )
            aux_merged["Variable"] = aux_var
            aux_frames.append(aux_merged[["Variable", "Sensor Name", "Value", "x", "y"]])

        if aux_frames:
            aux_df = pd.concat(aux_frames, ignore_index=True)
        else:
            aux_df = pd.DataFrame(columns=["Variable", "Sensor Name", "Value", "x", "y"])

        return target_df, aux_df


def load_newcastle_demo_dataset(
    dataset_id: str = "newcastle-demo",
) -> SensorDataset:
    """Build a deterministic, scientifically realistic Newcastle upon Tyne benchmark.

    Characteristics:
    - Real approximate Newcastle urban polygon (54.94..55.02 N, -1.70..-1.54 W)
    - 38 unevenly distributed urban and suburban sensors (dense core, sparse fringe)
    - 4 coupled environmental variables: ``NO2``, ``PM2.5``, ``Temperature``, ``Humidity``
    - 5 daily timestamps with synoptic weather shifts, traffic corridor hotspots,
      and Tyne river valley microclimate
    - 2 injected QA anomalies (1 suspect-flagged glitch + 1 unflagged statistical outlier)
    """
    city_poly = Polygon(_NEWCASTLE_POLYGON_COORDS)
    city_gdf = gpd.GeoDataFrame(
        {"name": ["Newcastle upon Tyne"]}, geometry=[city_poly], crs="EPSG:4326"
    )

    # 38 realistic unevenly distributed sensor coordinates inside Newcastle upon Tyne:
    # 16 dense city-center / Quayside / A167(M) / Jesmond sensors
    # 14 mid-ring urban residential sensors
    # 8 sparser outer-suburban sensors (creating genuine spatial coverage gaps & AoA boundaries)
    sensor_specs: list[tuple[str, float, float, float, str]] = [
        # Dense urban core (16)
        ("NCL_CENTRE_01", -1.6178, 54.9783, 52.0, "Newcastle Urban Observatory"),
        ("NCL_HAYMARKET_02", -1.6135, 54.9776, 56.0, "Newcastle Urban Observatory"),
        ("NCL_GRAINGER_03", -1.6162, 54.9728, 44.0, "Newcastle Urban Observatory"),
        ("NCL_QUAYSIDE_04", -1.6080, 54.9690, 12.0, "Newcastle Urban Observatory"),
        ("NCL_TYNEBRIDGE_05", -1.6062, 54.9682, 14.0, "Newcastle Urban Observatory"),
        ("NCL_CENTRALSTN_06", -1.6170, 54.9686, 36.0, "Newcastle Urban Observatory"),
        ("NCL_A167M_N_07", -1.6095, 54.9805, 58.0, "Newcastle Urban Observatory"),
        ("NCL_A167M_S_08", -1.6055, 54.9742, 42.0, "Newcastle Urban Observatory"),
        ("NCL_SHIELDFLD_09", -1.6002, 54.9770, 48.0, "Newcastle Urban Observatory"),
        ("NCL_JESMOND_10", -1.6048, 54.9862, 62.0, "Newcastle Urban Observatory"),
        ("NCL_W_JESMOND_11", -1.6148, 54.9890, 68.0, "Newcastle Urban Observatory"),
        ("NCL_SPITALTNG_12", -1.6245, 54.9818, 66.0, "Newcastle Urban Observatory"),
        ("NCL_STJAMES_13", -1.6220, 54.9756, 54.0, "Newcastle Urban Observatory"),
        ("NCL_OUSEBURN_14", -1.5920, 54.9722, 18.0, "Newcastle Urban Observatory"),
        ("NCL_BYKER_15", -1.5845, 54.9745, 34.0, "Newcastle Urban Observatory"),
        ("NCL_ELSWICK_16", -1.6345, 54.9708, 45.0, "Newcastle Urban Observatory"),
        # Mid-ring urban & inner suburbs (14)
        ("NCL_GOSFORTH_17", -1.6205, 54.9995, 74.0, "Newcastle Urban Observatory"),
        ("NCL_S_GOSFORTH_18", -1.6050, 54.9968, 64.0, "Newcastle Urban Observatory"),
        ("NCL_HEATON_19", -1.5825, 54.9848, 46.0, "Newcastle Urban Observatory"),
        ("NCL_HIGH_HEATON_20", -1.5840, 54.9945, 54.0, "Newcastle Urban Observatory"),
        ("NCL_FENHAM_21", -1.6460, 54.9825, 78.0, "Newcastle Urban Observatory"),
        ("NCL_BENWELL_22", -1.6485, 54.9685, 56.0, "Newcastle Urban Observatory"),
        ("NCL_WINGROVE_23", -1.6350, 54.9792, 70.0, "Newcastle Urban Observatory"),
        ("NCL_ARTHURSHILL_24", -1.6320, 54.9750, 60.0, "Newcastle Urban Observatory"),
        ("NCL_WALKER_W_25", -1.5715, 54.9695, 28.0, "Newcastle Urban Observatory"),
        ("NCL_WALKERGATE_26", -1.5680, 54.9815, 42.0, "Newcastle Urban Observatory"),
        ("NCL_COXLODGE_27", -1.6340, 55.0045, 82.0, "Newcastle Urban Observatory"),
        ("NCL_KENTON_28", -1.6520, 54.9960, 88.0, "Newcastle Urban Observatory"),
        ("NCL_SCOTSWOOD_29", -1.6620, 54.9615, 22.0, "Newcastle Urban Observatory"),
        ("NCL_STPETERS_30", -1.5865, 54.9648, 16.0, "Newcastle Urban Observatory"),
        # Sparse outer suburban ring (8)
        ("NCL_KINGSTONPK_31", -1.6540, 55.0105, 92.0, "DEFRA AURN"),
        ("NCL_FAWDON_32", -1.6280, 55.0125, 84.0, "DEFRA AURN"),
        ("NCL_DENTON_33", -1.6620, 54.9805, 86.0, "Newcastle Urban Observatory"),
        ("NCL_WEST_DENTON_34", -1.6640, 54.9900, 94.0, "Newcastle Urban Observatory"),
        ("NCL_WALKER_E_35", -1.5660, 54.9690, 24.0, "Newcastle Urban Observatory"),
        ("NCL_BENFIELD_36", -1.5720, 54.9910, 52.0, "Newcastle Urban Observatory"),
        ("NCL_LONG_BENTON_37", -1.5920, 55.0065, 66.0, "Newcastle Urban Observatory"),
        ("NCL_LEMINGTON_38", -1.6600, 54.9660, 26.0, "Newcastle Urban Observatory"),
    ]

    sensors_df = pd.DataFrame(
        sensor_specs,
        columns=["Sensor Name", "lon", "lat", "elevation_m", "broker"],
    )
    sensors_gdf = gpd.GeoDataFrame(
        sensors_df,
        geometry=shapely.points(
            sensors_df["lon"].to_numpy(dtype=float),
            sensors_df["lat"].to_numpy(dtype=float),
        ),
        crs="EPSG:4326",
    ).set_index("Sensor Name")

    city_metric, crs_metric = ensure_metric_crs(city_gdf)
    sensors_metric = sensors_gdf.to_crs(crs_metric)
    urban = extract_urban_features(sensors_metric, city_metric, use_osm=False)

    coords = np.column_stack(
        [
            sensors_metric.geometry.x.to_numpy(dtype=float),
            sensors_metric.geometry.y.to_numpy(dtype=float),
        ]
    )
    elev = sensors_gdf["elevation_m"].to_numpy(dtype=float)

    # Couple physical fields to the Newcastle metric POI KDE intensities (~300 m)
    from sensingbee.kde import compute_kde_feature_matrix, load_poi_catalog

    poi_catalog = load_poi_catalog(city_metric, margin_m=3500.0, use_osm=False)
    kde_300 = compute_kde_feature_matrix(
        coords,
        poi_catalog=poi_catalog,
        categories=[
            "primary_roads",
            "traffic_signals",
            "bus_stops",
            "commercial",
            "parks_green",
            "water_bodies",
        ],
        bandwidth_m=300.0,
        kernel="gaussian",
    )

    def _norm_pos(arr: np.ndarray) -> np.ndarray:
        p95 = float(np.percentile(arr, 95))
        return np.clip(arr / max(p95, 1e-6), 0.0, 1.4)

    kde_roads = _norm_pos(kde_300["kde_primary_roads_km2"].to_numpy(dtype=float))
    kde_signals = _norm_pos(kde_300["kde_traffic_signals_km2"].to_numpy(dtype=float))
    kde_bus = _norm_pos(kde_300["kde_bus_stops_km2"].to_numpy(dtype=float))
    kde_comm = _norm_pos(kde_300["kde_commercial_km2"].to_numpy(dtype=float))
    kde_parks = _norm_pos(kde_300["kde_parks_green_km2"].to_numpy(dtype=float))
    kde_water = _norm_pos(kde_300["kde_water_bodies_km2"].to_numpy(dtype=float))

    # Smooth spatially correlated Gaussian process component (range ~ 2.4 km)
    rng = np.random.default_rng(20240314)
    diff = coords[:, None, :] - coords[None, :, :]
    dist_mat = np.hypot(diff[:, :, 0], diff[:, :, 1])
    cov_spatial = np.exp(-dist_mat / 2400.0) + 1e-6 * np.eye(len(coords))
    chol = np.linalg.cholesky(cov_spatial)

    core = urban["urban_core_density"].to_numpy(dtype=float)
    valley = urban["river_valley_proxy"].to_numpy(dtype=float)

    timestamps = pd.date_range("2024-03-10 12:00:00", periods=5, freq="D")
    # Daily synoptic regimes (windier/cleaner vs calmer/cooler inversion days)
    synoptic_temp = [8.4, 9.6, 11.2, 7.8, 8.9]
    synoptic_no2_shift = [4.0, 0.5, -5.5, 6.5, 2.5]
    synoptic_hum_shift = [3.5, -1.0, -5.0, 5.0, 1.5]

    rows: list[dict[str, Any]] = []
    sensor_names = sensors_gdf.index.tolist()

    for day_idx, ts in enumerate(timestamps):
        # Correlated spatial latent fields per day
        z_pollution = chol @ rng.normal(0.0, 1.0, size=len(coords))
        z_micro = chol @ rng.normal(0.0, 1.0, size=len(coords))

        # Temperature (°C): commercial/urban heat island vs parks/water cooling & elevation
        temp = (
            synoptic_temp[day_idx]
            + 1.6 * kde_comm
            + 0.7 * core
            - 1.35 * kde_parks
            - 1.05 * kde_water
            - 0.015 * (elev - 50.0)
            + 0.35 * z_micro
            + rng.normal(0.0, 0.22, size=len(coords))
        )

        # Relative Humidity (%): inversely coupled with temperature + water/park moisture
        humidity = np.clip(
            74.0
            + synoptic_hum_shift[day_idx]
            - 2.4 * (temp - synoptic_temp[day_idx])
            + 5.2 * kde_water
            + 3.6 * kde_parks
            + 2.2 * valley
            - 3.8 * kde_comm
            + 1.3 * z_micro
            + rng.normal(0.0, 0.85, size=len(coords)),
            32.0,
            98.0,
        )

        # NO2 (µg/m³): driven by primary_roads + traffic_signals + bus_stops + commercial KDE
        no2 = np.clip(
            16.0
            + synoptic_no2_shift[day_idx]
            + 22.0 * kde_roads
            + 14.5 * kde_signals
            + 8.5 * kde_bus
            + 9.0 * kde_comm
            - 6.5 * kde_parks
            - 0.55 * (temp - synoptic_temp[day_idx])
            + 3.2 * z_pollution
            + rng.normal(0.0, 1.4, size=len(coords)),
            5.0,
            115.0,
        )

        # PM2.5 (µg/m³): traffic/commercial emissions + regional background + humidity hygroscopicity
        pm25 = np.clip(
            6.0
            + 0.20 * no2
            + 4.5 * kde_roads
            + 3.2 * kde_signals
            + 2.6 * kde_comm
            - 2.0 * kde_parks
            + 0.08 * (humidity - 70.0)
            + 1.0 * z_pollution
            + rng.normal(0.0, 0.55, size=len(coords)),
            2.0,
            55.0,
        )

        var_arrays = {
            "NO2": no2,
            "PM2.5": pm25,
            "Temperature": temp,
            "Humidity": humidity,
        }

        for var_name, values in var_arrays.items():
            for s_idx, s_name in enumerate(sensor_names):
                val = float(round(values[s_idx], 3))
                is_suspect = False
                # Inject 2 clear QA anomalies on the latest timestamp:
                # 1) Suspect-flagged hardware spike on NCL_A167M_S_08 (NO2)
                # 2) Unflagged statistical outlier on NCL_BYKER_15 (NO2)
                if day_idx == len(timestamps) - 1 and var_name == "NO2":
                    if s_name == "NCL_A167M_S_08":
                        val = 284.5
                        is_suspect = True
                    elif s_name == "NCL_BYKER_15":
                        val = 218.0
                        is_suspect = False

                rows.append(
                    {
                        "Variable": var_name,
                        "Sensor Name": s_name,
                        "Timestamp": ts,
                        "Value": val,
                        "suspect": is_suspect,
                    }
                )

    samples_df = pd.DataFrame(rows)[list(SAMPLE_COLUMNS)]
    return SensorDataset.create(
        dataset_id=dataset_id,
        name="Newcastle Urban Observatory (Benchmark Demo)",
        samples=samples_df,
        sensors_wgs84=sensors_gdf,
        city_wgs84=city_gdf,
    )
