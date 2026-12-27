"""Helper script that builds notebooks/01_newcastle_uo_osm_ingestion.ipynb cleanly."""

from __future__ import annotations

import json
from pathlib import Path

NB_PATH = Path(__file__).resolve().parent.parent / "notebooks" / "01_newcastle_uo_osm_ingestion.ipynb"


def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").split("\n")],
    }


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.strip("\n").split("\n")],
    }


cells = [
    md(
        """# SensingBee v2 — Ingestão Real (Newcastle Urban Observatory + OpenStreetMap) e `GeoDataFrame` Unificado no Grid

Este notebook demonstra o fluxo completo para:
1. **Baixar um recorte real da API do Newcastle Urban Observatory (UO)** (com cache local em Parquet/GeoJSON e fallback automático caso você esteja offline ou a API esteja temporariamente indisponível).
2. **Baixar camadas reais de Pontos de Interesse (POIs) do OpenStreetMap via `osmnx`** com **margem de borda obrigatória (`margin_m = 3500 m`)** para evitar subestimação de borda no KDE (e opção de snapshot histórico `osm_date` anterior ao período de teste).
3. **Treinar e validar sem vazamento espacial (*Spatial Block CV* / *LOSO* + *Nested Bandwidth CV*)** usando a ideia do **geohunter** (intensidade KDE em **pontos/km²** avaliada nas coordenadas exatas dos sensores) e o **Controle de Mapa Falso (*Spatial Placebo*)**.
4. **Construir um único `GeoDataFrame` no grid métrico (`grid_unified_gdf`)** onde **cada célula do grid** reúne lado a lado:
   - **Variáveis de sensores interpoladas** (`pred_NO2`, `lower_NO2`, `upper_NO2`, `uncertainty_NO2`, `within_aoa_NO2`, `pred_Temperature`, ...);
   - **Densidades geográficas KDE em pontos/km²** (`kde_primary_roads_km2`, `kde_traffic_signals_km2`, `kde_bus_stops_km2`, `kde_commercial_km2`, `kde_parks_green_km2`, `kde_water_bodies_km2`) **exatamente nos mesmos lugares do grid**.
5. **Visualizar o grid unificado em 2D e 3D** e exportar para GeoPackage (`.gpkg`) / GeoJSON (`.geojson`) pronto para QGIS ou análises posteriores."""
    ),
    code(
        """from __future__ import annotations

import io
import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_sensingbee")

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from shapely.geometry import Point, box

# Garante importação do sensingbee v2 a partir da raiz do repositório
REPO_ROOT = Path.cwd().resolve()
if not (REPO_ROOT / "src" / "sensingbee").exists():
    REPO_ROOT = REPO_ROOT.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import sensingbee
from sensingbee import ExperimentSpec, SensorDataset, load_newcastle_demo_dataset, run_experiment
from sensingbee.geo import build_metric_grid, ensure_metric_crs
from sensingbee.kde import (
    ALL_SUPPORTED_CATEGORIES,
    compute_kde_feature_matrix,
    load_poi_catalog,
)

print(f"SensingBee v{sensingbee.__version__} carregado de: {REPO_ROOT / 'src' / 'sensingbee'}")"""
    ),
    md(
        """## 1. Parâmetros do Recorte Real (Urban Observatory + OpenStreetMap)

Configure abaixo:
- `USE_LIVE_UO_API = True`: tenta consultar a API pública do Urban Observatory de Newcastle (salva cache local em `data/newcastle_real/`).
- `USE_LIVE_OSM = True`: tenta baixar os POIs reais do OpenStreetMap via `osmnx` sobre o polígono de Newcastle **expandido por `EDGE_MARGIN_M = 3500 m`** (evitando erro de borda no KDE).
- `OSM_SNAPSHOT_DATE`: opcional — passe uma data ISO (ex.: `"2024-01-01T00:00:00Z"`) anterior ao período dos sensores para respeitar o cuidado temporal da minuta do `geohunter`."""
    ),
    code(
        """# === Configurações do recorte ===
USE_LIVE_UO_API = True
USE_LIVE_OSM = True

UO_START = "20240601000000"   # YYYYMMDDHHMMSS (recorte de 7 dias)
UO_END = "20240608000000"
UO_VARIABLES = ["NO2", "Temperature"]
RESAMPLE_FREQ = "D"           # 'D' (diário) ou 'h' (horário)

OSM_SNAPSHOT_DATE = None      # Ex.: "2024-05-01T00:00:00Z" para snapshot histórico Overpass
EDGE_MARGIN_M = 3500.0        # > 3.5 * max(bandwidths) para proteger bordas do KDE
GRID_RESOLUTION_M = 500.0     # Resolução do grid em METROS (CRS UTM)
CANDIDATE_BANDWIDTHS_M = [100.0, 300.0, 1000.0]

CACHE_DIR = REPO_ROOT / "data" / "newcastle_real"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
print("Diretório de cache:", CACHE_DIR)"""
    ),
    md(
        """## 2. Ingestão da API do Newcastle Urban Observatory (com Cache + Fallback Seguro)

A API v1.1 do Urban Observatory disponibiliza leituras em CSV em:
`https://api.newcastle.urbanobservatory.ac.uk/api/v1.1/sensors/data/csv/?starttime=...&endtime=...&data_variable=...`

A função abaixo:
1. Lê o cache local se já tiver sido baixado;
2. Se `USE_LIVE_UO_API=True`, faz a requisição real para cada variável, remove leituras marcadas como `Flagged as Suspect Reading`, agrega por mediana em `RESAMPLE_FREQ`, constrói a tabela espacial de sensores em `EPSG:4326` e recorta pelo polígono de Newcastle;
3. Caso não haja rede ou a API esteja indisponível, ativa automaticamente o benchmark determinístico `load_newcastle_demo_dataset()` (mesmo schema espacial/temporal de Newcastle em `EPSG:32630`) para que o restante do notebook rode integralmente."""
    ),
    code(
        """UO_API_BASE = "https://api.newcastle.urbanobservatory.ac.uk/api/v1.1/sensors/data/csv/"


def fetch_newcastle_uo_dataset(
    variables: list[str],
    starttime: str,
    endtime: str,
    resample_freq: str = "D",
    cache_dir: Path = CACHE_DIR,
    use_live_api: bool = True,
    timeout_s: int = 25,
) -> tuple[SensorDataset, str]:
    samples_cache = cache_dir / f"uo_samples_{starttime}_{endtime}_{resample_freq}.parquet"
    sensors_cache = cache_dir / f"uo_sensors_{starttime}_{endtime}.geojson"
    demo_ref = load_newcastle_demo_dataset()

    if samples_cache.exists() and sensors_cache.exists():
        samples_df = pd.read_parquet(samples_cache)
        sensors_gdf = gpd.read_file(sensors_cache).set_index("Sensor Name")
        ds = SensorDataset.create(
            dataset_id="newcastle-uo-real",
            name=f"Newcastle Urban Observatory ({starttime[:8]}–{endtime[:8]})",
            samples=samples_df,
            sensors=sensors_gdf,
            city=demo_ref.city,
        )
        return ds, "cache_real_uo"

    if use_live_api:
        frames: list[pd.DataFrame] = []
        for var in variables:
            url = (
                f"{UO_API_BASE}?starttime={starttime}&endtime={endtime}"
                f"&data_variable={urllib.parse.quote(var)}"
            )
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "SensingBee/2.0"})
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    raw_csv = resp.read().decode("utf-8", errors="replace")
                df = pd.read_csv(io.StringIO(raw_csv))
                if not df.empty and {"Sensor Name", "Timestamp", "Value"}.issubset(df.columns):
                    if "Variable" not in df.columns:
                        df["Variable"] = var
                    frames.append(df)
                    print(f"[UO API] {var}: {len(df):,} leituras brutas baixadas.")
            except Exception as exc:
                print(f"[UO API] Aviso ao consultar {var}: {exc}")

        if frames:
            raw = pd.concat(frames, ignore_index=True)
            suspect_col = "Flagged as Suspect Reading"
            raw["suspect"] = (
                raw[suspect_col].astype(str).str.lower().isin({"true", "1", "yes"})
                if suspect_col in raw.columns
                else False
            )
            raw["Timestamp"] = pd.to_datetime(raw["Timestamp"], errors="coerce")
            raw["Value"] = pd.to_numeric(raw["Value"], errors="coerce")
            raw = raw.dropna(subset=["Sensor Name", "Timestamp", "Value"])

            # Metadados de sensores (uma linha por sensor)
            lon_col = "Sensor Centroid Longitude"
            lat_col = "Sensor Centroid Latitude"
            meta = (
                raw[["Sensor Name", lon_col, lat_col]]
                .dropna()
                .drop_duplicates(subset=["Sensor Name"])
                .rename(columns={lon_col: "lon", lat_col: "lat"})
            )
            sensors_gdf = gpd.GeoDataFrame(
                meta,
                geometry=[Point(xy) for xy in zip(meta["lon"], meta["lat"])],
                crs="EPSG:4326",
            )
            # Recorta sensores dentro do polígono de Newcastle
            sensors_in_city = gpd.sjoin(sensors_gdf, demo_ref.city[["geometry"]], how="inner", predicate="within")
            sensors_in_city = sensors_in_city.drop(columns=["index_right"]).drop_duplicates(subset=["Sensor Name"])

            if len(sensors_in_city) >= 8:
                valid_names = set(sensors_in_city["Sensor Name"])
                clean_raw = raw.loc[raw["Sensor Name"].isin(valid_names)].copy()
                # Reamostragem por mediana preservando flag de suspeito
                clean_raw = clean_raw.set_index("Timestamp")
                agg = (
                    clean_raw.groupby(["Variable", "Sensor Name"])
                    .resample(resample_freq)
                    .agg({"Value": "median", "suspect": "any"})
                    .dropna(subset=["Value"])
                    .reset_index()
                )
                agg["Timestamp"] = agg["Timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S")

                agg.to_parquet(samples_cache, index=False)
                sensors_in_city.to_file(sensors_cache, driver="GeoJSON")

                ds = SensorDataset.create(
                    dataset_id="newcastle-uo-real",
                    name=f"Newcastle Urban Observatory ({starttime[:8]}–{endtime[:8]})",
                    samples=agg[["Variable", "Sensor Name", "Timestamp", "Value", "suspect"]],
                    sensors=sensors_in_city.set_index("Sensor Name"),
                    city=demo_ref.city,
                )
                return ds, "live_uo_api"
            else:
                print(f"[UO API] Apenas {len(sensors_in_city)} sensores encontrados no recorte — usando fallback.")

    print("[Fallback] Usando dataset benchmark realista de Newcastle (mesmo schema UTM EPSG:32630).")
    return demo_ref, "offline_demo_fallback"


dataset, data_source = fetch_newcastle_uo_dataset(
    variables=UO_VARIABLES,
    starttime=UO_START,
    endtime=UO_END,
    resample_freq=RESAMPLE_FREQ,
    use_live_api=USE_LIVE_UO_API,
)
summary = dataset.summarize()
print(f"Fonte utilizada: {data_source}")
summary.model_dump()"""
    ),
    md(
        r"""## 3. Ingestão de Camadas Geográficas do OpenStreetMap com Margem de Borda (`margin_m = 3500 m`)

Seguindo exatamente a minuta do **geohunter**:
1. Trabalhamos no **CRS métrico estimado automaticamente (`EPSG:32630`)** — nunca em graus decimais.
2. Expandimos o polígono da cidade por `EDGE_MARGIN_M = 3500 m` (> $3.5 \times h_{\max}$) antes de buscar os POIs do OSM, evitando subestimação da densidade nas bordas.
3. Calculamos a **intensidade KDE em pontos/km²** (não normalizada para somar 1)."""
    ),
    code(
        """poi_catalog = load_poi_catalog(
    dataset.city_metric,
    categories=list(ALL_SUPPORTED_CATEGORIES),
    margin_m=EDGE_MARGIN_M,
    use_osm=USE_LIVE_OSM,
    osm_date=OSM_SNAPSHOT_DATE,
    cache_dir=CACHE_DIR / "osm_cache",
)

poi_counts = pd.DataFrame(
    [
        {
            "category": cat,
            "total_pois_with_margin": len(gdf),
            "pois_inside_city": int(gdf.within(dataset.city_metric.geometry.union_all()).sum()),
            "pois_in_edge_buffer": int((~gdf.within(dataset.city_metric.geometry.union_all())).sum()),
        }
        for cat, gdf in poi_catalog.items()
    ]
)
poi_counts"""
    ),
    md(
        r"""## 4. Modelagem Espacial Sem Vazamento + Teste de Mapa Falso (*Spatial Placebo*)

Rodamos o `sensingbee.run_experiment` para as variáveis selecionadas (`NO2` e `Temperature`), com:
- Validação **`spatial_block`** (zero vazamento entre treino e teste);
- Seleção de *bandwidth* ($h^* \in \{100, 300, 1000\}$ m) via **Nested Spatial CV** estritamente dentro do treino;
- **Ablação Geográfica** comparando `none` vs. `cell_count` vs. `kde` (pts/km²) vs. `fake_map_control` (3 réplicas)."""
    ),
    code(
        """target_vars = [v for v in UO_VARIABLES if v in summary.variables]
results_by_var = {}

for var in target_vars:
    spec = ExperimentSpec(
        dataset_id=dataset.dataset_id,
        target_variable=var,
        models=["idw", "ordinary_kriging", "rfsi", "regression_kriging"],
        cv_strategy="spatial_block",
        n_splits=5,
        geo_feature_mode="kde",
        kde_bandwidths_m=CANDIDATE_BANDWIDTHS_M,
        tune_bandwidth_nested=True,
        run_geo_ablation=True,
        n_fake_map_replicates=3,
        grid_resolution_m=GRID_RESOLUTION_M,
        suggest_new_sensors=5,
        random_state=42,
    )
    res = run_experiment(dataset, spec)
    results_by_var[var] = res
    print(f"=== {var} | Best model: {res.best_model} | h* = {res.selected_bandwidth_m:.0f} m | AoA = {res.aoa_coverage_fraction*100:.1f}% ===")
    display(pd.DataFrame([r.model_dump() for r in res.geo_ablation])[["geo_mode", "model", "rmse", "rmse_std", "r2", "delta_rmse_vs_fake_map"]])"""
    ),
    md(
        """## 5. Construção do `GeoDataFrame` Unificado no Grid (Sensores Interpolados + KDE Geográfico)

Aqui materializamos exatamente o que você descreveu: **um único `GeoDataFrame` com células poligonais quadradas (`resolution_m × resolution_m`) em CRS métrico**, onde **cada linha (célula do grid)** possui:
- `cell_id`, `lon`, `lat`, `x_m`, `y_m`, `geometry` (polígono da célula)
- Para cada variável de sensor interpolada (`NO2`, `Temperature`, ...):
  - `pred_<var>`, `lower_<var>`, `upper_<var>`, `uncertainty_<var>`, `within_aoa_<var>`, `nearest_sensor_m_<var>`
- Para cada categoria geográfica do OSM (calculada **exatamente nos mesmos centróides do grid** na largura $h^*$ selecionada):
  - `kde_primary_roads_km2`, `kde_traffic_signals_km2`, `kde_bus_stops_km2`, `kde_commercial_km2`, `kde_parks_green_km2`, `kde_water_bodies_km2`."""
    ),
    code(
        """grid_metric = build_metric_grid(dataset.city_metric, resolution_m=GRID_RESOLUTION_M)
half = GRID_RESOLUTION_M / 2.0

# 1. Polígonos quadrados das células no CRS métrico (unidade de análise espacial)
unified_df = grid_metric[["cell_id", "x", "y", "lon", "lat"]].rename(columns={"x": "x_m", "y": "y_m"}).copy()
cell_geoms = [box(x - half, y - half, x + half, y + half) for x, y in zip(unified_df["x_m"], unified_df["y_m"])]

# 2. Adiciona colunas de densidade geográfica KDE (pontos/km²) para TODAS as categorias no mesmo grid
primary_var = target_vars[0]
selected_bw = results_by_var[primary_var].selected_bandwidth_m or 300.0
grid_coords = grid_metric[["x", "y"]].to_numpy(dtype=float)

kde_all_df = compute_kde_feature_matrix(
    query_coords_metric=grid_coords,
    poi_catalog=poi_catalog,
    categories=list(ALL_SUPPORTED_CATEGORIES),
    bandwidth_m=selected_bw,
    kernel="gaussian",
)
for col in kde_all_df.columns:
    unified_df[col] = kde_all_df[col].to_numpy()

# 3. Adiciona colunas das variáveis de sensores interpoladas + incerteza + AoA no mesmo grid
for var, res in results_by_var.items():
    pred_df = pd.DataFrame([c.model_dump() for c in res.grid_predictions]).set_index("cell_id")
    unified_df[f"pred_{var}"] = unified_df["cell_id"].map(pred_df["prediction"])
    unified_df[f"lower_{var}"] = unified_df["cell_id"].map(pred_df["lower"])
    unified_df[f"upper_{var}"] = unified_df["cell_id"].map(pred_df["upper"])
    unified_df[f"uncertainty_{var}"] = unified_df["cell_id"].map(pred_df["interval_width"])
    unified_df[f"within_aoa_{var}"] = unified_df["cell_id"].map(pred_df["within_aoa"])

grid_unified_gdf = gpd.GeoDataFrame(unified_df, geometry=cell_geoms, crs=dataset.crs_metric)

print(f"GeoDataFrame unificado: {grid_unified_gdf.shape[0]} células × {grid_unified_gdf.shape[1]} colunas | CRS: {grid_unified_gdf.crs}")
grid_unified_gdf.head(8)"""
    ),
    md(
        """## 6. Correlação Direta no Grid + Visualização 2D e 3D

Com sensores interpolados e densidades KDE alinhados nas mesmas células, podemos inspecionar correlações, plotar lado a lado e gerar uma visão tridimensional das camadas."""
    ),
    code(
        """# Correlação entre variáveis interpoladas e densidades KDE (pontos/km²) nas células confiáveis (within_aoa)
kde_cols = [c for c in grid_unified_gdf.columns if c.startswith("kde_")]
pred_cols = [f"pred_{v}" for v in target_vars]
reliable = grid_unified_gdf.loc[grid_unified_gdf[f"within_aoa_{primary_var}"]]

corr_table = reliable[pred_cols + kde_cols].corr().loc[pred_cols, kde_cols].round(3)
display(corr_table)

# Mapas 2D lado a lado sobre o MESMO grid
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

grid_unified_gdf.plot(column=f"pred_{primary_var}", cmap="viridis", legend=True, ax=axes[0])
dataset.sensors_metric.plot(ax=axes[0], color="red", markersize=22, marker="^", edgecolor="white", linewidth=0.5)
axes[0].set_title(f"Interpolação {primary_var} (sensores ▲)")
axes[0].axis("off")

grid_unified_gdf.plot(column="kde_primary_roads_km2", cmap="YlGnBu", legend=True, ax=axes[1])
axes[1].set_title(f"KDE Geográfico: primary_roads (pts/km², h={selected_bw:.0f}m)")
axes[1].axis("off")

grid_unified_gdf.plot(column=f"uncertainty_{primary_var}", cmap="plasma", legend=True, ax=axes[2])
axes[2].set_title(f"Incerteza Conformal 90% CI ({primary_var})")
axes[2].axis("off")

plt.tight_layout()
plt.show()"""
    ),
    md(
        """## 7. Exportação do `GeoDataFrame` Unificado (GeoPackage & GeoJSON)

Os arquivos exportados podem ser abertos diretamente no **QGIS**, usados em outros notebooks de análise estatística ou carregados no paper."""
    ),
    code(
        """gpkg_path = CACHE_DIR / "newcastle_unified_grid.gpkg"
geojson_path = CACHE_DIR / "newcastle_unified_grid.geojson"

grid_unified_gdf.to_file(gpkg_path, layer="unified_grid", driver="GPKG")
grid_unified_gdf.to_crs("EPSG:4326").to_file(geojson_path, driver="GeoJSON")

print("Exportado com sucesso:")
print(" - Metric GeoPackage:", gpkg_path)
print(" - WGS84 GeoJSON:    ", geojson_path)"""
    ),
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.11+",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

NB_PATH.parent.mkdir(parents=True, exist_ok=True)
NB_PATH.write_text(json.dumps(notebook, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"Created notebook: {NB_PATH} ({len(cells)} cells)")
