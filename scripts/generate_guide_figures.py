"""Generate publication-grade 3D illustrations of the SensingBee v2 pipeline.

Run from repository root:
    MPLCONFIGDIR=/tmp/mpl PYTHONPATH=src python3 scripts/generate_guide_figures.py
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_sensingbee")

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.interpolate import griddata

from sensingbee import ExperimentSpec, load_newcastle_demo_dataset, run_experiment
from sensingbee.geo import build_metric_grid
from sensingbee.kde import (
    compute_kde_feature_matrix,
    generate_fake_poi_catalog,
    load_poi_catalog,
)

OUT_DIR = Path(__file__).resolve().parent.parent / "docs" / "images"


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#f8fafc",
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
        }
    )


def _interpolate_to_mesh(
    x_km: np.ndarray,
    y_km: np.ndarray,
    values: np.ndarray,
    nx: int = 55,
    ny: int = 55,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gx = np.linspace(x_km.min(), x_km.max(), nx)
    gy = np.linspace(y_km.min(), y_km.max(), ny)
    XX, YY = np.meshgrid(gx, gy)
    ZZ = griddata((x_km, y_km), values, (XX, YY), method="linear")
    return XX, YY, ZZ


def _city_outline_km(city_metric, x0: float, y0: float) -> list[tuple[np.ndarray, np.ndarray]]:
    geom = city_metric.geometry.union_all()
    polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
    out = []
    for poly in polys:
        cx, cy = poly.exterior.xy
        out.append(((np.asarray(cx) - x0) / 1000.0, (np.asarray(cy) - y0) / 1000.0))
    return out


def make_figure_1_3d_layer_stack(dataset, result, grid_metric, poi_catalog) -> Path:
    """3D Z-stacked multi-layer architecture of the SensingBee pipeline on Newcastle."""
    fig = plt.figure(figsize=(13.5, 9.5), facecolor="white")
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("white")

    x0 = float(grid_metric["x"].min())
    y0 = float(grid_metric["y"].min())
    gx_km = (grid_metric["x"].to_numpy() - x0) / 1000.0
    gy_km = (grid_metric["y"].to_numpy() - y0) / 1000.0

    sx_km = (dataset.sensors_metric.geometry.x.to_numpy() - x0) / 1000.0
    sy_km = (dataset.sensors_metric.geometry.y.to_numpy() - y0) / 1000.0

    outlines = _city_outline_km(dataset.city_metric, x0, y0)

    # Extract arrays aligned with grid_metric
    pred_vals = np.array([c.prediction for c in result.grid_predictions], dtype=float)
    unc_vals = np.array([c.interval_width for c in result.grid_predictions], dtype=float)
    aoa_mask = np.array([c.within_aoa for c in result.grid_predictions], dtype=bool)
    kde_layer_key = result.kde_layer_names[0] if result.kde_layer_names else "primary_roads"
    kde_vals = np.array(result.grid_kde_layers[kde_layer_key], dtype=float)

    # Layer Z offsets
    z_levels = [0.0, 1.35, 2.75, 4.15]

    # --- Layer 0: Urban Boundary + Sensors + Edge-Buffered OSM POIs ---
    z0 = z_levels[0]
    for ox, oy in outlines:
        ax.plot(ox, oy, np.full_like(ox, z0), color="#0f172a", lw=2.0, zorder=5)
    # Show buffered POIs (primary roads) inside & outside city border
    pois = poi_catalog["primary_roads"]
    px_km = (pois.geometry.x.to_numpy() - x0) / 1000.0
    py_km = (pois.geometry.y.to_numpy() - y0) / 1000.0
    in_view = (
        (px_km >= gx_km.min() - 1.2)
        & (px_km <= gx_km.max() + 1.2)
        & (py_km >= gy_km.min() - 1.2)
        & (py_km <= gy_km.max() + 1.2)
    )
    ax.scatter(
        px_km[in_view],
        py_km[in_view],
        np.full(in_view.sum(), z0),
        s=7,
        c="#64748b",
        alpha=0.32,
        depthshade=False,
    )
    ax.scatter(
        sx_km,
        sy_km,
        np.full_like(sx_km, z0 + 0.03),
        s=42,
        c="#dc2626",
        edgecolors="white",
        linewidths=0.6,
        marker="^",
        depthshade=False,
    )

    # --- Layer 1: Geohunter KDE Surface (points/km²) ---
    z1 = z_levels[1]
    XX, YY, ZZ_kde = _interpolate_to_mesh(gx_km, gy_km, kde_vals)
    kde_norm = Normalize(vmin=np.nanmin(ZZ_kde), vmax=np.nanmax(ZZ_kde))
    kde_colors = cm.YlGnBu(kde_norm(np.nan_to_num(ZZ_kde, nan=0.0)))
    kde_colors[np.isnan(ZZ_kde), 3] = 0.0
    kde_relief = z1 + 0.65 * kde_norm(ZZ_kde)
    ax.plot_surface(
        XX,
        YY,
        kde_relief,
        facecolors=kde_colors,
        rstride=1,
        cstride=1,
        linewidth=0,
        antialiased=True,
        shade=False,
        alpha=0.88,
    )
    for ox, oy in outlines:
        ax.plot(ox, oy, np.full_like(ox, z1), color="#0369a1", lw=1.1, ls="--", alpha=0.8)

    # --- Layer 2: Interpolated Sensor Variable Surface (NO2) ---
    z2 = z_levels[2]
    _, _, ZZ_pred = _interpolate_to_mesh(gx_km, gy_km, pred_vals)
    pred_norm = Normalize(vmin=np.nanmin(ZZ_pred), vmax=np.nanmax(ZZ_pred))
    pred_colors = cm.viridis(pred_norm(np.nan_to_num(ZZ_pred, nan=0.0)))
    pred_colors[np.isnan(ZZ_pred), 3] = 0.0
    pred_relief = z2 + 0.70 * pred_norm(ZZ_pred)
    ax.plot_surface(
        XX,
        YY,
        pred_relief,
        facecolors=pred_colors,
        rstride=1,
        cstride=1,
        linewidth=0,
        antialiased=True,
        shade=False,
        alpha=0.90,
    )
    for ox, oy in outlines:
        ax.plot(ox, oy, np.full_like(ox, z2), color="#15803d", lw=1.1, ls="--", alpha=0.8)

    # --- Layer 3: Conformal Uncertainty + AoA + Recommended New Sensors ---
    z3 = z_levels[3]
    _, _, ZZ_unc = _interpolate_to_mesh(gx_km, gy_km, unc_vals)
    unc_norm = Normalize(vmin=np.nanmin(ZZ_unc), vmax=np.nanmax(ZZ_unc))
    unc_colors = cm.plasma(unc_norm(np.nan_to_num(ZZ_unc, nan=0.0)))
    unc_colors[np.isnan(ZZ_unc), 3] = 0.0
    unc_relief = z3 + 0.65 * unc_norm(ZZ_unc)
    ax.plot_surface(
        XX,
        YY,
        unc_relief,
        facecolors=unc_colors,
        rstride=1,
        cstride=1,
        linewidth=0,
        antialiased=True,
        shade=False,
        alpha=0.85,
    )
    # Mark outside-AoA cells on top plane
    if (~aoa_mask).any():
        ax.scatter(
            gx_km[~aoa_mask],
            gy_km[~aoa_mask],
            z3 + 0.68 * unc_norm(unc_vals[~aoa_mask]) + 0.04,
            s=18,
            c="#111827",
            marker="x",
            linewidths=1.0,
            alpha=0.85,
        )

    # Plot recommended new sensor pins dropping vertically through layers!
    rec_x_km, rec_y_km = [], []
    if result.recommended_sensors:
        import geopandas as gpd
        from shapely.geometry import Point

        rec_gdf = gpd.GeoDataFrame(
            {"rank": [r.rank for r in result.recommended_sensors]},
            geometry=[Point(r.lon, r.lat) for r in result.recommended_sensors],
            crs="EPSG:4326",
        ).to_crs(dataset.crs_metric)
        rec_x_km = (rec_gdf.geometry.x.to_numpy() - x0) / 1000.0
        rec_y_km = (rec_gdf.geometry.y.to_numpy() - y0) / 1000.0
        for rx, ry, rec in zip(rec_x_km, rec_y_km, result.recommended_sensors):
            ax.plot([rx, rx], [ry, ry], [z0, z3 + 0.85], color="#f59e0b", lw=1.3, ls=":", alpha=0.85)
            ax.scatter([rx], [ry], [z3 + 0.88], s=95, c="#f59e0b", edgecolors="#0f172a", lw=1.1, marker="*")

    # Vertical correspondence lines for 3 sample grid cells showing unified GeoDataFrame columns
    sample_idxs = np.linspace(0, len(gx_km) - 1, 3, dtype=int)
    for idx in sample_idxs:
        ax.plot(
            [gx_km[idx], gx_km[idx]],
            [gy_km[idx], gy_km[idx]],
            [z0, z3 + 0.2],
            color="#94a3b8",
            lw=0.8,
            ls="-.",
            alpha=0.55,
        )

    # Layer annotations on right margin (clear of axis labels and figure edge)
    x_label = gx_km.max() + 1.55
    y_label = gy_km.mean() + 0.5
    layer_labels = [
        (z0 + 0.42, "Layer 0: Sensors (▲) +\nCity & Buffered OSM POIs", "#0f172a"),
        (z1 + 0.44, f"Layer 1: Geohunter KDE\n({kde_layer_key}, h*={result.selected_bandwidth_m:.0f}m)", "#0369a1"),
        (z2 + 0.44, f"Layer 2: Interpolated {result.spec.target_variable}\n({result.best_model}, Spatial CV)", "#15803d"),
        (z3 + 0.50, "Layer 3: 90% Conformal CI\n+ AoA (×) + New Sensors (★)", "#9333ea"),
    ]
    for zl, txt, col in layer_labels:
        ax.text(x_label, y_label, zl, txt, fontsize=9.2, fontweight="bold", color=col, ha="left", va="center")

    ax.set_xlabel("UTM Easting relative to origin (km)", labelpad=10, fontweight="bold")
    ax.set_ylabel("UTM Northing relative to origin (km)", labelpad=10, fontweight="bold")
    ax.set_zlim(-0.2, 5.25)
    ax.set_zticks([])
    ax.view_init(elev=22, azim=-56)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.grid(color="#cbd5e1", linestyle=":", linewidth=0.6)

    legend_handles = [
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#dc2626", markersize=8, label="Active IoT Sensors"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#64748b", alpha=0.5, markersize=5, label="Buffered OSM POIs (incl. border margin)"),
        Line2D([0], [0], marker="x", color="#111827", linestyle="None", markersize=7, label="Outside Area of Applicability (AoA)"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#f59e0b", markeredgecolor="#0f172a", markersize=11, label="Recommended New Sensor Sites"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", frameon=True, facecolor="white", framealpha=0.92)
    ax.set_title(
        "SensingBee v2 — 3D Unified Grid Stack (Newcastle upon Tyne, EPSG:32630)\n"
        "Same Grid Cells Aligning Urban KDE Density (pts/km²), Sensor Interpolation & Calibrated Uncertainty",
        pad=14,
        fontsize=12.5,
    )

    out_path = OUT_DIR / "pipeline_3d_layers.png"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.45)
    plt.close(fig)
    return out_path


def make_figure_2_kde_vs_fake_map_3d(dataset, result, grid_metric, poi_catalog) -> Path:
    """3D side-by-side comparison of Real OSM KDE vs. Spatial Placebo (Fake Map) + RMSE Ablation."""
    fig = plt.figure(figsize=(16.5, 5.8), facecolor="white")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.15, 1.0], wspace=0.38)

    x0 = float(grid_metric["x"].min())
    y0 = float(grid_metric["y"].min())
    gx_km = (grid_metric["x"].to_numpy() - x0) / 1000.0
    gy_km = (grid_metric["y"].to_numpy() - y0) / 1000.0
    sx_km = (dataset.sensors_metric.geometry.x.to_numpy() - x0) / 1000.0
    sy_km = (dataset.sensors_metric.geometry.y.to_numpy() - y0) / 1000.0

    bw = result.selected_bandwidth_m or 300.0
    cat = "primary_roads"
    coords = grid_metric[["x", "y"]].to_numpy(dtype=float)

    real_df = compute_kde_feature_matrix(coords, poi_catalog, [cat], bandwidth_m=bw)
    real_vals = real_df[f"kde_{cat}_km2"].to_numpy()

    fake_catalog = generate_fake_poi_catalog(
        poi_catalog,
        tuple(dataset.city_metric.total_bounds),
        method="rotate_shift",
        seed=42,
    )
    fake_df = compute_kde_feature_matrix(coords, fake_catalog, [cat], bandwidth_m=bw)
    fake_vals = fake_df[f"kde_{cat}_km2"].to_numpy()

    vmax = float(max(np.nanmax(real_vals), np.nanmax(fake_vals), 1e-6))

    # Panel A: Real OSM KDE 3D surface
    ax1 = fig.add_subplot(gs[0, 0], projection="3d")
    XX, YY, ZZ_real = _interpolate_to_mesh(gx_km, gy_km, real_vals)
    surf1 = ax1.plot_surface(
        XX, YY, ZZ_real, cmap="YlGnBu", vmin=0, vmax=vmax, linewidth=0.15, edgecolor="#e2e8f0", alpha=0.92
    )
    ax1.scatter(sx_km, sy_km, np.zeros_like(sx_km), c="#dc2626", s=22, marker="^", depthshade=False, label="Sensors")
    ax1.set_title(f"A) Real OSM KDE ({cat})\nh* = {bw:.0f} m (Aligned Geography)", pad=8)
    ax1.set_xlabel("Easting (km)", labelpad=4)
    ax1.set_ylabel("Northing (km)", labelpad=4)
    ax1.set_zlabel("pts/km²", labelpad=4)
    ax1.set_zlim(0, vmax * 1.08)
    ax1.view_init(elev=28, azim=-52)

    # Panel B: Fake Map Control 3D surface
    ax2 = fig.add_subplot(gs[0, 1], projection="3d")
    _, _, ZZ_fake = _interpolate_to_mesh(gx_km, gy_km, fake_vals)
    ax2.plot_surface(
        XX, YY, ZZ_fake, cmap="Oranges", vmin=0, vmax=vmax, linewidth=0.15, edgecolor="#fed7aa", alpha=0.92
    )
    ax2.scatter(sx_km, sy_km, np.zeros_like(sx_km), c="#dc2626", s=22, marker="^", depthshade=False)
    ax2.set_title(f"B) Fake Map Control (rotate_shift)\nSame Cluster Structure, Misaligned POIs", pad=8)
    ax2.set_xlabel("Easting (km)", labelpad=4)
    ax2.set_ylabel("Northing (km)", labelpad=4)
    ax2.set_zlabel("pts/km²", labelpad=4)
    ax2.set_zlim(0, vmax * 1.08)
    ax2.view_init(elev=28, azim=-52)

    # Panel C: Geo Ablation RMSE bar chart (Real vs Cell Count vs Fake Map vs None)
    ax3 = fig.add_subplot(gs[0, 2])
    mode_order = ["none", "fake_map_control", "cell_count", "kde"]
    mode_labels = ["No Geography", "Fake Map\n(Placebo)", "Cell Count\n(sjoin)", "Real KDE\n(pts/km²)"]
    mode_colors = ["#94a3b8", "#f97316", "#0284c7", "#059669"]
    row_map = {row.geo_mode: row for row in result.geo_ablation}
    rmses = [row_map[m].rmse if m in row_map else np.nan for m in mode_order]
    stds = [row_map[m].rmse_std or 0.0 if m in row_map else 0.0 for m in mode_order]

    x_pos = np.arange(len(mode_order))
    bars = ax3.bar(x_pos, rmses, yerr=stds, capsize=5, color=mode_colors, edgecolor="#0f172a", linewidth=0.8, width=0.58)
    for bar, val, sd in zip(bars, rmses, stds):
        if np.isfinite(val):
            ax3.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + sd + 0.38,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                color="#0f172a",
            )
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(mode_labels, fontsize=9)
    ax3.set_ylabel(f"{result.spec.target_variable} Spatial Block CV RMSE (lower is better)", fontweight="bold")
    ax3.set_title("C) Geohunter Placebo Test\nReal KDE Must Beat Fake Map", pad=10)
    ax3.set_ylim(0, max(rmses) * 1.22)
    ax3.grid(axis="y", linestyle="--", alpha=0.5)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    fig.suptitle(
        "Spatial Placebo Verification: Separating True Geographic Signal from Spatial Memorization",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )

    out_path = OUT_DIR / "kde_vs_fake_map_3d.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def make_figure_3_uncertainty_and_placement_3d(dataset, result, grid_metric) -> Path:
    """3D Predicted NO2 surface with conformal 90% confidence envelope & sensor placement pins."""
    fig = plt.figure(figsize=(14.5, 6.4), facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.10], wspace=0.20)

    x0 = float(grid_metric["x"].min())
    y0 = float(grid_metric["y"].min())
    gx_km = (grid_metric["x"].to_numpy() - x0) / 1000.0
    gy_km = (grid_metric["y"].to_numpy() - y0) / 1000.0

    pred_vals = np.array([c.prediction for c in result.grid_predictions], dtype=float)
    lower_vals = np.array([c.lower for c in result.grid_predictions], dtype=float)
    upper_vals = np.array([c.upper for c in result.grid_predictions], dtype=float)
    unc_vals = np.array([c.interval_width for c in result.grid_predictions], dtype=float)
    aoa_mask = np.array([c.within_aoa for c in result.grid_predictions], dtype=bool)

    XX, YY, ZZ_pred = _interpolate_to_mesh(gx_km, gy_km, pred_vals)
    _, _, ZZ_upper = _interpolate_to_mesh(gx_km, gy_km, upper_vals)
    _, _, ZZ_lower = _interpolate_to_mesh(gx_km, gy_km, lower_vals)

    # Left: 3D surface + conformal upper/lower wireframe envelope
    ax1 = fig.add_subplot(gs[0, 0], projection="3d")
    ax1.plot_surface(XX, YY, ZZ_pred, cmap="viridis", alpha=0.88, linewidth=0.1, edgecolor="#334155")
    ax1.plot_wireframe(XX, YY, ZZ_upper, rstride=5, cstride=5, color="#f97316", alpha=0.45, linewidth=0.8, label="Upper 90% CI")
    ax1.plot_wireframe(XX, YY, ZZ_lower, rstride=5, cstride=5, color="#0284c7", alpha=0.40, linewidth=0.8, label="Lower 90% CI")

    # Observed sensors
    obs_x = (dataset.sensors_metric.loc[[s.sensor_name for s in result.sensors]].geometry.x.to_numpy() - x0) / 1000.0
    obs_y = (dataset.sensors_metric.loc[[s.sensor_name for s in result.sensors]].geometry.y.to_numpy() - y0) / 1000.0
    obs_z = np.array([s.observed for s in result.sensors], dtype=float)
    ax1.scatter(obs_x, obs_y, obs_z, c="#dc2626", s=34, edgecolors="white", lw=0.6, marker="o", label="Observed Sensors")

    ax1.set_title(
        f"A) 3D Interpolated {result.spec.target_variable} Surface\nwith Conformal 90% Prediction Envelope",
        pad=10,
    )
    ax1.set_xlabel("Easting (km)", labelpad=6)
    ax1.set_ylabel("Northing (km)", labelpad=6)
    ax1.set_zlabel(f"{result.spec.target_variable} (µg/m³)", labelpad=6)
    ax1.view_init(elev=24, azim=-48)
    ax1.legend(loc="upper left", fontsize=8.5, framealpha=0.92)

    # Right: 3D Uncertainty surface + AoA boundary + Recommended New Sensor stems
    ax2 = fig.add_subplot(gs[0, 1], projection="3d")
    _, _, ZZ_unc = _interpolate_to_mesh(gx_km, gy_km, unc_vals)
    ax2.plot_surface(XX, YY, ZZ_unc, cmap="plasma", alpha=0.85, linewidth=0.1, edgecolor="#475569")

    if (~aoa_mask).any():
        ax2.scatter(
            gx_km[~aoa_mask],
            gy_km[~aoa_mask],
            unc_vals[~aoa_mask] + 0.6,
            c="#111827",
            s=22,
            marker="x",
            label="Outside AoA",
        )

    if result.recommended_sensors:
        import geopandas as gpd
        from shapely.geometry import Point

        rec_gdf = gpd.GeoDataFrame(
            {"rank": [r.rank for r in result.recommended_sensors]},
            geometry=[Point(r.lon, r.lat) for r in result.recommended_sensors],
            crs="EPSG:4326",
        ).to_crs(dataset.crs_metric)
        rx_km = (rec_gdf.geometry.x.to_numpy() - x0) / 1000.0
        ry_km = (rec_gdf.geometry.y.to_numpy() - y0) / 1000.0
        z_top = float(np.nanmax(unc_vals)) * 1.18
        for rx, ry, rec in zip(rx_km, ry_km, result.recommended_sensors):
            ax2.plot([rx, rx], [ry, ry], [rec.uncertainty_width, z_top], color="#f59e0b", lw=1.6)
            ax2.scatter([rx], [ry], [z_top], c="#f59e0b", edgecolors="#0f172a", s=110, marker="*")
            ax2.text(rx, ry, z_top + 6.0, f"#{rec.rank}", fontsize=8.8, fontweight="bold", ha="center", color="#0f172a")

    ax2.set_title(
        "B) 3D Uncertainty Terrain & Optimal Placement\n(Greedy Uncertainty + Distance Acquisition)",
        pad=10,
    )
    ax2.set_xlabel("Easting (km)", labelpad=6)
    ax2.set_ylabel("Northing (km)", labelpad=6)
    ax2.set_zlabel("90% CI Width (µg/m³)", labelpad=10)
    ax2.set_zlim(0, float(np.nanmax(unc_vals)) * 1.32)
    ax2.view_init(elev=26, azim=-50)

    handles = [
        Line2D([0], [0], marker="x", color="#111827", ls="None", markersize=7, label="Outside AoA"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#f59e0b", markeredgecolor="#0f172a", markersize=11, label="Recommended Sensor (#1–#5)"),
    ]
    ax2.legend(handles=handles, loc="upper left", fontsize=8.5, framealpha=0.92)

    out_path = OUT_DIR / "uncertainty_placement_3d.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main() -> None:
    _setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    dataset = load_newcastle_demo_dataset()
    spec = ExperimentSpec(
        dataset_id=dataset.dataset_id,
        target_variable="NO2",
        models=["idw", "ordinary_kriging", "rfsi", "regression_kriging"],
        cv_strategy="spatial_block",
        n_splits=5,
        geo_feature_mode="kde",
        kde_bandwidths_m=[100.0, 300.0, 1000.0],
        tune_bandwidth_nested=True,
        run_geo_ablation=True,
        n_fake_map_replicates=3,
        grid_resolution_m=450.0,
        suggest_new_sensors=5,
        random_state=42,
    )
    result = run_experiment(dataset, spec)
    grid_metric = build_metric_grid(dataset.city_metric, resolution_m=spec.grid_resolution_m)
    poi_catalog = load_poi_catalog(
        dataset.city_metric,
        categories=result.geo_categories_used,
        margin_m=3500.0,
        use_osm=False,
    )

    p1 = make_figure_1_3d_layer_stack(dataset, result, grid_metric, poi_catalog)
    p2 = make_figure_2_kde_vs_fake_map_3d(dataset, result, grid_metric, poi_catalog)
    p3 = make_figure_3_uncertainty_and_placement_3d(dataset, result, grid_metric)
    print("Generated 3D illustrations:")
    for p in (p1, p2, p3):
        print(f" - {p} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
