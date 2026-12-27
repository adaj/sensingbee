"""Generate publication-grade, plain-language visual figures for SensingBee v2.

Produces 4 self-contained figures under docs/images/:
  1. how_it_works_overview.png  — 4-panel 2D city map progression (5-second overview)
  2. pipeline_3d_layers.png     — 3D 4-layer aligned city grid architecture
  3. kde_vs_fake_map_3d.png     — Shifted-map placebo verification (3D + ablation bar chart)
  4. uncertainty_placement_3d.png — 3D 90% confidence band + 5 suggested new sensors

Run from repository root:
    MPLCONFIGDIR=/tmp/mpl_sensingbee PYTHONPATH=src python3 scripts/generate_guide_figures.py
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_sensingbee")

import matplotlib

matplotlib.use("Agg")

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, ConnectionPatch, FancyArrowPatch, FancyBboxPatch, Patch, Polygon as MplPolygon
from matplotlib.path import Path as MplPath
from mpl_toolkits.mplot3d import proj3d
from scipy.interpolate import griddata
from shapely.geometry import Point

from sensingbee import ExperimentSpec, load_newcastle_demo_dataset, run_experiment
from sensingbee.geo import build_metric_grid
from sensingbee.kde import (
    compute_kde_feature_matrix,
    generate_fake_poi_catalog,
    load_poi_catalog,
)

OUT_DIR = Path(__file__).resolve().parent.parent / "docs" / "images"

# Editorial color palette (slate ink, muted secondary, crisp accents)
INK = "#0f172a"
SLATE = "#475569"
MUTED = "#64748b"
BORDER = "#cbd5e1"
RED = "#dc2626"
AMBER = "#f59e0b"
EMERALD = "#059669"
SKY = "#0284c7"
ORANGE = "#f97316"
PURPLE = "#7e22ce"


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.edgecolor": BORDER,
            "axes.labelcolor": INK,
            "xtick.color": SLATE,
            "ytick.color": SLATE,
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "savefig.dpi": 220,
        }
    )


def _city_polygons_km(city_metric, x0: float, y0: float) -> list[tuple[np.ndarray, np.ndarray]]:
    geom = city_metric.geometry.union_all()
    polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
    out = []
    for poly in polys:
        cx, cy = poly.exterior.xy
        out.append(((np.asarray(cx) - x0) / 1000.0, (np.asarray(cy) - y0) / 1000.0))
    return out


def _mask_outside_city(
    XX: np.ndarray,
    YY: np.ndarray,
    outlines: list[tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Return boolean mask True where (XX, YY) lies inside the city polygon."""
    pts = np.column_stack([XX.ravel(), YY.ravel()])
    inside = np.zeros(len(pts), dtype=bool)
    for ox, oy in outlines:
        path = MplPath(np.column_stack([ox, oy]))
        inside |= path.contains_points(pts)
    return inside.reshape(XX.shape)


def _interpolate_to_mesh(
    x_km: np.ndarray,
    y_km: np.ndarray,
    values: np.ndarray,
    nx: int = 60,
    ny: int = 60,
    outlines: list[tuple[np.ndarray, np.ndarray]] | None = None,
    fill_edges: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if outlines is not None and fill_edges:
        all_ox = np.concatenate([o[0] for o in outlines])
        all_oy = np.concatenate([o[1] for o in outlines])
        gx = np.linspace(all_ox.min(), all_ox.max(), nx)
        gy = np.linspace(all_oy.min(), all_oy.max(), ny)
    else:
        gx = np.linspace(x_km.min(), x_km.max(), nx)
        gy = np.linspace(y_km.min(), y_km.max(), ny)
    XX, YY = np.meshgrid(gx, gy)
    ZZ = griddata((x_km, y_km), values, (XX, YY), method="linear")
    if fill_edges:
        # Fill narrow border strips between outer cell centers and city polygon boundary
        ZZ_near = griddata((x_km, y_km), values, (XX, YY), method="nearest")
        ZZ = np.where(np.isnan(ZZ), ZZ_near, ZZ)
    if outlines is not None:
        inside = _mask_outside_city(XX, YY, outlines)
        ZZ = np.where(inside, ZZ, np.nan)
    return XX, YY, ZZ


def _recommended_xy_km(dataset, result, x0: float, y0: float) -> tuple[np.ndarray, np.ndarray]:
    if not result.recommended_sensors:
        return np.array([]), np.array([])
    rec_gdf = gpd.GeoDataFrame(
        {"rank": [r.rank for r in result.recommended_sensors]},
        geometry=[Point(r.lon, r.lat) for r in result.recommended_sensors],
        crs="EPSG:4326",
    ).to_crs(dataset.crs_metric)
    rx_km = (rec_gdf.geometry.x.to_numpy() - x0) / 1000.0
    ry_km = (rec_gdf.geometry.y.to_numpy() - y0) / 1000.0
    return rx_km, ry_km


def _project_3d_to_axes_data(ax, x: float, y: float, z: float) -> tuple[float, float]:
    """Project a 3D data coordinate into 2D axes data coordinates of an Axes3D."""
    x2, y2, _ = proj3d.proj_transform(x, y, z, ax.get_proj())
    return float(x2), float(y2)


# =============================================================================
# FIGURE 1 (NEW): 4-Panel 2D Visual Overview ("How SensingBee Works")
# =============================================================================
def make_figure_0_how_it_works_overview(dataset, result, grid_metric, poi_catalog) -> Path:
    """Flat, top-down 4-step city map progression readable in 5 seconds."""
    fig = plt.figure(figsize=(19.2, 5.9), facecolor="white")

    # 2 rows: top row for the 4 maps, bottom row for aligned colorbars / legend
    gs = fig.add_gridspec(
        2,
        4,
        height_ratios=[1.0, 0.085],
        hspace=0.22,
        wspace=0.22,
        left=0.045,
        right=0.985,
        top=0.79,
        bottom=0.11,
    )

    x0 = float(grid_metric["x"].min())
    y0 = float(grid_metric["y"].min())
    gx_km = (grid_metric["x"].to_numpy() - x0) / 1000.0
    gy_km = (grid_metric["y"].to_numpy() - y0) / 1000.0
    sx_km = (dataset.sensors_metric.geometry.x.to_numpy() - x0) / 1000.0
    sy_km = (dataset.sensors_metric.geometry.y.to_numpy() - y0) / 1000.0

    outlines = _city_polygons_km(dataset.city_metric, x0, y0)
    all_ox = np.concatenate([o[0] for o in outlines])
    all_oy = np.concatenate([o[1] for o in outlines])
    xmin, xmax = float(all_ox.min()) - 0.65, float(all_ox.max()) + 0.65
    ymin, ymax = float(all_oy.min()) - 0.55, float(all_oy.max()) + 0.85

    pred_vals = np.array([c.prediction for c in result.grid_predictions], dtype=float)
    unc_vals = np.array([c.interval_width for c in result.grid_predictions], dtype=float)
    aoa_mask = np.array([c.within_aoa for c in result.grid_predictions], dtype=bool)
    rx_km, ry_km = _recommended_xy_km(dataset, result, x0, y0)

    # Fine 2D meshes clipped strictly to city polygon
    XX_fine, YY_fine, ZZ_pred = _interpolate_to_mesh(
        gx_km, gy_km, pred_vals, nx=180, ny=180, outlines=outlines, fill_edges=True
    )
    _, _, ZZ_unc = _interpolate_to_mesh(
        gx_km, gy_km, unc_vals, nx=180, ny=180, outlines=outlines, fill_edges=True
    )

    # Smooth road-density evaluated directly on the fine mesh for Panel 2
    bw = result.selected_bandwidth_m or 300.0
    cat = result.kde_layer_names[0] if result.kde_layer_names else "primary_roads"
    fine_coords_m = np.column_stack([XX_fine.ravel() * 1000.0 + x0, YY_fine.ravel() * 1000.0 + y0])
    kde_fine_df = compute_kde_feature_matrix(fine_coords_m, poi_catalog, [cat], bandwidth_m=bw)
    ZZ_kde = kde_fine_df[f"kde_{cat}_km2"].to_numpy().reshape(XX_fine.shape)
    inside_fine = _mask_outside_city(XX_fine, YY_fine, outlines)
    ZZ_kde = np.where(inside_fine, ZZ_kde, np.nan)

    def _style_map_ax(ax, step_title: str, subtitle: str, show_ylabel: bool = False) -> None:
        ax.set_facecolor("#fafbfd")
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(color="#e2e8f0", linestyle=":", linewidth=0.7, zorder=0)
        ax.set_axisbelow(True)
        ax.set_xlabel("West → East (km)", fontsize=9.2, color=SLATE, labelpad=4)
        if show_ylabel:
            ax.set_ylabel("South → North (km)", fontsize=9.2, color=SLATE, labelpad=5)
        else:
            ax.set_yticklabels([])
        ax.tick_params(labelsize=8.5, length=3, color=BORDER)
        for spine in ax.spines.values():
            spine.set_color("#cbd5e1")
            spine.set_linewidth(0.9)
        ax.set_title(step_title, fontsize=12.0, fontweight="bold", color=INK, pad=20, loc="left")
        ax.text(
            0.0,
            1.025,
            subtitle,
            transform=ax.transAxes,
            fontsize=9.1,
            color=SLATE,
            ha="left",
            va="bottom",
        )

    def _draw_city_border(ax, fill: str | None = None, lw: float = 1.6) -> None:
        for ox, oy in outlines:
            if fill is not None:
                ax.add_patch(
                    MplPolygon(
                        np.column_stack([ox, oy]),
                        closed=True,
                        facecolor=fill,
                        edgecolor="none",
                        zorder=1,
                    )
                )
            ax.plot(ox, oy, color=INK, lw=lw, zorder=5)

    axes_maps = [fig.add_subplot(gs[0, i]) for i in range(4)]

    # --- Panel 1: 1. Sparse City Sensors ---
    ax1 = axes_maps[0]
    _style_map_ax(
        ax1,
        "1. Sparse City Sensors",
        "38 sensors clustered downtown leave wide gaps",
        show_ylabel=True,
    )
    _draw_city_border(ax1, fill="#eef2f6", lw=1.7)
    ax1.scatter(
        sx_km,
        sy_km,
        s=42,
        c=RED,
        edgecolors="white",
        linewidths=0.85,
        zorder=7,
    )
    # Highlight an unmonitored outer gap strictly inside the city polygon (0 sensors inside)
    gap_cx, gap_cy, gap_r = 1.02, 2.85, 0.88
    gap_circle = Circle(
        (gap_cx, gap_cy),
        radius=gap_r,
        facecolor="#fee2e2",
        edgecolor="#b91c1c",
        linestyle="--",
        linewidth=1.4,
        alpha=0.45,
        zorder=3,
    )
    ax1.add_patch(gap_circle)
    ax1.annotate(
        "Large unmonitored\nouter gap",
        xy=(gap_cx + 0.05, gap_cy + gap_r * 0.85),
        xytext=(0.05, 7.50),
        fontsize=8.5,
        fontweight="bold",
        color="#991b1b",
        ha="left",
        va="top",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor="#fca5a5", lw=0.9, alpha=0.96),
        arrowprops=dict(arrowstyle="-|>", mutation_scale=11, color="#b91c1c", lw=1.25, connectionstyle="arc3,rad=0.14"),
        zorder=10,
    )
    ax1.annotate(
        "Clustered\ndowntown",
        xy=(4.85, 2.35),
        xytext=(6.45, 0.25),
        fontsize=8.5,
        fontweight="bold",
        color=INK,
        ha="left",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=BORDER, lw=0.9, alpha=0.95),
        arrowprops=dict(arrowstyle="-|>", mutation_scale=11, color=SLATE, lw=1.15, connectionstyle="arc3,rad=-0.16"),
        zorder=10,
    )

    # Bottom legend area for Panel 1 (aligned with colorbars of Panels 2–4)
    ax1_leg = fig.add_subplot(gs[1, 0])
    ax1_leg.axis("off")
    leg1_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=RED, markeredgecolor="white", markersize=8, label="Active sensor (38)"),
        Patch(facecolor="#fee2e2", edgecolor="#b91c1c", linestyle="--", linewidth=1.1, label="Unmonitored gap"),
    ]
    ax1_leg.legend(
        handles=leg1_handles,
        loc="center",
        ncol=2,
        frameon=False,
        fontsize=8.6,
        columnspacing=1.0,
        handletextpad=0.45,
    )

    # --- Panel 2: 2. City Map Context ---
    ax2 = axes_maps[1]
    _style_map_ax(
        ax2,
        "2. City Map Context",
        "Smooth major-road density + outer border margin",
    )
    # Show exterior OpenStreetMap road points just outside the city outline
    pois = poi_catalog[cat]
    px_km = (pois.geometry.x.to_numpy() - x0) / 1000.0
    py_km = (pois.geometry.y.to_numpy() - y0) / 1000.0
    in_frame = (px_km >= xmin) & (px_km <= xmax) & (py_km >= ymin) & (py_km <= ymax)
    # Check which road points sit outside the city boundary
    pts_pois = np.column_stack([px_km[in_frame], py_km[in_frame]])
    poi_inside = np.zeros(len(pts_pois), dtype=bool)
    for ox, oy in outlines:
        poi_inside |= MplPath(np.column_stack([ox, oy])).contains_points(pts_pois)
    ext_pts = pts_pois[~poi_inside]
    ax2.scatter(
        ext_pts[:, 0],
        ext_pts[:, 1],
        s=9,
        c="#64748b",
        alpha=0.38,
        linewidths=0,
        zorder=2,
    )
    cf2 = ax2.contourf(XX_fine, YY_fine, ZZ_kde, levels=14, cmap="YlGnBu", zorder=3)
    _draw_city_border(ax2, lw=1.6)
    ax2.scatter(
        sx_km,
        sy_km,
        s=18,
        facecolors="none",
        edgecolors="#dc2626",
        linewidths=0.9,
        alpha=0.58,
        zorder=6,
    )
    ax2.annotate(
        "Outer roads\nprevent edge drop-off",
        xy=(0.25, 1.15),
        xytext=(-0.25, -0.45),
        fontsize=8.0,
        color=SLATE,
        ha="left",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=BORDER, lw=0.8, alpha=0.95),
        arrowprops=dict(arrowstyle="-|>", mutation_scale=10, color=MUTED, lw=1.0),
        zorder=9,
    )
    cax2 = fig.add_subplot(gs[1, 1])
    cb2 = fig.colorbar(cf2, cax=cax2, orientation="horizontal")
    cb2.set_label("Major road density (points / km²)", fontsize=8.8, color=INK, labelpad=3)
    cb2.ax.tick_params(labelsize=8.0)

    # --- Panel 3: 3. Predicted Air Pollution (NO₂) ---
    ax3 = axes_maps[2]
    _style_map_ax(
        ax3,
        "3. Predicted Air Pollution (NO₂)",
        "Citywide estimate blending sensors + urban layout",
    )
    cf3 = ax3.contourf(XX_fine, YY_fine, ZZ_pred, levels=14, cmap="viridis", zorder=3)
    ax3.contour(
        XX_fine,
        YY_fine,
        ZZ_pred,
        levels=7,
        colors="white",
        linewidths=0.65,
        alpha=0.45,
        zorder=4,
    )
    _draw_city_border(ax3, lw=1.6)
    ax3.scatter(
        sx_km,
        sy_km,
        s=22,
        c=RED,
        edgecolors="white",
        linewidths=0.75,
        alpha=0.88,
        zorder=7,
    )
    cax3 = fig.add_subplot(gs[1, 2])
    cb3 = fig.colorbar(cf3, cax=cax3, orientation="horizontal")
    cb3.set_label("Predicted NO₂ (µg/m³)", fontsize=8.8, color=INK, labelpad=3)
    cb3.ax.tick_params(labelsize=8.0)

    # --- Panel 4: 4. Confidence & New Sensor Plan ---
    ax4 = axes_maps[3]
    _style_map_ax(
        ax4,
        "4. Confidence & New Sensor Plan",
        "High uncertainty guides 5 suggested new sensors",
    )
    cf4 = ax4.contourf(XX_fine, YY_fine, ZZ_unc, levels=14, cmap="plasma", zorder=3)
    _draw_city_border(ax4, lw=1.6)

    # Highlight low-confidence outer zones with hatched cell tiles
    cell_half = (result.spec.grid_resolution_m / 1000.0) * 0.58
    if (~aoa_mask).any():
        for cx, cy in zip(gx_km[~aoa_mask], gy_km[~aoa_mask]):
            rect = FancyBboxPatch(
                (cx - cell_half, cy - cell_half),
                cell_half * 2.0,
                cell_half * 2.0,
                boxstyle="round,pad=0.02",
                facecolor="#0f172a",
                edgecolor="white",
                hatch="///",
                alpha=0.68,
                linewidth=0.9,
                zorder=6,
            )
            ax4.add_patch(rect)

    # Plot 5 suggested new sensor stars with clean non-overlapping pill badges
    ax4.scatter(
        rx_km,
        ry_km,
        s=210,
        c=AMBER,
        edgecolors=INK,
        linewidths=1.1,
        marker="*",
        zorder=10,
    )
    # Smart label offsets (points) tuned to keep all #1–#5 crisp and collision-free
    label_offsets_pt = {
        1: (16, 4),
        2: (16, -2),
        3: (-16, 13),
        4: (-16, 13),
        5: (16, 6),
    }
    for rx, ry, rec in zip(rx_km, ry_km, result.recommended_sensors):
        dx, dy = label_offsets_pt.get(rec.rank, (12, 8))
        ax4.annotate(
            f"#{rec.rank}",
            xy=(rx, ry),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.3,
            fontweight="bold",
            color=INK,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=AMBER, lw=1.0, alpha=0.96),
            zorder=12,
        )

    leg4_handles = [
        Line2D([0], [0], marker="*", color="w", markerfacecolor=AMBER, markeredgecolor=INK, markersize=10, label="New sensor (#1–#5)"),
        Patch(facecolor="#0f172a", edgecolor="white", hatch="///", alpha=0.72, label="Low-confidence zone"),
    ]
    ax4.legend(
        handles=leg4_handles,
        loc="upper right",
        fontsize=7.7,
        frameon=True,
        facecolor="white",
        edgecolor=BORDER,
        framealpha=0.96,
        borderpad=0.32,
        handlelength=1.35,
    )

    cax4 = fig.add_subplot(gs[1, 3])
    cb4 = fig.colorbar(cf4, cax=cax4, orientation="horizontal")
    cb4.set_label("90% confidence range width (µg/m³)", fontsize=8.8, color=INK, labelpad=3)
    cb4.ax.tick_params(labelsize=8.0)

    # --- Flow arrows (1 -> 2 -> 3 -> 4) cleanly placed in the gaps between panels ---
    fig.canvas.draw()
    for i in range(3):
        b_left = axes_maps[i].get_position()
        b_right = axes_maps[i + 1].get_position()
        ymid = 0.5 * (b_left.y0 + b_left.y1)
        x_start = b_left.x1 + 0.004
        x_end = b_right.x0 - 0.004
        arrow = FancyArrowPatch(
            (x_start, ymid),
            (x_end, ymid),
            transform=fig.transFigure,
            arrowstyle="-|>,head_length=8,head_width=5.5",
            color="#0d9488",
            linewidth=2.4,
            zorder=20,
        )
        fig.patches.append(arrow)

    # Master title & subtitle
    fig.text(
        0.045,
        0.945,
        "How SensingBee Maps a City From Sparse Sensors",
        fontsize=16.5,
        fontweight="bold",
        color=INK,
        ha="left",
        va="top",
    )
    fig.text(
        0.045,
        0.892,
        "Example: Newcastle upon Tyne — 38 air-quality sensors combined with OpenStreetMap road & urban context",
        fontsize=10.8,
        color=SLATE,
        ha="left",
        va="top",
    )

    out_path = OUT_DIR / "how_it_works_overview.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


# =============================================================================
# FIGURE 2 (REVISED): 3D 4-Layer Stack with Dedicated Zero-Overlap Right Cards
# =============================================================================
def make_figure_1_3d_layer_stack(dataset, result, grid_metric, poi_catalog) -> Path:
    """3D 4-layer stack with dedicated right-hand callout cards and zero overlap."""
    fig = plt.figure(figsize=(15.2, 9.6), facecolor="white")
    gs = fig.add_gridspec(
        1,
        2,
        width_ratios=[3.15, 1.45],
        wspace=0.02,
        left=0.02,
        right=0.975,
        top=0.87,
        bottom=0.05,
    )

    ax = fig.add_subplot(gs[0, 0], projection="3d")
    ax.set_facecolor("white")
    ax.computed_zorder = False

    ax_cards = fig.add_subplot(gs[0, 1])
    ax_cards.set_xlim(0, 1)
    ax_cards.set_ylim(0, 1)
    ax_cards.axis("off")

    x0 = float(grid_metric["x"].min())
    y0 = float(grid_metric["y"].min())
    gx_km = (grid_metric["x"].to_numpy() - x0) / 1000.0
    gy_km = (grid_metric["y"].to_numpy() - y0) / 1000.0
    sx_km = (dataset.sensors_metric.geometry.x.to_numpy() - x0) / 1000.0
    sy_km = (dataset.sensors_metric.geometry.y.to_numpy() - y0) / 1000.0

    outlines = _city_polygons_km(dataset.city_metric, x0, y0)
    pred_vals = np.array([c.prediction for c in result.grid_predictions], dtype=float)
    unc_vals = np.array([c.interval_width for c in result.grid_predictions], dtype=float)
    aoa_mask = np.array([c.within_aoa for c in result.grid_predictions], dtype=bool)
    kde_key = result.kde_layer_names[0] if result.kde_layer_names else "primary_roads"
    kde_vals = np.array(result.grid_kde_layers[kde_key], dtype=float)
    rx_km, ry_km = _recommended_xy_km(dataset, result, x0, y0)

    z_levels = [0.0, 1.45, 2.95, 4.45]
    z0, z1, z2, z3 = z_levels

    # --- Layer 1 (Base): City Sensors & Map Data ---
    for ox, oy in outlines:
        ax.plot(ox, oy, np.full_like(ox, z0), color=INK, lw=2.1, zorder=2)

    pois = poi_catalog[kde_key]
    px_km = (pois.geometry.x.to_numpy() - x0) / 1000.0
    py_km = (pois.geometry.y.to_numpy() - y0) / 1000.0
    in_view = (
        (px_km >= gx_km.min() - 1.1)
        & (px_km <= gx_km.max() + 1.1)
        & (py_km >= gy_km.min() - 1.1)
        & (py_km <= gy_km.max() + 1.1)
    )
    ax.scatter(
        px_km[in_view],
        py_km[in_view],
        np.full(in_view.sum(), z0),
        s=8,
        c=MUTED,
        alpha=0.35,
        depthshade=False,
        zorder=3,
    )
    ax.scatter(
        sx_km,
        sy_km,
        np.full_like(sx_km, z0 + 0.04),
        s=46,
        c=RED,
        edgecolors="white",
        linewidths=0.7,
        marker="^",
        depthshade=False,
        zorder=4,
    )

    # --- Layer 2: Urban Map Density (Roads/km²) ---
    XX, YY, ZZ_kde = _interpolate_to_mesh(gx_km, gy_km, kde_vals, nx=58, ny=58)
    kde_norm = Normalize(vmin=np.nanmin(ZZ_kde), vmax=np.nanmax(ZZ_kde))
    kde_colors = cm.YlGnBu(kde_norm(np.nan_to_num(ZZ_kde, nan=0.0)))
    kde_colors[np.isnan(ZZ_kde), 3] = 0.0
    kde_relief = z1 + 0.68 * kde_norm(ZZ_kde)
    for ox, oy in outlines:
        ax.plot(ox, oy, np.full_like(ox, z1), color="#0369a1", lw=1.2, ls="--", alpha=0.82, zorder=6)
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
        alpha=0.90,
        zorder=7,
    )

    # --- Layer 3: Predicted Air Pollution (NO₂) ---
    _, _, ZZ_pred = _interpolate_to_mesh(gx_km, gy_km, pred_vals, nx=58, ny=58)
    pred_norm = Normalize(vmin=np.nanmin(ZZ_pred), vmax=np.nanmax(ZZ_pred))
    pred_colors = cm.viridis(pred_norm(np.nan_to_num(ZZ_pred, nan=0.0)))
    pred_colors[np.isnan(ZZ_pred), 3] = 0.0
    pred_relief = z2 + 0.72 * pred_norm(ZZ_pred)
    for ox, oy in outlines:
        ax.plot(ox, oy, np.full_like(ox, z2), color="#15803d", lw=1.2, ls="--", alpha=0.82, zorder=9)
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
        alpha=0.91,
        zorder=10,
    )

    # --- Layer 4: Uncertainty & 5 Suggested Sensors ---
    _, _, ZZ_unc = _interpolate_to_mesh(gx_km, gy_km, unc_vals, nx=58, ny=58)
    unc_norm = Normalize(vmin=np.nanmin(ZZ_unc), vmax=np.nanmax(ZZ_unc))
    unc_colors = cm.plasma(unc_norm(np.nan_to_num(ZZ_unc, nan=0.0)))
    unc_colors[np.isnan(ZZ_unc), 3] = 0.0
    unc_relief = z3 + 0.68 * unc_norm(ZZ_unc)
    for ox, oy in outlines:
        ax.plot(ox, oy, np.full_like(ox, z3), color=PURPLE, lw=1.2, ls="--", alpha=0.82, zorder=12)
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
        alpha=0.88,
        zorder=13,
    )

    if (~aoa_mask).any():
        ax.scatter(
            gx_km[~aoa_mask],
            gy_km[~aoa_mask],
            z3 + 0.68 * unc_norm(unc_vals[~aoa_mask]) + 0.06,
            s=36,
            c="#111827",
            marker="x",
            linewidths=1.4,
            alpha=0.92,
            depthshade=False,
            zorder=15,
        )

    # Crisp vertical dotted correspondence lines for 2 clear front/side city grid cells
    # Choose one near west-front and one near east-front so they are unmistakable
    front_targets = [(1.8, 2.5), (7.6, 2.2)]
    cell_idxs = [int(np.argmin((gx_km - tx) ** 2 + (gy_km - ty) ** 2)) for tx, ty in front_targets]
    for idx in cell_idxs:
        cx, cy = gx_km[idx], gy_km[idx]
        ax.plot(
            [cx, cx],
            [cy, cy],
            [z0, z3 + 0.35],
            color="#334155",
            lw=1.35,
            ls=":",
            alpha=0.85,
            zorder=16,
        )
        # Small alignment dots at each plane
        for zl in (z0, z1 + 0.15, z2 + 0.15, z3 + 0.15):
            ax.scatter([cx], [cy], [zl], s=18, c="#0f172a", edgecolors="white", lw=0.5, depthshade=False, zorder=17)

    # Plot all 5 recommended sensor pins & stars clearly ABOVE Layer 4 (zero occlusion!)
    star_z = z3 + 1.15
    for rx, ry, rec in zip(rx_km, ry_km, result.recommended_sensors):
        ax.plot([rx, rx], [ry, ry], [z0, star_z], color=AMBER, lw=1.55, ls=":", alpha=0.88, zorder=18)
        ax.scatter(
            [rx],
            [ry],
            [star_z],
            s=155,
            c=AMBER,
            edgecolors=INK,
            lw=1.15,
            marker="*",
            depthshade=False,
            zorder=22,
        )
        ax.text(
            rx,
            ry,
            star_z + 0.25,
            f"#{rec.rank}",
            fontsize=8.4,
            fontweight="bold",
            color=INK,
            ha="center",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor=AMBER, lw=0.95, alpha=0.96),
            zorder=24,
        )

    ax.set_xlabel("West → East (km)", labelpad=11, fontsize=10.5, fontweight="bold", color=INK)
    ax.set_ylabel("South → North (km)", labelpad=11, fontsize=10.5, fontweight="bold", color=INK)
    ax.set_zlim(-0.2, 6.20)
    ax.set_zticks([])
    ax.view_init(elev=22, azim=-56)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.grid(color="#cbd5e1", linestyle=":", linewidth=0.6)

    legend_handles = [
        Line2D([0], [0], marker="^", color="w", markerfacecolor=RED, markeredgecolor="white", markersize=8.5, label="Active City Sensors (38)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=MUTED, alpha=0.55, markersize=5.5, label="City & Outer-Margin Roads (OSM)"),
        Line2D([0], [0], marker="x", color="#111827", linestyle="None", markersize=7.5, mew=1.4, label="Low-Confidence Zone (Extrapolation)"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor=AMBER, markeredgecolor=INK, markersize=11.5, label="Suggested New Sensor Sites (#1–#5)"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(0.02, 0.99),
        frameon=True,
        facecolor="white",
        edgecolor=BORDER,
        framealpha=0.96,
        fontsize=9.2,
    )

    # Render once so 3D projection matrix is finalized for accurate 2D callout placement
    fig.canvas.draw()

    # Callout pointing to the left vertical dotted correspondence line
    cx0, cy0 = gx_km[cell_idxs[0]], gy_km[cell_idxs[0]]
    px2, py2 = _project_3d_to_axes_data(ax, cx0, cy0, 0.5 * (z1 + z2))
    ax.annotate(
        "Same city grid cell\naligned across all 4 layers",
        xy=(px2, py2),
        xycoords="data",
        xytext=(0.02, 0.42),
        textcoords="axes fraction",
        fontsize=9.3,
        fontweight="bold",
        color=INK,
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f8fafc", edgecolor="#334155", lw=1.1, alpha=0.97),
        arrowprops=dict(arrowstyle="-|>", mutation_scale=14, color="#334155", lw=1.5, connectionstyle="arc3,rad=-0.14"),
        zorder=30,
    )

    # Right-column layer cards (top -> bottom = Layer 4 -> Layer 1), aligned cleanly with each 3D plane
    bw = result.selected_bandwidth_m or 300.0
    cards = [
        (
            z3 + 0.34,
            "#7e22ce",
            "#faf5ff",
            "4. Uncertainty & 5 Suggested Sensors",
            "90% confidence width + low-confidence\nzones (×) + suggested sites (★ #1–#5)",
        ),
        (
            z2 + 0.34,
            "#15803d",
            "#f0fdf4",
            "3. Predicted Air Pollution (NO₂)",
            "Hybrid ML + spatial model,\ntested on hidden neighborhoods",
        ),
        (
            z1 + 0.34,
            "#0369a1",
            "#f0f9ff",
            "2. Urban Map Density (Roads/km²)",
            f"Smooth OpenStreetMap road density\n({bw:.0f} m smoothing radius)",
        ),
        (
            z0 + 0.14,
            "#0f172a",
            "#f8fafc",
            "1. City Sensors & Map Data",
            "38 active sensors (▲) + city outline\n+ surrounding road network",
        ),
    ]

    # Compute ideal vertical centers in ax_cards coordinates directly from the 3D right-edge projections
    right_x_anchor = float(gx_km.max())
    right_y_anchor = float(np.median(gy_km))
    raw_y_cards = []
    anchor_2d_pts = []
    for zl, *_ in cards:
        ax_x, ax_y = _project_3d_to_axes_data(ax, right_x_anchor, right_y_anchor, zl)
        anchor_2d_pts.append((ax_x, ax_y))
        disp_pt = ax.transData.transform((ax_x, ax_y))
        card_pt = ax_cards.transData.inverted().transform(disp_pt)
        raw_y_cards.append(float(card_pt[1]))

    # Fit all 4 cards cleanly inside [0.11, 0.86] with generous top & bottom padding
    card_h = 0.145
    y_centers = list(raw_y_cards)
    min_gap = card_h + 0.042
    # Enforce bottom bound first, then walk upward so no card ever clips at the bottom!
    y_centers[-1] = max(y_centers[-1], 0.11)
    for i in range(len(y_centers) - 2, -1, -1):
        if y_centers[i] - y_centers[i + 1] < min_gap:
            y_centers[i] = y_centers[i + 1] + min_gap
    # If top card exceeded 0.87, shift the stack slightly down evenly within [0.10, 0.87]
    if y_centers[0] > 0.87:
        overflow = y_centers[0] - 0.87
        y_centers = [yc - overflow for yc in y_centers]

    for (zl, accent, bg, title_txt, desc_txt), (ax_x, ax_y), yc in zip(cards, anchor_2d_pts, y_centers):
        box = FancyBboxPatch(
            (0.06, yc - card_h / 2.0),
            0.91,
            card_h,
            boxstyle="round,pad=0.015,rounding_size=0.025",
            facecolor=bg,
            edgecolor=accent,
            linewidth=1.5,
            zorder=5,
        )
        ax_cards.add_patch(box)
        # Left vertical color bar inside card
        bar = FancyBboxPatch(
            (0.06, yc - card_h / 2.0),
            0.022,
            card_h,
            boxstyle="round,pad=0.002,rounding_size=0.012",
            facecolor=accent,
            edgecolor="none",
            zorder=6,
        )
        ax_cards.add_patch(bar)
        ax_cards.text(
            0.115,
            yc + 0.028,
            title_txt,
            fontsize=10.2,
            fontweight="bold",
            color=accent,
            ha="left",
            va="center",
            zorder=7,
        )
        ax_cards.text(
            0.115,
            yc - 0.028,
            desc_txt,
            fontsize=8.8,
            color=SLATE,
            ha="left",
            va="center",
            linespacing=1.28,
            zorder=7,
        )
        # Clean leader line connecting the right edge of the 3D plane to the left edge of the card
        con = ConnectionPatch(
            xyA=(ax_x, ax_y),
            coordsA=ax.transData,
            xyB=(0.055, yc),
            coordsB=ax_cards.transData,
            color=accent,
            linestyle="--",
            linewidth=1.25,
            alpha=0.72,
            zorder=25,
        )
        fig.add_artist(con)

    # Master title & subtitle
    fig.text(
        0.035,
        0.96,
        "SensingBee's 4-Layer City Grid (Newcastle upon Tyne)",
        fontsize=16.0,
        fontweight="bold",
        color=INK,
        ha="left",
        va="top",
    )
    fig.text(
        0.035,
        0.915,
        "Every vertical dotted line aligns one city location across sensors, map density, predicted air pollution, and confidence",
        fontsize=10.8,
        color=SLATE,
        ha="left",
        va="top",
    )

    out_path = OUT_DIR / "pipeline_3d_layers.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


# =============================================================================
# FIGURE 3 (REVISED): Shifted-Map Placebo Verification (Sensors ON TOP + Callout)
# =============================================================================
def make_figure_2_kde_vs_fake_map_3d(dataset, result, grid_metric, poi_catalog) -> Path:
    """3-panel placebo verification with sensors clearly plotted ON TOP of surfaces."""
    fig = plt.figure(figsize=(18.0, 6.6), facecolor="white")
    gs = fig.add_gridspec(
        1,
        3,
        width_ratios=[1.12, 1.12, 1.18],
        wspace=0.28,
        left=0.03,
        right=0.97,
        top=0.78,
        bottom=0.11,
    )

    x0 = float(grid_metric["x"].min())
    y0 = float(grid_metric["y"].min())
    gx_km = (grid_metric["x"].to_numpy() - x0) / 1000.0
    gy_km = (grid_metric["y"].to_numpy() - y0) / 1000.0
    sx_m = dataset.sensors_metric.geometry.x.to_numpy()
    sy_m = dataset.sensors_metric.geometry.y.to_numpy()
    sx_km = (sx_m - x0) / 1000.0
    sy_km = (sy_m - y0) / 1000.0

    bw = result.selected_bandwidth_m or 300.0
    cat = "primary_roads"
    grid_coords = grid_metric[["x", "y"]].to_numpy(dtype=float)
    sensor_coords = np.column_stack([sx_m, sy_m])

    real_grid = compute_kde_feature_matrix(grid_coords, poi_catalog, [cat], bandwidth_m=bw)[f"kde_{cat}_km2"].to_numpy()
    real_sens = compute_kde_feature_matrix(sensor_coords, poi_catalog, [cat], bandwidth_m=bw)[f"kde_{cat}_km2"].to_numpy()

    fake_catalog = generate_fake_poi_catalog(
        poi_catalog,
        tuple(dataset.city_metric.total_bounds),
        method="rotate_shift",
        seed=42,
    )
    fake_grid = compute_kde_feature_matrix(grid_coords, fake_catalog, [cat], bandwidth_m=bw)[f"kde_{cat}_km2"].to_numpy()
    fake_sens = compute_kde_feature_matrix(sensor_coords, fake_catalog, [cat], bandwidth_m=bw)[f"kde_{cat}_km2"].to_numpy()

    vmax = float(max(np.nanmax(real_grid), np.nanmax(fake_grid), np.nanmax(real_sens), np.nanmax(fake_sens), 1e-6))
    z_lift = vmax * 0.045

    def _plot_3d_map_panel(ax, ZZ, sens_z, cmap: str, edge_col: str, title: str, subtitle: str, show_leg: bool) -> None:
        ax.set_facecolor("#fafbfd")
        ax.computed_zorder = False
        ax.plot_surface(
            XX,
            YY,
            ZZ,
            cmap=cmap,
            vmin=0,
            vmax=vmax,
            linewidth=0.14,
            edgecolor=edge_col,
            alpha=0.88,
            zorder=2,
        )
        # Subtle vertical stems grounding each sensor onto the city map
        for sx, sy, sz in zip(sx_km, sy_km, sens_z):
            ax.plot([sx, sx], [sy, sy], [0.0, sz + z_lift], color="#991b1b", lw=0.65, alpha=0.45, zorder=5)
        # Crisp sensors plotted ON TOP of the 3D surface!
        ax.scatter(
            sx_km,
            sy_km,
            sens_z + z_lift,
            c=RED,
            s=40,
            marker="^",
            edgecolors="white",
            linewidths=0.75,
            depthshade=False,
            zorder=10,
        )
        ax.set_xlabel("West → East (km)", labelpad=6, fontsize=9.2, color=INK)
        ax.set_ylabel("South → North (km)", labelpad=6, fontsize=9.2, color=INK)
        ax.set_zlabel("Road density (pts/km²)", labelpad=6, fontsize=9.2, color=INK)
        ax.set_zlim(0, vmax * 1.14)
        ax.tick_params(labelsize=8.4)
        ax.view_init(elev=27, azim=-52)
        ax.set_title(title, fontsize=11.8, fontweight="bold", color=INK, pad=22)
        ax.text2D(0.5, 1.01, subtitle, transform=ax.transAxes, fontsize=9.2, color=SLATE, ha="center", va="bottom")
        if show_leg:
            leg_h = [
                Line2D([0], [0], marker="^", color="w", markerfacecolor=RED, markeredgecolor="white", markersize=8.5, label="Active sensors (38) on surface")
            ]
            ax.legend(handles=leg_h, loc="upper left", bbox_to_anchor=(0.0, 0.96), fontsize=8.4, frameon=True, facecolor="white", edgecolor=BORDER, framealpha=0.95)

    XX, YY, ZZ_real = _interpolate_to_mesh(gx_km, gy_km, real_grid, nx=56, ny=56)
    _, _, ZZ_fake = _interpolate_to_mesh(gx_km, gy_km, fake_grid, nx=56, ny=56)

    ax1 = fig.add_subplot(gs[0, 0], projection="3d")
    _plot_3d_map_panel(
        ax1,
        ZZ_real,
        real_sens,
        cmap="YlGnBu",
        edge_col="#cbd5e1",
        title="1. Real City Road Map",
        subtitle="Sensors align directly with real road peaks",
        show_leg=True,
    )

    ax2 = fig.add_subplot(gs[0, 1], projection="3d")
    _plot_3d_map_panel(
        ax2,
        ZZ_fake,
        fake_sens,
        cmap="Oranges",
        edge_col="#fed7aa",
        title="2. Shifted Map (Placebo)",
        subtitle="Same road pattern, moved to the wrong place",
        show_leg=False,
    )

    # Panel 3: Bar chart with dramatic emerald gain callout
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor("#fafbfd")
    mode_order = ["none", "fake_map_control", "cell_count", "kde"]
    mode_labels = ["No Map\nData", "Shifted Map\n(Placebo)", "Simple\nGrid Count", "Smooth Map\nDensity"]
    mode_colors = ["#94a3b8", ORANGE, SKY, EMERALD]
    row_map = {row.geo_mode: row for row in result.geo_ablation}
    rmses = [row_map[m].rmse if m in row_map else np.nan for m in mode_order]
    stds = [row_map[m].rmse_std or 0.0 if m in row_map else 0.0 for m in mode_order]

    x_pos = np.arange(len(mode_order))
    bars = ax3.bar(
        x_pos,
        rmses,
        yerr=stds,
        capsize=5,
        color=mode_colors,
        edgecolor=INK,
        linewidth=0.9,
        width=0.56,
        zorder=3,
    )
    bars[-1].set_linewidth(1.8)
    bars[-1].set_edgecolor("#064e3b")

    for i, (bar, val, sd) in enumerate(zip(bars, rmses, stds)):
        if np.isfinite(val):
            ax3.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + sd + 0.30,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=10.2,
                fontweight="bold",
                color="#065f46" if i == 3 else INK,
            )

    # Reference dashed line from Shifted Map (Placebo) bar across to Smooth Map Density
    rmse_fake = rmses[1]
    rmse_kde = rmses[3]
    pct_drop = (rmse_fake - rmse_kde) / rmse_fake * 100.0
    ax3.plot([1.28, 3.28], [rmse_fake, rmse_fake], color=ORANGE, linestyle="--", linewidth=1.4, alpha=0.75, zorder=2)
    ax3.text(
        2.15,
        rmse_fake + 0.25,
        "Placebo baseline",
        fontsize=8.3,
        color="#c2410c",
        fontweight="bold",
        ha="center",
        va="bottom",
    )

    # Bold emerald arrow showing the real geographic error reduction
    ax3.annotate(
        "",
        xy=(3.0, rmse_kde + 1.05),
        xytext=(3.0, rmse_fake - 0.10),
        arrowprops=dict(arrowstyle="-|>", mutation_scale=17, color=EMERALD, lw=2.5),
        zorder=6,
    )
    ax3.text(
        3.0,
        0.5 * (rmse_fake + rmse_kde) + 0.62,
        f"−{pct_drop:.1f}% error\nvs. placebo",
        fontsize=9.3,
        fontweight="bold",
        color="white",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.32", facecolor=EMERALD, edgecolor="#064e3b", lw=1.1),
        zorder=8,
    )

    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(mode_labels, fontsize=9.4, fontweight="bold", color=INK)
    ax3.set_ylabel("Prediction Error — RMSE (µg/m³)", fontsize=10.0, fontweight="bold", color=INK, labelpad=6)
    ax3.set_ylim(0, max(rmses) * 1.25)
    ax3.set_xlim(-0.55, 3.62)
    ax3.grid(axis="y", linestyle="--", color="#cbd5e1", alpha=0.65, zorder=0)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.set_title("3. Prediction Error on Hidden Sensors", fontsize=11.8, fontweight="bold", color=INK, pad=22)
    ax3.text(
        0.5,
        1.02,
        "Lower error is better (NO₂ in µg/m³)",
        transform=ax3.transAxes,
        fontsize=9.2,
        color=SLATE,
        ha="center",
        va="bottom",
    )

    # Master title & subtitle
    fig.text(
        0.03,
        0.955,
        "How We Prove City Map Data Actually Helps (The Shifted-Map Placebo Test)",
        fontsize=15.8,
        fontweight="bold",
        color=INK,
        ha="left",
        va="top",
    )
    fig.text(
        0.03,
        0.898,
        "If a model only memorizes locations, a shifted map works just as well — true geographic value shows only when the real road map wins",
        fontsize=10.6,
        color=SLATE,
        ha="left",
        va="top",
    )

    out_path = OUT_DIR / "kde_vs_fake_map_3d.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


# =============================================================================
# FIGURE 4 (REVISED): Non-Negative 90% Confidence Band + Unobstructed 5 Stars
# =============================================================================
def make_figure_3_uncertainty_and_placement_3d(dataset, result, grid_metric) -> Path:
    """3D Predicted NO₂ with non-negative 90% band & 3D uncertainty with 5 clear stars."""
    fig = plt.figure(figsize=(16.8, 7.2), facecolor="white")
    gs = fig.add_gridspec(
        1,
        2,
        width_ratios=[1.05, 1.05],
        wspace=0.16,
        left=0.03,
        right=0.90,
        top=0.80,
        bottom=0.07,
    )

    x0 = float(grid_metric["x"].min())
    y0 = float(grid_metric["y"].min())
    gx_km = (grid_metric["x"].to_numpy() - x0) / 1000.0
    gy_km = (grid_metric["y"].to_numpy() - y0) / 1000.0

    pred_vals = np.array([c.prediction for c in result.grid_predictions], dtype=float)
    lower_vals = np.maximum(np.array([c.lower for c in result.grid_predictions], dtype=float), 0.0)
    upper_vals = np.array([c.upper for c in result.grid_predictions], dtype=float)
    unc_vals = np.array([c.interval_width for c in result.grid_predictions], dtype=float)
    aoa_mask = np.array([c.within_aoa for c in result.grid_predictions], dtype=bool)
    rx_km, ry_km = _recommended_xy_km(dataset, result, x0, y0)

    XX, YY, ZZ_pred = _interpolate_to_mesh(gx_km, gy_km, pred_vals, nx=56, ny=56)
    _, _, ZZ_upper = _interpolate_to_mesh(gx_km, gy_km, upper_vals, nx=56, ny=56)
    _, _, ZZ_lower = _interpolate_to_mesh(gx_km, gy_km, lower_vals, nx=56, ny=56)
    _, _, ZZ_unc = _interpolate_to_mesh(gx_km, gy_km, unc_vals, nx=56, ny=56)

    # --- Panel A: Predicted Pollution + Non-Negative 90% Confidence Band ---
    ax1 = fig.add_subplot(gs[0, 0], projection="3d")
    ax1.set_facecolor("#fafbfd")
    ax1.computed_zorder = False

    ax1.plot_wireframe(
        XX,
        YY,
        ZZ_lower,
        rstride=7,
        cstride=7,
        color=SKY,
        alpha=0.52,
        linewidth=0.95,
        zorder=2,
    )
    ax1.plot_surface(
        XX,
        YY,
        ZZ_pred,
        cmap="viridis",
        alpha=0.88,
        linewidth=0.1,
        edgecolor="#334155",
        zorder=4,
    )
    obs_x = (dataset.sensors_metric.loc[[s.sensor_name for s in result.sensors]].geometry.x.to_numpy() - x0) / 1000.0
    obs_y = (dataset.sensors_metric.loc[[s.sensor_name for s in result.sensors]].geometry.y.to_numpy() - y0) / 1000.0
    obs_z = np.array([s.observed for s in result.sensors], dtype=float)
    ax1.scatter(
        obs_x,
        obs_y,
        obs_z,
        c=RED,
        s=36,
        edgecolors="white",
        lw=0.75,
        marker="o",
        depthshade=False,
        zorder=8,
    )
    ax1.plot_wireframe(
        XX,
        YY,
        ZZ_upper,
        rstride=7,
        cstride=7,
        color=ORANGE,
        alpha=0.52,
        linewidth=0.95,
        zorder=10,
    )

    ax1.set_xlabel("West → East (km)", labelpad=7, fontsize=9.6, fontweight="bold", color=INK)
    ax1.set_ylabel("South → North (km)", labelpad=7, fontsize=9.6, fontweight="bold", color=INK)
    ax1.set_zlabel("NO₂ (µg/m³)", labelpad=8, fontsize=9.6, fontweight="bold", color=INK)
    z1_max = float(max(np.nanmax(upper_vals), np.nanmax(obs_z))) * 1.12
    ax1.set_zlim(0.0, z1_max)
    ax1.tick_params(labelsize=8.6)
    ax1.view_init(elev=23, azim=-48)
    ax1.set_title("A) Predicted Pollution (NO₂) + 90% Confidence Band", fontsize=11.8, fontweight="bold", color=INK, pad=16)
    ax1.text2D(
        0.5,
        0.99,
        "Lower bound clipped at 0 µg/m³ (pollution cannot be negative)",
        transform=ax1.transAxes,
        fontsize=9.0,
        color=SLATE,
        ha="center",
        va="bottom",
    )

    leg1 = [
        Line2D([0], [0], color=ORANGE, lw=1.6, label="Upper 90% bound"),
        Line2D([0], [0], color=SKY, lw=1.6, label="Lower 90% bound (≥ 0)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=RED, markeredgecolor="white", markersize=7.5, label="Observed sensors (38)"),
    ]
    ax1.legend(handles=leg1, loc="upper left", bbox_to_anchor=(0.01, 0.96), fontsize=8.6, frameon=True, facecolor="white", edgecolor=BORDER, framealpha=0.95)

    # --- Panel B: Uncertainty Terrain + 5 Unobstructed Suggested Sensors ---
    ax2 = fig.add_subplot(gs[0, 1], projection="3d")
    ax2.set_facecolor("#fafbfd")
    ax2.computed_zorder = False

    ax2.plot_surface(
        XX,
        YY,
        ZZ_unc,
        cmap="plasma",
        alpha=0.86,
        linewidth=0.1,
        edgecolor="#475569",
        zorder=3,
    )

    if (~aoa_mask).any():
        ax2.scatter(
            gx_km[~aoa_mask],
            gy_km[~aoa_mask],
            unc_vals[~aoa_mask] + 1.8,
            c="#111827",
            s=46,
            marker="x",
            linewidths=1.6,
            depthshade=False,
            zorder=9,
        )

    unc_max = float(np.nanmax(unc_vals))
    # Elevate all 5 pins well above the highest yellow ridge so NONE can be hidden
    z_top_base = unc_max * 1.24
    # Subtle per-rank height stagger so closely projecting labels (#1/#3) have crisp vertical separation
    rank_stagger = {1: 1.00, 2: 1.07, 3: 0.92, 4: 0.96, 5: 1.06}
    for rx, ry, rec in zip(rx_km, ry_km, result.recommended_sensors):
        zt = z_top_base * rank_stagger.get(rec.rank, 1.0)
        # Ground ring on the uncertainty surface
        ax2.scatter(
            [rx],
            [ry],
            [rec.uncertainty_width + 0.8],
            c="white",
            edgecolors=INK,
            s=28,
            linewidths=0.9,
            depthshade=False,
            zorder=12,
        )
        # Golden elevation pin
        ax2.plot([rx, rx], [ry, ry], [rec.uncertainty_width, zt], color=AMBER, lw=2.0, zorder=15)
        # Bold unobstructed star
        ax2.scatter(
            [rx],
            [ry],
            [zt],
            c=AMBER,
            edgecolors=INK,
            s=175,
            lw=1.15,
            marker="*",
            depthshade=False,
            zorder=20,
        )
        # White-pill badge right above the star
        ax2.text(
            rx,
            ry,
            zt + unc_max * 0.095,
            f"#{rec.rank}",
            fontsize=9.0,
            fontweight="bold",
            color=INK,
            ha="center",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=AMBER, lw=1.05, alpha=0.97),
            zorder=22,
        )

    ax2.set_xlabel("West → East (km)", labelpad=7, fontsize=9.6, fontweight="bold", color=INK)
    ax2.set_ylabel("South → North (km)", labelpad=7, fontsize=9.6, fontweight="bold", color=INK)
    ax2.set_zlabel("90% Uncertainty Width (µg/m³)", labelpad=11, fontsize=9.6, fontweight="bold", color=INK)
    ax2.set_zlim(0.0, unc_max * 1.48)
    ax2.tick_params(labelsize=8.6)
    ax2.view_init(elev=25, azim=-50)
    ax2.set_title("B) Uncertainty Terrain → 5 Best Places for New Sensors", fontsize=11.8, fontweight="bold", color=INK, pad=16)
    ax2.text2D(
        0.5,
        0.99,
        "Taller peaks = wider uncertainty = higher value for new sensors",
        transform=ax2.transAxes,
        fontsize=9.0,
        color=SLATE,
        ha="center",
        va="bottom",
    )

    leg2 = [
        Line2D([0], [0], marker="x", color="#111827", ls="None", markersize=7.5, mew=1.5, label="Low-confidence zone (extrapolation)"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor=AMBER, markeredgecolor=INK, markersize=11.5, label="Suggested new sensor (#1–#5)"),
    ]
    ax2.legend(handles=leg2, loc="upper left", bbox_to_anchor=(0.01, 0.96), fontsize=8.6, frameon=True, facecolor="white", edgecolor=BORDER, framealpha=0.95)

    # Draw once so 3D projections are exact before placing 2D callout arrows
    fig.canvas.draw()

    # Panel A callouts: narrow band near downtown sensors vs wider band in outer gaps
    idx_narrow = int(np.argmin(unc_vals))
    idx_wide = int(np.argmax(unc_vals))
    p_nar = _project_3d_to_axes_data(ax1, gx_km[idx_narrow], gy_km[idx_narrow], upper_vals[idx_narrow])
    p_wid = _project_3d_to_axes_data(ax1, gx_km[idx_wide], gy_km[idx_wide], 0.5 * (upper_vals[idx_wide] + lower_vals[idx_wide]))

    ax1.annotate(
        "Narrow band\nnear sensors",
        xy=p_nar,
        xycoords="data",
        xytext=(0.76, 0.87),
        textcoords="axes fraction",
        fontsize=8.8,
        fontweight="bold",
        color="#065f46",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#ecfdf5", edgecolor=EMERALD, lw=1.0, alpha=0.96),
        arrowprops=dict(arrowstyle="-|>", mutation_scale=13, color=EMERALD, lw=1.5, connectionstyle="arc3,rad=0.14"),
        zorder=28,
    )
    ax1.annotate(
        "Wider band in\nouter gaps",
        xy=p_wid,
        xycoords="data",
        xytext=(0.14, 0.72),
        textcoords="axes fraction",
        fontsize=8.8,
        fontweight="bold",
        color="#9a3412",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#fff7ed", edgecolor=ORANGE, lw=1.0, alpha=0.96),
        arrowprops=dict(arrowstyle="-|>", mutation_scale=13, color=ORANGE, lw=1.5, connectionstyle="arc3,rad=-0.16"),
        zorder=28,
    )

    # Panel B callout: placed in upper-right empty space so ALL 5 stars (#1–#5) stay 100% unobstructed
    if (~aoa_mask).any():
        # Point cleanly to the easternmost low-confidence marker
        out_idxs = np.where(~aoa_mask)[0]
        east_out = out_idxs[int(np.argmax(gx_km[out_idxs]))]
        p_target = _project_3d_to_axes_data(ax2, gx_km[east_out], gy_km[east_out], unc_vals[east_out] + 2.5)
    else:
        p_target = _project_3d_to_axes_data(ax2, gx_km[idx_wide], gy_km[idx_wide], unc_vals[idx_wide] * 0.92)
    ax2.annotate(
        "Low-confidence outer zones\n→ top priority for expansion",
        xy=p_target,
        xycoords="data",
        xytext=(0.80, 0.85),
        textcoords="axes fraction",
        fontsize=8.5,
        fontweight="bold",
        color=INK,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#fefce8", edgecolor=AMBER, lw=1.0, alpha=0.96),
        arrowprops=dict(arrowstyle="-|>", mutation_scale=13, color="#b45309", lw=1.5, connectionstyle="arc3,rad=0.15"),
        zorder=28,
    )

    # Master title & subtitle
    fig.text(
        0.03,
        0.955,
        "From Prediction Confidence to Smarter Sensor Expansion",
        fontsize=15.8,
        fontweight="bold",
        color=INK,
        ha="left",
        va="top",
    )
    fig.text(
        0.03,
        0.903,
        "SensingBee measures where predictions are uncertain and recommends the 5 highest-impact locations for new sensors",
        fontsize=10.6,
        color=SLATE,
        ha="left",
        va="top",
    )

    out_path = OUT_DIR / "uncertainty_placement_3d.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight", pad_inches=0.45)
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

    p0 = make_figure_0_how_it_works_overview(dataset, result, grid_metric, poi_catalog)
    p1 = make_figure_1_3d_layer_stack(dataset, result, grid_metric, poi_catalog)
    p2 = make_figure_2_kde_vs_fake_map_3d(dataset, result, grid_metric, poi_catalog)
    p3 = make_figure_3_uncertainty_and_placement_3d(dataset, result, grid_metric)
    print("Generated 4 guide figures:")
    for p in (p0, p1, p2, p3):
        print(f" - {p} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
