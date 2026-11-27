"""QGIS/CAD vector previews, live style swatch cards, and Folium DEM overlays."""

from __future__ import annotations

import html
import io
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.collections import LineCollection
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.transform import from_bounds
from rasterio.warp import reproject

from src.contours import format_elevation_label
from src.models import ContourResult, ContourStyleConfig, DEMFetchResult


def build_style_swatch_html(
    style: ContourStyleConfig, dark_bg: bool = True
) -> str:
    """Render an instant SVG preview of Major/Minor lines and contour text labels."""
    bg = "#0B1220" if dark_bg else "#F8FAFC"
    grid_col = "rgba(148, 163, 184, 0.14)" if dark_bg else "rgba(71, 85, 105, 0.15)"
    border_col = "#1E293B" if dark_bg else "#CBD5E1"
    title_col = "#94A3B8" if dark_bg else "#475569"

    major_dash = 'stroke-dasharray="9,5"' if style.major_line_style == "Dashed" else ""
    minor_dash = 'stroke-dasharray="6,4"' if style.minor_line_style == "Dashed" else ""

    lbl_sample = format_elevation_label(
        250.0 if style.units == "Meters" else 820.0,
        style.units,
        include_unit=style.label_include_unit,
    )
    lbl_text = html.escape(lbl_sample)
    font_px = max(10.0, min(20.0, style.label_font_size + 2.5))

    halo_attr = ""
    if style.label_halo:
        halo_attr = (
            f'stroke="{html.escape(style.label_halo_color)}" '
            f'stroke-width="4.5" paint-order="stroke" stroke-linejoin="round"'
        )

    return f"""
<div style="
    background:{bg};
    border:1px solid {border_col};
    border-radius:10px;
    padding:10px 12px 8px 12px;
    margin:6px 0 12px 0;
">
  <div style="font-size:11px;font-weight:600;color:{title_col};letter-spacing:0.06em;text-transform:uppercase;margin-bottom:6px;">
    Live Line &amp; Label Style Preview
  </div>
  <svg viewBox="0 0 360 105" width="100%" height="96" xmlns="http://www.w3.org/2000/svg"
       style="display:block;border-radius:6px;background:{bg};">
    <defs>
      <pattern id="cadgrid" width="24" height="24" patternUnits="userSpaceOnUse">
        <path d="M 24 0 L 0 0 0 24" fill="none" stroke="{grid_col}" stroke-width="1"/>
      </pattern>
    </defs>
    <rect width="360" height="105" fill="url(#cadgrid)" />

    <!-- Minor Contours -->
    <path d="M 10 22 Q 110 8, 210 24 T 350 18" fill="none"
          stroke="{html.escape(style.minor_color)}"
          stroke-width="{style.minor_width}"
          stroke-linecap="round" {minor_dash} />
    <path d="M 10 86 Q 130 72, 240 88 T 350 80" fill="none"
          stroke="{html.escape(style.minor_color)}"
          stroke-width="{style.minor_width}"
          stroke-linecap="round" {minor_dash} />

    <!-- Major Contour -->
    <path d="M 10 54 Q 115 36, 215 56 T 350 48" fill="none"
          stroke="{html.escape(style.major_color)}"
          stroke-width="{style.major_width}"
          stroke-linecap="round" {major_dash} />

    <!-- Contour Label Sample -->
    {"" if not style.show_labels else f'''
    <text x="176" y="49"
          text-anchor="middle"
          dominant-baseline="central"
          transform="rotate(-4 176 49)"
          font-family="ui-monospace, SFMono-Regular, Consolas, monospace"
          font-size="{font_px:.1f}"
          font-weight="700"
          fill="{html.escape(style.label_color)}"
          {halo_attr}>{lbl_text}</text>
    '''}

    <!-- Legend Callouts -->
    <text x="14" y="13" font-size="9" font-family="sans-serif" fill="{title_col}">Minor ({style.minor_line_style})</text>
    <text x="14" y="42" font-size="9" font-family="sans-serif" fill="{html.escape(style.major_color)}" font-weight="600">Major ({style.major_line_style})</text>
  </svg>
</div>
"""


def build_dem_overlay_image(
    dem: DEMFetchResult, mode: str = "Hillshade + Terrain Tint"
) -> tuple[np.ndarray, list[list[float]]]:
    """Build a crisp EPSG:4326 RGBA image overlay and [[south, west], [north, east]] bounds."""
    min_lon, min_lat, max_lon, max_lat = dem.bounds_wgs84
    target_w = 512
    aspect = (max_lat - min_lat) / max(max_lon - min_lon, 1e-6)
    target_h = max(64, min(768, int(round(target_w * aspect))))

    wgs_transform = from_bounds(min_lon, min_lat, max_lon, max_lat, target_w, target_h)
    elev_wgs = np.full((target_h, target_w), np.nan, dtype=np.float32)
    reproject(
        source=dem.elevation,
        destination=elev_wgs,
        src_transform=dem.transform,
        src_crs=f"EPSG:{dem.crs_epsg}",
        src_nodata=np.nan,
        dst_transform=wgs_transform,
        dst_crs="EPSG:4326",
        dst_nodata=np.nan,
        resampling=Resampling.bilinear,
    )

    inside_mask = ~geometry_mask(
        [dem.aoi_wgs84],
        out_shape=(target_h, target_w),
        transform=wgs_transform,
        invert=False,
        all_touched=True,
    )
    valid = inside_mask & ~np.isnan(elev_wgs)

    rgba = np.zeros((target_h, target_w, 4), dtype=np.uint8)
    if not np.any(valid):
        return rgba, [[min_lat, min_lon], [max_lat, max_lon]]

    # Local hillshade in WGS84 overlay resolution
    from src.dem_fetcher import compute_hillshade

    mid_lat = 0.5 * (min_lat + max_lat)
    approx_px_m = max(
        ((max_lon - min_lon) * 111_320.0 * math.cos(math.radians(mid_lat))) / target_w,
        2.0,
    )
    hs = compute_hillshade(elev_wgs, pixel_size_m=approx_px_m).astype(np.float32) / 255.0

    vmin = float(np.nanpercentile(elev_wgs[valid], 2))
    vmax = float(np.nanpercentile(elev_wgs[valid], 98))
    span = max(vmax - vmin, 1.0)
    norm_e = np.clip((elev_wgs - vmin) / span, 0.0, 1.0)

    if mode == "Hillshade Only":
        gray = np.clip(hs * 255.0, 0, 255).astype(np.uint8)
        rgba[..., 0] = gray
        rgba[..., 1] = gray
        rgba[..., 2] = gray
        rgba[..., 3] = np.where(valid, 145, 0)
    else:
        cmap = plt.get_cmap("terrain")
        colored = cmap(np.nan_to_num(norm_e, nan=0.0))  # (H, W, 4) float 0..1
        shade_boost = 0.55 + 0.65 * hs[..., None]
        rgb = np.clip(colored[..., :3] * shade_boost * 255.0, 0, 255).astype(np.uint8)
        rgba[..., :3] = rgb
        rgba[..., 3] = np.where(valid, 155, 0)

    return rgba, [[min_lat, min_lon], [max_lat, max_lon]]


def render_cad_preview_png(
    result: ContourResult,
    style: ContourStyleConfig,
    dark_mode: bool = True,
) -> bytes:
    """Render a CAD Model-Space / QGIS Layout preview PNG with contours, labels, and scale bar."""
    bg_color = "#080E1A" if dark_mode else "#FFFFFF"
    axes_bg = "#0B1220" if dark_mode else "#F8FAFC"
    fg_color = "#CBD5E1" if dark_mode else "#1E293B"
    grid_color = "#1E293B" if dark_mode else "#CBD5E1"
    aoi_color = "#22D3EE" if dark_mode else "#0284C7"

    fig, ax = plt.subplots(figsize=(10.5, 7.2), dpi=160)
    fig.patch.set_facecolor(bg_color)
    ax.set_facecolor(axes_bg)

    # Minor contours
    minor_gdf = result.contours_gdf[result.contours_gdf["IS_MAJOR"] == 0]
    if not minor_gdf.empty:
        minor_segs = [np.asarray(g.coords)[:, :2] for g in minor_gdf.geometry if g is not None]
        lc_minor = LineCollection(
            minor_segs,
            colors=style.minor_color,
            linewidths=max(0.4, style.minor_width * 0.75),
            linestyles="dashed" if style.minor_line_style == "Dashed" else "solid",
            alpha=0.88,
            zorder=2,
        )
        ax.add_collection(lc_minor)

    # Major contours
    major_gdf = result.contours_gdf[result.contours_gdf["IS_MAJOR"] == 1]
    if not major_gdf.empty:
        major_segs = [np.asarray(g.coords)[:, :2] for g in major_gdf.geometry if g is not None]
        lc_major = LineCollection(
            major_segs,
            colors=style.major_color,
            linewidths=max(0.8, style.major_width * 0.85),
            linestyles="dashed" if style.major_line_style == "Dashed" else "solid",
            alpha=0.98,
            zorder=3,
        )
        ax.add_collection(lc_major)

    # AOI Boundary
    for geom in result.aoi_projected_gdf.geometry:
        if geom is None or geom.is_empty:
            continue
        polys = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
        for poly in polys:
            xs, ys = poly.exterior.xy
            ax.plot(xs, ys, color=aoi_color, linewidth=1.3, linestyle="--", zorder=4)

    # Labels
    if style.show_labels and not result.labels_gdf.empty:
        pe = (
            [patheffects.withStroke(linewidth=2.8, foreground=style.label_halo_color)]
            if style.label_halo
            else None
        )
        for _, row in result.labels_gdf.iterrows():
            pt = row.geometry
            if pt is None or pt.is_empty:
                continue
            ax.text(
                pt.x,
                pt.y,
                str(row["TEXT"]),
                color=style.label_color,
                fontsize=max(6.0, min(14.0, style.label_font_size * 0.9)),
                fontweight="bold",
                fontfamily="monospace",
                ha="center",
                va="center",
                rotation=float(row["ANGLE"]),
                rotation_mode="anchor",
                path_effects=pe,
                zorder=5,
            )

    minx, miny, maxx, maxy = result.aoi_projected_gdf.total_bounds
    span_x = max(maxx - minx, 1e-6)
    span_y = max(maxy - miny, 1e-6)
    ax.set_xlim(minx - span_x * 0.05, maxx + span_x * 0.05)
    ax.set_ylim(miny - span_y * 0.05, maxy + span_y * 0.05)
    ax.set_aspect("equal", adjustable="box")

    ax.grid(True, color=grid_color, linestyle=":", linewidth=0.75, alpha=0.85, zorder=1)
    ax.tick_params(colors=fg_color, labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor(grid_color)

    crs_unit_lbl = "Lon (°)" if result.crs_epsg == 4326 else "Easting (m)"
    crs_y_lbl = "Lat (°)" if result.crs_epsg == 4326 else "Northing (m)"
    ax.set_xlabel(f"{crs_unit_lbl}  •  EPSG:{result.crs_epsg}", color=fg_color, fontsize=8.5)
    ax.set_ylabel(crs_y_lbl, color=fg_color, fontsize=8.5)

    unit_short = "m" if result.units == "Meters" else "ft"
    ax.set_title(
        f"CAD / Vector Model Preview  |  {result.source_name}  |  "
        f"Minor: {result.minor_interval:g}{unit_short}  •  Major: {result.major_interval:g}{unit_short}",
        color=fg_color,
        fontsize=10,
        fontweight="bold",
        pad=10,
    )

    # North Arrow (top-right inside axes)
    ax.annotate(
        "N",
        xy=(0.96, 0.94),
        xytext=(0.96, 0.85),
        xycoords="axes fraction",
        textcoords="axes fraction",
        ha="center",
        va="center",
        color=aoi_color,
        fontsize=10,
        fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color=aoi_color, lw=1.8),
        zorder=6,
    )

    # Simple Scale Bar (bottom-left inside axes) for projected meters
    if result.crs_epsg != 4326:
        raw_bar = span_x * 0.2
        nice_bars = [50, 100, 200, 250, 500, 1000, 2000, 2500, 5000]
        bar_m = min(nice_bars, key=lambda b: abs(b - raw_bar))
        bx0 = minx + span_x * 0.03
        by0 = miny - span_y * 0.015
        ax.plot([bx0, bx0 + bar_m], [by0, by0], color=fg_color, lw=3.0, zorder=6)
        bar_lbl = f"{bar_m // 1000} km" if bar_m >= 1000 else f"{bar_m} m"
        ax.text(
            bx0 + bar_m * 0.5,
            by0 + span_y * 0.015,
            bar_lbl,
            color=fg_color,
            fontsize=8,
            fontweight="bold",
            ha="center",
            va="bottom",
            zorder=6,
        )

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, facecolor=bg_color)
    plt.close(fig)
    return buf.getvalue()
