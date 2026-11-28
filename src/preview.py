"""QGIS/CAD vector previews, terrain profiles, slope stats, and Folium overlays."""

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

_METERS_TO_FEET = 3.280839895013123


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

    label_svg = ""
    if style.show_labels:
        label_svg = (
            f'<text x="176" y="46" text-anchor="middle" dominant-baseline="central" '
            f'transform="rotate(-4 176 46)" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" '
            f'font-size="{font_px:.1f}" font-weight="700" fill="{html.escape(style.label_color)}" '
            f'{halo_attr}>{lbl_text}</text>'
        )

    return "".join(
        [
            f'<div style="background:{bg};border:1px solid {border_col};border-radius:10px;padding:9px 11px 8px 11px;margin:4px 0 8px 0;">',
            f'<div style="font-size:10.5px;font-weight:600;color:{title_col};letter-spacing:0.06em;text-transform:uppercase;margin-bottom:5px;">Live Line &amp; Label Style Preview</div>',
            f'<svg viewBox="0 0 360 100" width="100%" height="90" xmlns="http://www.w3.org/2000/svg" style="display:block;border-radius:6px;background:{bg};">',
            '<defs>',
            '<pattern id="cadgrid" width="24" height="24" patternUnits="userSpaceOnUse">',
            f'<path d="M 24 0 L 0 0 0 24" fill="none" stroke="{grid_col}" stroke-width="1"/>',
            '</pattern>',
            '</defs>',
            '<rect width="360" height="100" fill="url(#cadgrid)" />',
            f'<path d="M 10 20 Q 110 7, 210 22 T 350 17" fill="none" stroke="{html.escape(style.minor_color)}" stroke-width="{style.minor_width}" stroke-linecap="round" {minor_dash} />',
            f'<path d="M 10 82 Q 130 69, 240 84 T 350 77" fill="none" stroke="{html.escape(style.minor_color)}" stroke-width="{style.minor_width}" stroke-linecap="round" {minor_dash} />',
            f'<path d="M 10 51 Q 115 34, 215 53 T 350 45" fill="none" stroke="{html.escape(style.major_color)}" stroke-width="{style.major_width}" stroke-linecap="round" {major_dash} />',
            label_svg,
            f'<text x="14" y="12" font-size="9" font-family="sans-serif" fill="{title_col}">Minor ({style.minor_line_style})</text>',
            f'<text x="14" y="40" font-size="9" font-family="sans-serif" fill="{html.escape(style.major_color)}" font-weight="600">Major ({style.major_line_style})</text>',
            '</svg>',
            '</div>',
        ]
    )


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
        colored = cmap(np.nan_to_num(norm_e, nan=0.0))
        shade_boost = 0.55 + 0.65 * hs[..., None]
        rgb = np.clip(colored[..., :3] * shade_boost * 255.0, 0, 255).astype(np.uint8)
        rgba[..., :3] = rgb
        rgba[..., 3] = np.where(valid, 155, 0)

    return rgba, [[min_lat, min_lon], [max_lat, max_lon]]


def compute_terrain_slope_stats(dem: DEMFetchResult) -> dict[str, float]:
    """Compute slope statistics (degrees) strictly inside the AOI."""
    elev = dem.elevation.astype(np.float32)
    valid = ~np.isnan(elev)
    if not np.any(valid):
        return {"mean_slope_deg": 0.0, "max_slope_deg": 0.0, "p95_slope_deg": 0.0, "steep_pct": 0.0}

    filled = np.where(valid, elev, float(np.nanmedian(elev)))
    spacing = max(float(dem.pixel_size_m), 1.0)
    dy, dx = np.gradient(filled, spacing, spacing)
    slope_deg = np.rad2deg(np.arctan(np.hypot(dx, dy)))

    inside_mask = ~geometry_mask(
        [dem.aoi_projected],
        out_shape=elev.shape,
        transform=dem.transform,
        invert=False,
        all_touched=True,
    )
    vals = slope_deg[inside_mask & valid]
    if vals.size == 0:
        vals = slope_deg[valid]

    return {
        "mean_slope_deg": float(np.mean(vals)),
        "max_slope_deg": float(np.max(vals)),
        "p95_slope_deg": float(np.percentile(vals, 95)),
        "steep_pct": float(np.mean(vals >= 15.0) * 100.0),
    }


def render_cad_preview_png(
    result: ContourResult,
    style: ContourStyleConfig,
    dark_mode: bool = True,
    dem: DEMFetchResult | None = None,
    render_mode: str | None = None,
) -> bytes:
    """Render CAD Model-Space, Paper Layout, or Shaded-Relief Contour preview PNG."""
    mode = render_mode or ("Dark AutoCAD Model-Space" if dark_mode else "Light Paper Print Layout")
    is_dark = mode != "Light Paper Print Layout"

    bg_color = "#080E1A" if is_dark else "#FFFFFF"
    axes_bg = "#0B1220" if is_dark else "#F8FAFC"
    fg_color = "#CBD5E1" if is_dark else "#1E293B"
    grid_color = "#1E293B" if is_dark else "#CBD5E1"
    aoi_color = "#22D3EE" if is_dark else "#0284C7"

    fig, ax = plt.subplots(figsize=(10.5, 7.2), dpi=160)
    fig.patch.set_facecolor(bg_color)
    ax.set_facecolor(axes_bg)

    # Optional Shaded Relief Background inside AOI
    if mode == "Shaded Relief + Contours" and dem is not None:
        rows, cols = dem.elevation.shape
        t = dem.transform
        extent = [t.c, t.c + cols * t.a, t.f + rows * t.e, t.f]
        inside_mask = ~geometry_mask(
            [dem.aoi_projected],
            out_shape=(rows, cols),
            transform=t,
            invert=False,
            all_touched=True,
        )
        valid = inside_mask & ~np.isnan(dem.elevation)
        if np.any(valid):
            vmin = float(np.nanpercentile(dem.elevation[valid], 2))
            vmax = float(np.nanpercentile(dem.elevation[valid], 98))
            span = max(vmax - vmin, 1.0)
            norm_e = np.clip((dem.elevation - vmin) / span, 0.0, 1.0)
            hs = dem.hillshade.astype(np.float32) / 255.0
            cmap = plt.get_cmap("terrain")
            colored = cmap(np.nan_to_num(norm_e, nan=0.0))
            shade_boost = 0.55 + 0.65 * hs[..., None]
            rgba = np.zeros((rows, cols, 4), dtype=np.float32)
            rgba[..., :3] = np.clip(colored[..., :3] * shade_boost, 0.0, 1.0)
            rgba[..., 3] = np.where(valid, 0.78, 0.0)
            ax.imshow(rgba, extent=extent, origin="upper", interpolation="bilinear", zorder=1.5)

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
        f"{mode}  |  {result.source_name}  |  "
        f"Minor: {result.minor_interval:g}{unit_short}  •  Major: {result.major_interval:g}{unit_short}",
        color=fg_color,
        fontsize=10,
        fontweight="bold",
        pad=10,
    )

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


def render_elevation_profile_png(
    dem: DEMFetchResult,
    style: ContourStyleConfig,
    dark_mode: bool = True,
) -> bytes:
    """Render West->East and South->North centerline terrain elevation cross-sections."""
    bg = "#080E1A" if dark_mode else "#FFFFFF"
    axes_bg = "#0B1220" if dark_mode else "#F8FAFC"
    fg = "#CBD5E1" if dark_mode else "#1E293B"
    grid_c = "#1E293B" if dark_mode else "#CBD5E1"

    factor = _METERS_TO_FEET if style.units == "Feet" else 1.0
    unit_short = "m" if style.units == "Meters" else "ft"

    elev = dem.elevation.astype(np.float32) * factor
    rows, cols = elev.shape
    mid_r = rows // 2
    mid_c = cols // 2

    we_prof = elev[mid_r, :]
    sn_prof = elev[::-1, mid_c]  # South -> North

    dist_we_km = np.arange(cols) * dem.pixel_size_m / 1000.0
    dist_sn_km = np.arange(rows) * dem.pixel_size_m / 1000.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.0), dpi=150, sharey=True)
    fig.patch.set_facecolor(bg)

    for ax, xs, ys, title, col in (
        (ax1, dist_we_km, we_prof, "West → East Centerline Profile", style.major_color),
        (ax2, dist_sn_km, sn_prof, "South → North Centerline Profile", style.minor_color),
    ):
        ax.set_facecolor(axes_bg)
        valid = ~np.isnan(ys)
        if np.any(valid):
            baseline = float(np.nanmin(ys[valid])) - max(2.0, (float(np.nanmax(ys[valid])) - float(np.nanmin(ys[valid]))) * 0.08)
            ax.plot(xs[valid], ys[valid], color=col, linewidth=2.0)
            ax.fill_between(xs[valid], baseline, ys[valid], color=col, alpha=0.18)
        ax.set_title(title, color=fg, fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Distance (km)", color=fg, fontsize=8)
        ax.grid(True, color=grid_c, linestyle=":", linewidth=0.7, alpha=0.8)
        ax.tick_params(colors=fg, labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor(grid_c)

    ax1.set_ylabel(f"Elevation ({unit_short})", color=fg, fontsize=8.5)
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, facecolor=bg)
    plt.close(fig)
    return buf.getvalue()
