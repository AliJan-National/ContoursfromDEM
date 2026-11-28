"""Contour extraction, Chaikin/Gaussian smoothing, noise cleanup, and smart labeling."""

from __future__ import annotations

import math
from typing import Iterable

import contourpy
import geopandas as gpd
import numpy as np
from pyproj import CRS, Transformer
from rasterio.enums import Resampling
from rasterio.transform import Affine, from_bounds
from rasterio.warp import reproject
from scipy.ndimage import gaussian_filter
from shapely.geometry import GeometryCollection, LineString, MultiLineString, Point
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform as shapely_transform

from src.models import ContourResult, ContourStyleConfig, DEMFetchResult, UnitType

_METERS_TO_FEET = 3.280839895013123
_MAX_CONTOUR_LEVELS = 600

_SMOOTH_SIGMAS = {
    "Light": 0.85,
    "Medium": 1.35,
    "Strong": 2.1,
}

_NICE_INTERVALS = [0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 25.0, 50.0, 100.0, 200.0]


def suggest_contour_interval(
    min_elev_m: float, max_elev_m: float, units: UnitType = "Meters"
) -> tuple[float, int]:
    """Recommend a clean cartographic (minor_interval, major_every) for a DEM relief."""
    factor = _METERS_TO_FEET if units == "Feet" else 1.0
    relief = max((max_elev_m - min_elev_m) * factor, 1.0)
    raw = relief / 25.0
    minor = min(_NICE_INTERVALS, key=lambda val: abs(val - raw))
    if minor in (0.25, 2.0, 20.0, 200.0):
        major_every = 5
    elif minor in (25.0,):
        major_every = 4
    else:
        major_every = 5
    return float(minor), major_every


def format_elevation_label(
    elev: float, units: str, include_unit: bool = False
) -> str:
    """Format an elevation value cleanly without trailing .0 noise."""
    rounded = round(float(elev), 2)
    if abs(rounded - round(rounded)) < 1e-6:
        base = f"{int(round(rounded))}"
    else:
        base = f"{rounded:g}"
    if include_unit:
        suffix = " m" if units == "Meters" else " ft"
        return f"{base}{suffix}"
    return base


def _nan_safe_gaussian(grid: np.ndarray, sigma: float) -> np.ndarray:
    """Apply Gaussian smoothing without propagating NaN edges into valid terrain."""
    valid = ~np.isnan(grid)
    if not np.any(valid):
        return grid
    weights = valid.astype(np.float32)
    values = np.where(valid, grid, 0.0).astype(np.float32)
    num = gaussian_filter(values, sigma=sigma, mode="nearest")
    den = gaussian_filter(weights, sigma=sigma, mode="nearest")
    out = np.full_like(grid, np.nan, dtype=np.float32)
    mask = den > 1e-4
    out[mask] = num[mask] / den[mask]
    out[~valid] = np.nan
    return out


def _prepare_elevation_grid(
    dem: DEMFetchResult, style: ContourStyleConfig
) -> tuple[np.ndarray, Affine]:
    """Convert elevation units and apply optional terrain smoothing."""
    grid = dem.elevation.astype(np.float32, copy=True)
    if style.units == "Feet":
        grid = grid * np.float32(_METERS_TO_FEET)

    transform = dem.transform
    if not style.smoothing_enabled:
        return grid, transform

    rows, cols = grid.shape
    if max(rows, cols) <= 480:
        new_rows = rows * 2
        new_cols = cols * 2
        minx = transform.c
        maxy = transform.f
        maxx = transform.c + cols * transform.a
        miny = transform.f + rows * transform.e
        new_transform = from_bounds(minx, miny, maxx, maxy, new_cols, new_rows)
        upsampled = np.full((new_rows, new_cols), np.nan, dtype=np.float32)
        crs_str = f"EPSG:{dem.crs_epsg}"
        reproject(
            source=grid,
            destination=upsampled,
            src_transform=transform,
            src_crs=crs_str,
            src_nodata=np.nan,
            dst_transform=new_transform,
            dst_crs=crs_str,
            dst_nodata=np.nan,
            resampling=Resampling.cubic,
        )
        grid = upsampled
        transform = new_transform

    sigma = _SMOOTH_SIGMAS.get(style.smoothing_strength, 0.85)
    grid = _nan_safe_gaussian(grid, sigma=sigma)
    return grid, transform


def _chaikin_smooth_line(line: LineString, passes: int = 1) -> LineString:
    """Apply Chaikin corner-cutting while preserving open endpoints and closed loops."""
    coords = np.asarray(line.coords, dtype=np.float64)[:, :2]
    if len(coords) < 4 or passes < 1:
        return line

    is_closed = bool(np.allclose(coords[0], coords[-1], atol=1e-7))
    pts = coords[:-1] if is_closed else coords

    for _ in range(passes):
        if len(pts) < 3:
            break
        if is_closed:
            nxt = np.roll(pts, -1, axis=0)
            q = 0.75 * pts + 0.25 * nxt
            r = 0.25 * pts + 0.75 * nxt
            new_pts = np.empty((len(pts) * 2, 2), dtype=np.float64)
            new_pts[0::2] = q
            new_pts[1::2] = r
            pts = new_pts
        else:
            p0 = pts[:-1]
            p1 = pts[1:]
            q = 0.75 * p0 + 0.25 * p1
            r = 0.25 * p0 + 0.75 * p1
            inner = np.empty((len(p0) * 2, 2), dtype=np.float64)
            inner[0::2] = q
            inner[1::2] = r
            pts = np.vstack([pts[0:1], inner, pts[-1:]])

    if is_closed:
        pts = np.vstack([pts, pts[0:1]])
    return LineString(pts)


def _iter_clipped_linestrings(
    geom: BaseGeometry, min_length: float
) -> Iterable[LineString]:
    """Yield individual LineStrings from clipped geometries above min_length."""
    if geom.is_empty:
        return
    if isinstance(geom, LineString):
        if geom.length >= min_length and len(geom.coords) >= 2:
            yield geom
    elif isinstance(geom, (MultiLineString, GeometryCollection)):
        for sub in geom.geoms:
            yield from _iter_clipped_linestrings(sub, min_length=min_length)


def _attach_z(line: LineString, z_val: float) -> LineString:
    """Ensure every coordinate of a LineString has the exact constant Z elevation."""
    return LineString([(float(c[0]), float(c[1]), float(z_val)) for c in line.coords])


def _readable_tangent_angle(line: LineString, dist: float) -> float:
    """Compute tangent angle in degrees clamped to [-90, 90] for upright text."""
    total_len = line.length
    if total_len <= 0:
        return 0.0
    delta = min(total_len * 0.025, 18.0)
    d1 = max(0.0, dist - delta)
    d2 = min(total_len, dist + delta)
    if d2 <= d1:
        return 0.0
    p1 = line.interpolate(d1)
    p2 = line.interpolate(d2)
    dx = p2.x - p1.x
    dy = p2.y - p1.y
    if abs(dx) < 1e-12 and abs(dy) < 1e-12:
        return 0.0
    angle = math.degrees(math.atan2(dy, dx))
    if angle > 90.0:
        angle -= 180.0
    elif angle < -90.0:
        angle += 180.0
    return angle


def _straightness_score(line: LineString, dist: float, span: float) -> float:
    """Return local straightness score in [-1, 1]; higher means straighter arc."""
    total_len = line.length
    if total_len <= 0:
        return 0.0
    d0 = max(0.0, dist - span)
    d1 = dist
    d2 = min(total_len, dist + span)
    if d1 <= d0 or d2 <= d1:
        return 0.0
    p0 = line.interpolate(d0)
    p1 = line.interpolate(d1)
    p2 = line.interpolate(d2)
    v1x, v1y = p1.x - p0.x, p1.y - p0.y
    v2x, v2y = p2.x - p1.x, p2.y - p1.y
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    if n1 < 1e-12 or n2 < 1e-12:
        return 0.0
    return (v1x * v2x + v1y * v2y) / (n1 * n2)


def _pick_best_label_distances(
    line: LineString, spacing_eff: float, span: float
) -> list[float]:
    """Choose straightest candidate distances along a major contour line."""
    seg_len = float(line.length)
    n_labels = min(6, max(1, int(seg_len // spacing_eff)))
    win_width = seg_len / (n_labels + 1)
    chosen: list[float] = []
    for idx in range(1, n_labels + 1):
        center_d = seg_len * (idx / (n_labels + 1))
        # Search a small window around center_d for the straightest local placement
        offsets = (-0.22, -0.11, 0.0, 0.11, 0.22)
        best_d = center_d
        best_score = -2.0
        for off in offsets:
            cand_d = max(seg_len * 0.06, min(seg_len * 0.94, center_d + off * win_width))
            score = _straightness_score(line, cand_d, span=span)
            if score > best_score:
                best_score = score
                best_d = cand_d
        chosen.append(best_d)
    return chosen


def _reproject_gdf_preserve_z(
    gdf: gpd.GeoDataFrame, src_epsg: int, dst_epsg: int
) -> gpd.GeoDataFrame:
    """Reproject 2D/3D geometries while keeping original Z elevation values intact."""
    if gdf.empty:
        return gpd.GeoDataFrame(gdf.copy(), geometry=[], crs=f"EPSG:{dst_epsg}")
    if src_epsg == dst_epsg:
        out = gdf.copy()
        out.set_crs(epsg=dst_epsg, inplace=True, allow_override=True)
        return out

    transformer = Transformer.from_crs(
        f"EPSG:{src_epsg}", f"EPSG:{dst_epsg}", always_xy=True
    )

    def _fn(x, y, z=None):
        nx, ny = transformer.transform(x, y)
        if z is not None:
            return (nx, ny, z)
        return (nx, ny)

    reprojected_geoms = [shapely_transform(_fn, geom) for geom in gdf.geometry]
    out = gdf.copy()
    out["geometry"] = reprojected_geoms
    out = out.set_crs(epsg=dst_epsg, allow_override=True)
    return out


def generate_contours(
    dem: DEMFetchResult, style: ContourStyleConfig
) -> ContourResult:
    """Extract styled 3D Major/Minor contours and elevation label placements."""
    if style.minor_interval <= 0:
        raise ValueError("Minor contour interval must be greater than zero.")
    if style.major_every < 1:
        raise ValueError("Major contour frequency must be at least 1.")

    grid, transform = _prepare_elevation_grid(dem, style)
    rows, cols = grid.shape

    x_centers = transform.c + (np.arange(cols) + 0.5) * transform.a
    y_centers_desc = transform.f + (np.arange(rows) + 0.5) * transform.e
    y_centers = y_centers_desc[::-1]
    grid_asc = grid[::-1, :]

    valid_vals = grid_asc[~np.isnan(grid_asc)]
    if valid_vals.size == 0:
        raise RuntimeError("Elevation grid contains no valid data after processing.")

    unit_factor = _METERS_TO_FEET if style.units == "Feet" else 1.0
    min_disp = dem.min_elev_m * unit_factor
    max_disp = dem.max_elev_m * unit_factor
    relief_disp = max_disp - min_disp

    k_start = int(math.ceil(min_disp / style.minor_interval))
    k_end = int(math.floor(max_disp / style.minor_interval))
    if k_end < k_start:
        mid_k = int(round(0.5 * (min_disp + max_disp) / style.minor_interval))
        k_start = mid_k
        k_end = mid_k

    level_count = k_end - k_start + 1
    if level_count > _MAX_CONTOUR_LEVELS:
        suggested, _ = suggest_contour_interval(dem.min_elev_m, dem.max_elev_m, style.units)
        raise ValueError(
            f"Interval {style.minor_interval:g} {style.units} produces {level_count} contour levels "
            f"(relief {relief_disp:.1f} {style.units}), exceeding the safety limit of {_MAX_CONTOUR_LEVELS}. "
            f"Try an interval of >= {max(suggested, 1.0):g} {style.units}."
        )

    levels_k = list(range(k_start, k_end + 1))
    levels = [round(k * style.minor_interval, 6) for k in levels_k]

    cgen = contourpy.contour_generator(
        x=x_centers,
        y=y_centers,
        z=grid_asc,
        line_type=contourpy.LineType.Separate,
    )

    crs = CRS.from_epsg(dem.crs_epsg)
    is_geo = crs.is_geographic
    min_seg_len = 0.00005 if is_geo else max(dem.pixel_size_m * 0.4, 1.0)
    min_loop_len = (
        (style.min_contour_length_m / 111_000.0 if is_geo else style.min_contour_length_m)
        if style.min_contour_length_m > 0
        else 0.0
    )
    simplify_tol = (
        (style.simplify_tolerance_m / 111_000.0 if is_geo else style.simplify_tolerance_m)
        if style.simplify_tolerance_m > 0
        else (0.000002 if is_geo else 0.2)
    )
    chaikin_passes = 1 if style.smoothing_enabled else 0
    aoi_proj = dem.aoi_projected

    contour_records: list[dict] = []
    label_records: list[dict] = []
    placed_label_xy: list[tuple[float, float]] = []

    spacing_eff = (
        style.label_spacing_m / 111_000.0 if is_geo else max(style.label_spacing_m, 40.0)
    )
    min_label_line_len = spacing_eff * 0.42
    min_label_sep = max(spacing_eff * 0.35, 0.0012 if is_geo else 120.0)
    straight_span = 0.00025 if is_geo else max(dem.pixel_size_m * 1.2, 25.0)

    major_count = 0
    minor_count = 0
    total_len_units = 0.0
    unit_short = "m" if style.units == "Meters" else "ft"

    for k, elev in zip(levels_k, levels):
        is_major = (k % style.major_every) == 0
        ctype = "Major" if is_major else "Minor"
        line_color = style.major_color if is_major else style.minor_color
        line_width = style.major_width if is_major else style.minor_width
        line_style = style.major_line_style if is_major else style.minor_line_style
        label_txt = format_elevation_label(
            elev, style.units, include_unit=style.label_include_unit
        )

        raw_lines = cgen.lines(elev)
        for coords in raw_lines:
            if len(coords) < 2:
                continue
            raw_line = LineString(coords)
            clipped = raw_line.intersection(aoi_proj)
            for seg in _iter_clipped_linestrings(clipped, min_length=min_seg_len):
                # Filter out tiny noisy closed loops while preserving boundary-touching contours
                if min_loop_len > 0 and seg.is_ring and seg.length < min_loop_len:
                    continue

                if chaikin_passes > 0:
                    seg = _chaikin_smooth_line(seg, passes=chaikin_passes)
                if simplify_tol > 0:
                    simplified = seg.simplify(simplify_tol, preserve_topology=False)
                    if isinstance(simplified, LineString) and len(simplified.coords) >= 2:
                        seg = simplified

                seg_z = _attach_z(seg, elev)
                seg_len = float(seg.length)
                total_len_units += seg_len
                if is_major:
                    major_count += 1
                else:
                    minor_count += 1

                contour_records.append(
                    {
                        "ELEV": float(round(elev, 4)),
                        "TYPE": ctype,
                        "IS_MAJOR": 1 if is_major else 0,
                        "UNIT": unit_short,
                        "LABEL": label_txt,
                        "COLOR": line_color,
                        "WIDTH": float(line_width),
                        "LSTYLE": line_style,
                        "SOURCE": dem.source_key,
                        "geometry": seg_z,
                    }
                )

                if style.show_labels and is_major and seg_len >= min_label_line_len:
                    for dist in _pick_best_label_distances(seg, spacing_eff, straight_span):
                        pt = seg.interpolate(dist)
                        # Enforce 2D label collision separation
                        if any(
                            math.hypot(pt.x - px, pt.y - py) < min_label_sep
                            for px, py in placed_label_xy
                        ):
                            continue
                        placed_label_xy.append((pt.x, pt.y))
                        angle_deg = _readable_tangent_angle(seg, dist)
                        label_records.append(
                            {
                                "ELEV": float(round(elev, 4)),
                                "TEXT": label_txt,
                                "ANGLE": float(round(angle_deg, 2)),
                                "UNIT": unit_short,
                                "COLOR": style.label_color,
                                "geometry": Point(pt.x, pt.y, float(elev)),
                            }
                        )

    if not contour_records:
        raise RuntimeError(
            "No contour lines intersected the Area of Interest at this interval. "
            "Try reducing the Minor Contour Interval."
        )

    contours_gdf = gpd.GeoDataFrame(contour_records, crs=f"EPSG:{dem.crs_epsg}")
    contours_gdf["IS_MAJOR"] = contours_gdf["IS_MAJOR"].astype("int32")
    contours_wgs84_gdf = _reproject_gdf_preserve_z(contours_gdf, dem.crs_epsg, 4326)

    if label_records:
        labels_gdf = gpd.GeoDataFrame(label_records, crs=f"EPSG:{dem.crs_epsg}")
        labels_wgs84_gdf = _reproject_gdf_preserve_z(labels_gdf, dem.crs_epsg, 4326)
    else:
        labels_gdf = gpd.GeoDataFrame(
            columns=["ELEV", "TEXT", "ANGLE", "UNIT", "COLOR", "geometry"],
            geometry="geometry",
            crs=f"EPSG:{dem.crs_epsg}",
        )
        labels_wgs84_gdf = gpd.GeoDataFrame(
            columns=["ELEV", "TEXT", "ANGLE", "UNIT", "COLOR", "geometry"],
            geometry="geometry",
            crs="EPSG:4326",
        )

    aoi_projected_gdf = gpd.GeoDataFrame(
        [{"NAME": "AOI", "AREA_KM2": round(dem.area_km2, 4), "geometry": aoi_proj}],
        crs=f"EPSG:{dem.crs_epsg}",
    )
    aoi_wgs84_gdf = gpd.GeoDataFrame(
        [{"NAME": "AOI", "AREA_KM2": round(dem.area_km2, 4), "geometry": dem.aoi_wgs84}],
        crs="EPSG:4326",
    )

    if is_geo:
        from src.geometry import detect_utm_epsg

        c = dem.aoi_wgs84.centroid
        utm_epsg = detect_utm_epsg(c.x, c.y)
        total_len_km = float(contours_wgs84_gdf.to_crs(epsg=utm_epsg).geometry.length.sum() / 1000.0)
    else:
        total_len_km = float(total_len_units / 1000.0)

    return ContourResult(
        contours_gdf=contours_gdf,
        contours_wgs84_gdf=contours_wgs84_gdf,
        labels_gdf=labels_gdf,
        labels_wgs84_gdf=labels_wgs84_gdf,
        aoi_projected_gdf=aoi_projected_gdf,
        aoi_wgs84_gdf=aoi_wgs84_gdf,
        crs_epsg=dem.crs_epsg,
        units=style.units,
        minor_interval=style.minor_interval,
        major_interval=round(style.minor_interval * style.major_every, 4),
        major_count=major_count,
        minor_count=minor_count,
        total_length_km=total_len_km,
        min_elev_display=float(min_disp),
        max_elev_display=float(max_disp),
        relief_display=float(relief_disp),
        source_name=dem.source_name,
        metadata={
            "grid_shape": grid.shape,
            "smoothing": style.smoothing_enabled,
            "smoothing_strength": style.smoothing_strength if style.smoothing_enabled else "Off",
            "label_count": len(labels_gdf),
        },
    )
