"""Multi-source global DEM/DSM fetching, reprojection, clipping, and hillshading."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO

import numpy as np
import planetary_computer
import pystac_client
import rasterio
import requests
from PIL import Image
from pyproj import CRS
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.io import MemoryFile
from rasterio.transform import Affine, from_bounds
from rasterio.warp import calculate_default_transform, reproject
from scipy.ndimage import distance_transform_edt
from shapely.geometry.base import BaseGeometry

from src.geometry import geodesic_area_km2, reproject_geometry
from src.models import DEM_SOURCES, DEMFetchResult

_HTTP_TIMEOUT = 120
_MAX_OUTPUT_DIM = 1400  # Keeps memory safely below Streamlit Cloud limits
_WEBMERCATOR_ORIGIN = 20037508.342789244
_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
_OPENTOPO_URL = "https://portal.opentopography.org/API/globaldem"


def _fill_small_interior_voids(
    elevation: np.ndarray, max_gap_px: int = 4
) -> tuple[np.ndarray, int]:
    """Interpolate small interior NaN voids up to max_gap_px pixels away from valid data."""
    invalid = np.isnan(elevation)
    if not np.any(invalid) or np.all(invalid):
        return elevation, 0

    dists, indices = distance_transform_edt(
        invalid, return_distances=True, return_indices=True
    )
    fill_mask = invalid & (dists <= float(max_gap_px))
    filled_count = int(np.sum(fill_mask))
    if filled_count == 0:
        return elevation, 0

    out = elevation.copy()
    out[fill_mask] = elevation[indices[0][fill_mask], indices[1][fill_mask]]
    return out, filled_count


def compute_hillshade(
    elevation: np.ndarray,
    pixel_size_m: float,
    azimuth_deg: float = 315.0,
    altitude_deg: float = 45.0,
) -> np.ndarray:
    """Compute an 8-bit terrain hillshade array (0..255) from a 2D elevation grid."""
    if elevation.size == 0 or np.all(np.isnan(elevation)):
        return np.zeros_like(elevation, dtype=np.uint8)

    valid_mask = ~np.isnan(elevation)
    filled = elevation.copy()
    if not np.all(valid_mask):
        fill_val = float(np.nanmedian(elevation))
        filled[~valid_mask] = fill_val

    spacing = max(float(pixel_size_m), 1.0)
    dy, dx = np.gradient(filled, spacing, spacing)
    slope = np.pi / 2.0 - np.arctan(np.hypot(dx, dy))
    aspect = np.arctan2(-dx, dy)

    az_rad = np.deg2rad(azimuth_deg)
    alt_rad = np.deg2rad(altitude_deg)
    shaded = (
        np.sin(alt_rad) * np.sin(slope)
        + np.cos(alt_rad) * np.cos(slope) * np.cos(az_rad - aspect)
    )
    hs = np.clip((shaded + 1.0) * 0.5 * 255.0, 0, 255).astype(np.uint8)
    hs[~valid_mask] = 0
    return hs


def _build_target_grid(
    aoi_wgs84: BaseGeometry,
    target_epsg: int,
    native_res_m: float,
    pad_ratio: float = 0.06,
) -> tuple[Affine, int, int, float, BaseGeometry]:
    """Compute padded output grid dimensions and transform in target_epsg."""
    aoi_proj = reproject_geometry(aoi_wgs84, 4326, target_epsg)
    minx, miny, maxx, maxy = aoi_proj.bounds
    span_x = max(maxx - minx, 1e-6)
    span_y = max(maxy - miny, 1e-6)

    pad_x = span_x * pad_ratio
    pad_y = span_y * pad_ratio
    minx -= pad_x
    maxx += pad_x
    miny -= pad_y
    maxy += pad_y

    crs = CRS.from_epsg(target_epsg)
    if crs.is_geographic:
        # Approximate meters per degree for geographic output grid
        mid_lat = 0.5 * (miny + maxy)
        meters_per_deg_y = 111_320.0
        meters_per_deg_x = max(111_320.0 * math.cos(math.radians(mid_lat)), 10_000.0)
        res_x = native_res_m / meters_per_deg_x
        res_y = native_res_m / meters_per_deg_y
        width = max(16, int(math.ceil((maxx - minx) / res_x)))
        height = max(16, int(math.ceil((maxy - miny) / res_y)))
        if max(width, height) > _MAX_OUTPUT_DIM:
            scale = _MAX_OUTPUT_DIM / float(max(width, height))
            width = max(16, int(round(width * scale)))
            height = max(16, int(round(height * scale)))
        transform = from_bounds(minx, miny, maxx, maxy, width, height)
        approx_m = native_res_m * max(1.0, (maxx - minx) * meters_per_deg_x / width / native_res_m)
        return transform, width, height, approx_m, aoi_proj

    res = max(float(native_res_m), 1.0)
    width = max(16, int(math.ceil((maxx - minx) / res)))
    height = max(16, int(math.ceil((maxy - miny) / res)))
    if max(width, height) > _MAX_OUTPUT_DIM:
        scale = _MAX_OUTPUT_DIM / float(max(width, height))
        width = max(16, int(round(width * scale)))
        height = max(16, int(round(height * scale)))
        res = max((maxx - minx) / width, (maxy - miny) / height)

    transform = from_bounds(minx, miny, maxx, maxy, width, height)
    pixel_m = float((maxx - minx) / width)
    return transform, width, height, pixel_m, aoi_proj


def _mosaic_into_target(
    raster_urls_or_datasets: list[str | rasterio.DatasetReader],
    dst_crs: str,
    dst_transform: Affine,
    dst_width: int,
    dst_height: int,
    resampling: Resampling = Resampling.bilinear,
) -> tuple[np.ndarray, list[str]]:
    """Reproject one or more source rasters directly into a single target grid."""
    dst = np.full((dst_height, dst_width), np.nan, dtype=np.float32)
    warnings: list[str] = []
    loaded_any = False

    env_opts = {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.tiff,.vrt",
        "GDAL_HTTP_TIMEOUT": str(_HTTP_TIMEOUT),
        "GDAL_HTTP_MAX_RETRY": "4",
        "GDAL_HTTP_RETRY_DELAY": "2",
        "GDAL_HTTP_MULTIPLEX": "NO",
        "VSI_CACHE": "TRUE",
    }

    from rasterio.windows import from_bounds
    from rasterio.warp import transform_bounds

    dst_bounds = (
        dst_transform.c,
        dst_transform.f + dst_height * dst_transform.e,
        dst_transform.c + dst_width * dst_transform.a,
        dst_transform.f,
    )

    with rasterio.Env(**env_opts):
        for item in raster_urls_or_datasets:
            try:
                if isinstance(item, str):
                    with rasterio.open(item) as src:
                        src_bounds_req = transform_bounds(dst_crs, src.crs, *dst_bounds)
                        win = from_bounds(*src_bounds_req, transform=src.transform)
                        # Pad window by 2 pixels to avoid edge interpolation holes
                        win = win.round_offsets().round_lengths()
                        win = rasterio.windows.Window(
                            col_off=max(0, win.col_off - 2),
                            row_off=max(0, win.row_off - 2),
                            width=min(src.width - max(0, win.col_off - 2), win.width + 4),
                            height=min(src.height - max(0, win.row_off - 2), win.height + 4),
                        )
                        if win.width <= 0 or win.height <= 0:
                            continue
                        src_arr = src.read(1, window=win).astype(np.float32)
                        src_win_transform = src.window_transform(win)
                        if src.nodata is not None and not np.isnan(src.nodata):
                            src_arr[src_arr == src.nodata] = np.nan
                        loaded_any = True
                        tmp = np.full((dst_height, dst_width), np.nan, dtype=np.float32)
                        reproject(
                            source=src_arr,
                            destination=tmp,
                            src_transform=src_win_transform,
                            src_crs=src.crs,
                            src_nodata=np.nan,
                            dst_transform=dst_transform,
                            dst_crs=dst_crs,
                            dst_nodata=np.nan,
                            resampling=resampling,
                        )
                        valid = ~np.isnan(tmp)
                        fill_mask = np.isnan(dst) & valid
                        dst[fill_mask] = tmp[fill_mask]
                else:
                    src = item
                    loaded_any = True
                    tmp = np.full((dst_height, dst_width), np.nan, dtype=np.float32)
                    reproject(
                        source=rasterio.band(src, 1),
                        destination=tmp,
                        src_transform=src.transform,
                        src_crs=src.crs,
                        src_nodata=src.nodata,
                        dst_transform=dst_transform,
                        dst_crs=dst_crs,
                        dst_nodata=np.nan,
                        resampling=resampling,
                    )
                    valid = ~np.isnan(tmp)
                    fill_mask = np.isnan(dst) & valid
                    dst[fill_mask] = tmp[fill_mask]
            except rasterio.errors.RasterioIOError as exc:
                warnings.append(f"Skipped missing/unreachable tile ({exc}).")

    if not loaded_any or np.all(np.isnan(dst)):
        raise RuntimeError(
            "No valid elevation pixels were found for this Area of Interest in the selected dataset."
        )
    return dst, warnings


def _copernicus_tile_urls(
    bounds_wgs84: tuple[float, float, float, float], resolution_arcsec: int
) -> list[str]:
    """Generate AWS Open Data COG URLs for Copernicus GLO-30 (10) or GLO-90 (30)."""
    minx, miny, maxx, maxy = bounds_wgs84
    lon_start = math.floor(minx)
    lon_end = math.floor(maxx - 1e-9) if maxx > lon_start else lon_start
    lat_start = math.floor(miny)
    lat_end = math.floor(maxy - 1e-9) if maxy > lat_start else lat_start

    bucket = (
        "https://copernicus-dem-30m.s3.amazonaws.com"
        if resolution_arcsec == 10
        else "https://copernicus-dem-90m.s3.amazonaws.com"
    )
    urls: list[str] = []
    for lat in range(lat_start, lat_end + 1):
        ns = f"N{abs(lat):02d}" if lat >= 0 else f"S{abs(lat):02d}"
        for lon in range(lon_start, lon_end + 1):
            ew = f"E{abs(lon):03d}" if lon >= 0 else f"W{abs(lon):03d}"
            tile_id = f"Copernicus_DSM_COG_{resolution_arcsec}_{ns}_00_{ew}_00_DEM"
            urls.append(f"{bucket}/{tile_id}/{tile_id}.tif")
    return urls


def _lonlat_to_tile(lon: float, lat: float, zoom: int) -> tuple[int, int]:
    """Convert WGS84 lon/lat to Slippy Map tile coordinates at zoom."""
    lat_clamped = max(-85.0511, min(85.0511, lat))
    lat_rad = math.radians(lat_clamped)
    n = 2**zoom
    x = int((lon + 180.0) / 360.0 * n)
    y = int(
        (1.0 - math.log(math.tan(lat_rad) + 1.0 / math.cos(lat_rad)) / math.pi)
        / 2.0
        * n
    )
    x = max(0, min(n - 1, x))
    y = max(0, min(n - 1, y))
    return x, y


def _fetch_aws_terrarium(
    bounds_wgs84: tuple[float, float, float, float],
    dst_crs: str,
    dst_transform: Affine,
    dst_width: int,
    dst_height: int,
) -> tuple[np.ndarray, list[str]]:
    """Fetch AWS Terrain Tiles (Terrarium PNGs), decode to float32, and reproject."""
    minx, miny, maxx, maxy = bounds_wgs84
    selected_zoom = 12
    x0 = x1 = y0 = y1 = 0
    for z in (15, 14, 13, 12, 11):
        tx0, ty1 = _lonlat_to_tile(minx, miny, z)
        tx1, ty0 = _lonlat_to_tile(maxx, maxy, z)
        count = (tx1 - tx0 + 1) * (ty1 - ty0 + 1)
        if count <= 36 or z == 11:
            selected_zoom = z
            x0, x1, y0, y1 = tx0, tx1, ty0, ty1
            break

    tile_size = 256
    nx = x1 - x0 + 1
    ny = y1 - y0 + 1
    mosaic = np.full((ny * tile_size, nx * tile_size), np.nan, dtype=np.float32)

    session = requests.Session()

    def _download_tile(tx: int, ty: int) -> tuple[int, int, np.ndarray]:
        url = f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{selected_zoom}/{tx}/{ty}.png"
        resp = session.get(url, timeout=_HTTP_TIMEOUT)
        resp.raise_for_status()
        img = Image.open(BytesIO(resp.content)).convert("RGB")
        rgb = np.asarray(img, dtype=np.float32)
        elev = (rgb[:, :, 0] * 256.0 + rgb[:, :, 1] + rgb[:, :, 2] / 256.0) - 32768.0
        return tx, ty, elev

    tasks = [(tx, ty) for ty in range(y0, y1 + 1) for tx in range(x0, x1 + 1)]
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(_download_tile, tx, ty): (tx, ty) for tx, ty in tasks}
        for fut in as_completed(futures):
            try:
                tx, ty, tile_elev = fut.result()
                col_off = (tx - x0) * tile_size
                row_off = (ty - y0) * tile_size
                mosaic[row_off : row_off + tile_size, col_off : col_off + tile_size] = tile_elev
            except Exception as exc:
                errors.append(f"Terrarium tile failed: {exc}")

    if np.all(np.isnan(mosaic)):
        raise RuntimeError("Failed to download AWS Terrain Tiles for this area.")

    world_span = 2.0 * _WEBMERCATOR_ORIGIN
    res_3857 = world_span / (tile_size * (2**selected_zoom))
    src_minx = -_WEBMERCATOR_ORIGIN + x0 * tile_size * res_3857
    src_maxy = _WEBMERCATOR_ORIGIN - y0 * tile_size * res_3857
    src_transform = Affine(res_3857, 0.0, src_minx, 0.0, -res_3857, src_maxy)

    dst = np.full((dst_height, dst_width), np.nan, dtype=np.float32)
    reproject(
        source=mosaic,
        destination=dst,
        src_transform=src_transform,
        src_crs="EPSG:3857",
        src_nodata=np.nan,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        dst_nodata=np.nan,
        resampling=Resampling.bilinear,
    )
    warnings = [f"Streamed AWS Terrain Tiles at Zoom {selected_zoom} (~{res_3857:.1f} m WebMercator grid)."]
    if errors:
        warnings.append(f"{len(errors)} tile request(s) failed during download.")
    return dst, warnings


def _fetch_planetary_computer_stac(
    collection: str,
    asset_key: str,
    bounds_wgs84: tuple[float, float, float, float],
    dst_crs: str,
    dst_transform: Affine,
    dst_width: int,
    dst_height: int,
) -> tuple[np.ndarray, list[str]]:
    """Query Microsoft Planetary Computer STAC and stream COG assets."""
    catalog = pystac_client.Client.open(
        _STAC_URL,
        modifier=planetary_computer.sign_inplace,
    )
    minx, miny, maxx, maxy = bounds_wgs84
    pad = 0.005
    search = catalog.search(
        collections=[collection],
        bbox=[minx - pad, miny - pad, maxx + pad, maxy + pad],
        max_items=24,
    )
    items = list(search.items())
    if not items:
        raise RuntimeError(
            f"No '{collection}' tiles intersect this location. Choose a different DEM source."
        )

    # For 3DEP seamless, prefer higher-resolution 10m (1/3 arc-sec) items first
    if collection == "3dep-seamless":
        items.sort(
            key=lambda it: (
                0 if "13" in it.id or it.properties.get("gsd", 99) <= 12 else 1,
                it.properties.get("gsd", 99),
            )
        )

    urls: list[str] = []
    for item in items:
        asset = item.assets.get(asset_key)
        if asset and asset.href:
            urls.append(asset.href)

    if not urls:
        raise RuntimeError(f"STAC items returned for '{collection}' lacked asset '{asset_key}'.")

    return _mosaic_into_target(
        urls, dst_crs=dst_crs, dst_transform=dst_transform, dst_width=dst_width, dst_height=dst_height
    )


def _fetch_opentopography(
    demtype: str,
    api_key: str,
    bounds_wgs84: tuple[float, float, float, float],
    dst_crs: str,
    dst_transform: Affine,
    dst_width: int,
    dst_height: int,
) -> tuple[np.ndarray, list[str]]:
    """Fetch a clipped GeoTIFF directly from OpenTopography Global DEM API."""
    if not api_key.strip():
        raise ValueError("An OpenTopography API key is required for the OpenTopography source.")

    minx, miny, maxx, maxy = bounds_wgs84
    pad = 0.002
    params = {
        "demtype": demtype,
        "south": max(-89.9, miny - pad),
        "north": min(89.9, maxy + pad),
        "west": max(-179.99, minx - pad),
        "east": min(179.99, maxx + pad),
        "outputFormat": "GTiff",
        "API_Key": api_key.strip(),
    }
    resp = requests.get(_OPENTOPO_URL, params=params, timeout=60)
    if resp.status_code != 200:
        raise RuntimeError(
            f"OpenTopography API returned HTTP {resp.status_code}: {resp.text[:250]}"
        )

    with MemoryFile(resp.content) as memfile:
        with memfile.open() as src:
            return _mosaic_into_target(
                [src],
                dst_crs=dst_crs,
                dst_transform=dst_transform,
                dst_width=dst_width,
                dst_height=dst_height,
            )


def _fetch_custom_geotiff(
    tiff_bytes: bytes,
    aoi_wgs84: BaseGeometry,
    target_epsg: int,
    use_raster_extent: bool = False,
) -> tuple[np.ndarray, Affine, int, float, BaseGeometry, BaseGeometry, list[str]]:
    """Load an uploaded local GeoTIFF DEM/DSM and clip/reproject to the AOI."""
    warnings: list[str] = []
    with MemoryFile(tiff_bytes) as memfile:
        with memfile.open() as src:
            if src.crs is None:
                raise ValueError("Uploaded GeoTIFF has no coordinate system (CRS) defined.")

            src_bounds = src.bounds
            from shapely.geometry import box

            src_box = box(src_bounds.left, src_bounds.bottom, src_bounds.right, src_bounds.top)
            src_epsg = src.crs.to_epsg()
            if src_epsg is None:
                # Reproject bounds via rasterio transform_bounds
                from rasterio.warp import transform_bounds

                w_minx, w_miny, w_maxx, w_maxy = transform_bounds(
                    src.crs, "EPSG:4326", *src_bounds
                )
                raster_box_wgs84 = box(w_minx, w_miny, w_maxx, w_maxy)
            else:
                raster_box_wgs84 = reproject_geometry(src_box, src_epsg, 4326)

            if use_raster_extent:
                effective_aoi_wgs84 = raster_box_wgs84
            else:
                if not aoi_wgs84.intersects(raster_box_wgs84):
                    raise ValueError(
                        "Drawn AOI does not overlap the uploaded GeoTIFF extent. "
                        "Enable 'Use uploaded raster full extent' or draw over the raster."
                    )
                effective_aoi_wgs84 = aoi_wgs84.intersection(raster_box_wgs84)

            # Estimate native pixel size in meters
            if src.crs.is_geographic:
                native_m = max(abs(src.res[0]) * 111_000.0, 2.0)
            else:
                native_m = max(float(min(abs(src.res[0]), abs(src.res[1]))), 1.0)

            dst_transform, dst_width, dst_height, pixel_m, aoi_proj = _build_target_grid(
                effective_aoi_wgs84, target_epsg, native_m
            )
            dst_crs = f"EPSG:{target_epsg}"
            arr, warn = _mosaic_into_target(
                [src],
                dst_crs=dst_crs,
                dst_transform=dst_transform,
                dst_width=dst_width,
                dst_height=dst_height,
            )
            warnings.extend(warn)
            if pixel_m > native_m * 1.15:
                warnings.append(
                    f"Downsampled uploaded raster from ~{native_m:.1f} m to {pixel_m:.1f} m to fit cloud memory limits."
                )
            return arr, dst_transform, dst_width, pixel_m, effective_aoi_wgs84, aoi_proj, warnings


def fetch_dem_for_aoi(
    source_key: str,
    aoi_wgs84: BaseGeometry,
    target_epsg: int,
    crs_label: str,
    opentopo_demtype: str = "COP30",
    opentopo_api_key: str = "",
    custom_tiff_bytes: bytes | None = None,
    use_custom_full_extent: bool = False,
) -> DEMFetchResult:
    """Fetch, reproject, and compute hillshade & terrain stats for an AOI."""
    if source_key not in DEM_SOURCES:
        raise ValueError(f"Unknown DEM source: {source_key}")

    spec = DEM_SOURCES[source_key]
    warnings: list[str] = []

    if spec.is_upload:
        if not custom_tiff_bytes:
            raise ValueError("Please upload a .tif / .tiff DEM or DSM file first.")
        (
            elevation,
            dst_transform,
            dst_width,
            pixel_m,
            effective_aoi_wgs84,
            aoi_proj,
            upload_warnings,
        ) = _fetch_custom_geotiff(
            custom_tiff_bytes,
            aoi_wgs84=aoi_wgs84,
            target_epsg=target_epsg,
            use_raster_extent=use_custom_full_extent,
        )
        warnings.extend(upload_warnings)
    else:
        effective_aoi_wgs84 = aoi_wgs84
        dst_transform, dst_width, dst_height, pixel_m, aoi_proj = _build_target_grid(
            aoi_wgs84, target_epsg, spec.native_resolution_m
        )
        dst_crs = f"EPSG:{target_epsg}"

        # Compute padded WGS84 bbox matching the padded projected grid
        from rasterio.warp import transform_bounds

        pad_bounds_proj = (
            dst_transform.c,
            dst_transform.f + dst_height * dst_transform.e,
            dst_transform.c + dst_width * dst_transform.a,
            dst_transform.f,
        )
        bounds_wgs = transform_bounds(dst_crs, "EPSG:4326", *pad_bounds_proj)

        if source_key == "copernicus_glo30":
            urls = _copernicus_tile_urls(bounds_wgs, resolution_arcsec=10)
            elevation, warn = _mosaic_into_target(
                urls, dst_crs, dst_transform, dst_width, dst_height
            )
            warnings.extend(warn)
        elif source_key == "copernicus_glo90":
            urls = _copernicus_tile_urls(bounds_wgs, resolution_arcsec=30)
            elevation, warn = _mosaic_into_target(
                urls, dst_crs, dst_transform, dst_width, dst_height
            )
            warnings.extend(warn)
        elif source_key == "aws_terrarium":
            elevation, warn = _fetch_aws_terrarium(
                bounds_wgs, dst_crs, dst_transform, dst_width, dst_height
            )
            warnings.extend(warn)
        elif source_key == "nasadem":
            elevation, warn = _fetch_planetary_computer_stac(
                "nasadem", "elevation", bounds_wgs, dst_crs, dst_transform, dst_width, dst_height
            )
            warnings.extend(warn)
        elif source_key == "alos_aw3d30":
            elevation, warn = _fetch_planetary_computer_stac(
                "alos-dem", "data", bounds_wgs, dst_crs, dst_transform, dst_width, dst_height
            )
            warnings.extend(warn)
        elif source_key == "usgs_3dep_10m":
            elevation, warn = _fetch_planetary_computer_stac(
                "3dep-seamless", "data", bounds_wgs, dst_crs, dst_transform, dst_width, dst_height
            )
            warnings.extend(warn)
        elif source_key == "opentopography":
            elevation, warn = _fetch_opentopography(
                opentopo_demtype,
                opentopo_api_key,
                bounds_wgs,
                dst_crs,
                dst_transform,
                dst_width,
                dst_height,
            )
            warnings.extend(warn)
        else:
            raise ValueError(f"Unsupported DEM source key: {source_key}")

    elevation, void_filled = _fill_small_interior_voids(elevation, max_gap_px=4)
    if void_filled > 0:
        warnings.append(f"Interpolated {void_filled} minor interior nodata pixel(s) for continuous contours.")

    # Compute statistics strictly inside the AOI polygon (unpadded)
    inside_mask = ~geometry_mask(
        [aoi_proj],
        out_shape=elevation.shape,
        transform=dst_transform,
        invert=False,
        all_touched=True,
    )
    inside_vals = elevation[inside_mask & ~np.isnan(elevation)]
    if inside_vals.size == 0:
        inside_vals = elevation[~np.isnan(elevation)]

    if inside_vals.size == 0:
        raise RuntimeError("No valid elevation values inside the selected AOI.")

    min_elev = float(np.min(inside_vals))
    max_elev = float(np.max(inside_vals))
    mean_elev = float(np.mean(inside_vals))
    area_km2 = geodesic_area_km2(effective_aoi_wgs84)
    hillshade = compute_hillshade(elevation, pixel_size_m=pixel_m)

    return DEMFetchResult(
        elevation=elevation,
        hillshade=hillshade,
        transform=dst_transform,
        crs_epsg=target_epsg,
        crs_label=crs_label,
        aoi_wgs84=effective_aoi_wgs84,
        aoi_projected=aoi_proj,
        bounds_wgs84=effective_aoi_wgs84.bounds,
        bounds_projected=aoi_proj.bounds,
        source_key=source_key,
        source_name=spec.name if source_key != "opentopography" else f"OpenTopography ({opentopo_demtype})",
        pixel_size_m=pixel_m,
        area_km2=area_km2,
        min_elev_m=min_elev,
        max_elev_m=max_elev,
        mean_elev_m=mean_elev,
        warnings=warnings,
    )
