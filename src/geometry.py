"""AOI parsing, geodesic area validation, and coordinate system utilities."""

from __future__ import annotations

import io
import tempfile
import zipfile
from pathlib import Path

import geopandas as gpd
from pyproj import CRS, Geod, Transformer
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform as shapely_transform, unary_union
from shapely.validation import make_valid

_GEOD = Geod(ellps="WGS84")

MIN_AOI_KM2 = 0.05
MAX_AOI_KM2 = 100.0


def clean_aoi_geometry(geom: BaseGeometry) -> Polygon | MultiPolygon:
    """Repair invalid geometries and extract polygonal surface components."""
    if not geom.is_valid:
        geom = make_valid(geom)

    if isinstance(geom, (Polygon, MultiPolygon)):
        return geom

    if hasattr(geom, "geoms"):
        polys = [g for g in geom.geoms if isinstance(g, (Polygon, MultiPolygon))]
        if polys:
            merged = unary_union(polys)
            if isinstance(merged, (Polygon, MultiPolygon)):
                return merged

    raise ValueError("Area of Interest must be a valid Polygon or MultiPolygon.")


def geodesic_area_km2(geom_wgs84: BaseGeometry) -> float:
    """Compute exact WGS84 geodesic area in square kilometers."""
    cleaned = clean_aoi_geometry(geom_wgs84)
    area_m2, _ = _GEOD.geometry_area_perimeter(cleaned)
    return abs(area_m2) / 1_000_000.0


def detect_utm_epsg(lon: float, lat: float) -> int:
    """Detect the WGS84 UTM EPSG code for a given longitude and latitude."""
    clamped_lon = max(-180.0, min(179.999999, float(lon)))
    zone = int((clamped_lon + 180.0) // 6.0) + 1
    zone = max(1, min(60, zone))
    return (32600 + zone) if lat >= 0 else (32700 + zone)


def resolve_target_crs(
    geom_wgs84: BaseGeometry,
    crs_mode: str = "Auto UTM (Meters)",
    custom_epsg: int | None = None,
) -> tuple[int, str]:
    """Return (epsg_code, human_label) for the chosen output projection."""
    if crs_mode == "WGS84 (EPSG:4326)":
        return 4326, "EPSG:4326 (WGS 84 Geographic)"

    if crs_mode == "Custom EPSG" and custom_epsg is not None:
        crs = CRS.from_epsg(int(custom_epsg))
        return int(custom_epsg), f"EPSG:{custom_epsg} ({crs.name})"

    centroid = geom_wgs84.centroid
    epsg = detect_utm_epsg(centroid.x, centroid.y)
    crs = CRS.from_epsg(epsg)
    return epsg, f"EPSG:{epsg} ({crs.name})"


def reproject_geometry(
    geom: BaseGeometry, src_epsg: int, dst_epsg: int
) -> BaseGeometry:
    """Reproject a Shapely geometry between EPSG codes."""
    if src_epsg == dst_epsg:
        return geom
    transformer = Transformer.from_crs(
        f"EPSG:{src_epsg}", f"EPSG:{dst_epsg}", always_xy=True
    )
    return shapely_transform(transformer.transform, geom)


def bbox_to_polygon(
    min_lon: float, min_lat: float, max_lon: float, max_lat: float
) -> Polygon:
    """Validate and construct a WGS84 bounding-box Polygon."""
    if not (-180.0 <= min_lon < max_lon <= 180.0):
        raise ValueError("Longitude bounds must satisfy -180 <= Min Lon < Max Lon <= 180.")
    if not (-85.0 <= min_lat < max_lat <= 85.0):
        raise ValueError("Latitude bounds must satisfy -85 <= Min Lat < Max Lat <= 85.")
    return box(min_lon, min_lat, max_lon, max_lat)


def center_box_to_polygon(
    center_lon: float, center_lat: float, width_km: float, height_km: float
) -> Polygon:
    """Construct a rectangular WGS84 AOI of width_km x height_km centered at lon/lat."""
    if not (-180.0 <= center_lon <= 180.0 and -84.0 <= center_lat <= 84.0):
        raise ValueError("Center coordinates are out of valid geographic bounds.")
    if width_km <= 0 or height_km <= 0:
        raise ValueError("Width and height must be greater than zero.")

    utm_epsg = detect_utm_epsg(center_lon, center_lat)
    to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{utm_epsg}", always_xy=True)
    to_wgs = Transformer.from_crs(f"EPSG:{utm_epsg}", "EPSG:4326", always_xy=True)

    cx, cy = to_utm.transform(center_lon, center_lat)
    half_w = (width_km * 1000.0) / 2.0
    half_h = (height_km * 1000.0) / 2.0
    utm_rect = box(cx - half_w, cy - half_h, cx + half_w, cy + half_h)
    poly = shapely_transform(to_wgs.transform, utm_rect)
    if not isinstance(poly, Polygon):
        raise ValueError("Failed to construct valid AOI polygon.")
    return poly


def parse_geojson_feature(feature_dict: dict) -> Polygon | MultiPolygon:
    """Parse a Folium/GeoJSON feature dictionary into a WGS84 polygonal geometry."""
    from shapely.geometry import shape

    geom_data = feature_dict.get("geometry", feature_dict)
    geom = shape(geom_data)
    return clean_aoi_geometry(geom)


def parse_uploaded_aoi(file_bytes: bytes, filename: str) -> Polygon | MultiPolygon:
    """Parse uploaded GeoJSON, KML, KMZ, GeoPackage, or zipped Shapefile into WGS84."""
    suffix = Path(filename).suffix.lower()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)

        if suffix == ".kmz":
            with zipfile.ZipFile(io.BytesIO(file_bytes)) as zf:
                kml_names = [n for n in zf.namelist() if n.lower().endswith(".kml")]
                if not kml_names:
                    raise ValueError("KMZ archive does not contain a .kml file.")
                target_kml = tmp_path / "doc.kml"
                target_kml.write_bytes(zf.read(kml_names[0]))
            gdf = gpd.read_file(target_kml)
        elif suffix == ".zip":
            extract_dir = tmp_path / "shp"
            extract_dir.mkdir()
            with zipfile.ZipFile(io.BytesIO(file_bytes)) as zf:
                zf.extractall(extract_dir)
            shp_files = list(extract_dir.rglob("*.shp"))
            if not shp_files:
                raise ValueError("ZIP archive does not contain a .shp file.")
            gdf = gpd.read_file(shp_files[0])
        else:
            file_path = tmp_path / f"aoi{suffix or '.geojson'}"
            file_path.write_bytes(file_bytes)
            gdf = gpd.read_file(file_path)

    if gdf.empty:
        raise ValueError("Uploaded AOI file contains no features.")

    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=4326)
    elif gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)

    # Strip Z dimensions if present
    merged = unary_union(gdf.geometry.tolist())
    # Force 2D for AOI mask operations
    merged_2d = shapely_transform(lambda x, y, z=None: (x, y), merged)
    return clean_aoi_geometry(merged_2d)


def validate_aoi_area(
    geom_wgs84: BaseGeometry,
    min_km2: float = MIN_AOI_KM2,
    max_km2: float = MAX_AOI_KM2,
) -> tuple[bool, float, str]:
    """Validate that an AOI polygon is valid and within allowed area bounds."""
    try:
        cleaned = clean_aoi_geometry(geom_wgs84)
        area_km2 = geodesic_area_km2(cleaned)
    except Exception as exc:
        return False, 0.0, f"Invalid AOI geometry: {exc}"

    if area_km2 < min_km2:
        return (
            False,
            area_km2,
            f"Selected area ({area_km2:.3f} km²) is smaller than minimum {min_km2:.2f} km².",
        )
    if area_km2 > max_km2:
        return (
            False,
            area_km2,
            f"Selected area ({area_km2:.2f} km²) exceeds the {max_km2:.0f} km² limit. Draw a smaller region.",
        )
    return True, area_km2, f"Valid AOI: {area_km2:.2f} km² ({area_km2 * 100:.1f} ha)"
