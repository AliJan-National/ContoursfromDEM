"""Unit and round-trip integration tests for TerraContour Studio."""

from __future__ import annotations

import io
import tempfile
import zipfile
from pathlib import Path

import ezdxf
import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_bounds

from src.contours import generate_contours, suggest_contour_interval
from src.dem_fetcher import _fill_small_interior_voids, compute_hillshade, fetch_dem_for_aoi
from src.exporters import (
    export_complete_bundle_zip_bytes,
    export_dem_geotiff_bytes,
    export_dxf_bytes,
    export_filegdb_zip_bytes,
    export_geojson_bytes,
    export_geopackage_bytes,
    export_kmz_bytes,
    export_shapefile_zip_bytes,
)
from src.geocoding import PlaceSuggestion, _dedupe_suggestions, _parse_lat_lon, search_place_suggestions
from src.geometry import (
    bbox_to_polygon,
    center_box_to_polygon,
    detect_utm_epsg,
    parse_uploaded_aoi,
    reproject_geometry,
    validate_aoi_area,
)
from src.models import ContourStyleConfig, DEMFetchResult
from src.preview import (
    build_dem_overlay_image,
    build_style_swatch_html,
    compute_terrain_slope_stats,
    render_cad_preview_png,
    render_elevation_profile_png,
)


def _make_synthetic_dem() -> DEMFetchResult:
    """Create a realistic synthetic mountain DEM over a 4 km x 4 km site in UTM 32N."""
    aoi_wgs = center_box_to_polygon(7.705, 45.985, 4.0, 4.0)
    epsg = detect_utm_epsg(7.705, 45.985)
    aoi_proj = reproject_geometry(aoi_wgs, 4326, epsg)
    minx, miny, maxx, maxy = aoi_proj.bounds
    pad = 150.0
    rows, cols = 140, 140
    transform = from_bounds(minx - pad, miny - pad, maxx + pad, maxy + pad, cols, rows)

    xs = np.linspace(-1.0, 1.0, cols)
    ys = np.linspace(-1.0, 1.0, rows)
    xx, yy = np.meshgrid(xs, ys)
    elev = (
        1600.0
        + 420.0 * np.exp(-(xx**2 + yy**2) * 2.2)
        + 90.0 * np.sin(xx * 3.5) * np.cos(yy * 2.5)
    ).astype(np.float32)

    pixel_m = (maxx - minx + 2 * pad) / cols
    hs = compute_hillshade(elev, pixel_size_m=pixel_m)
    return DEMFetchResult(
        elevation=elev,
        hillshade=hs,
        transform=transform,
        crs_epsg=epsg,
        crs_label=f"EPSG:{epsg}",
        aoi_wgs84=aoi_wgs,
        aoi_projected=aoi_proj,
        bounds_wgs84=aoi_wgs.bounds,
        bounds_projected=aoi_proj.bounds,
        source_key="copernicus_glo30",
        source_name="Synthetic Test Mountain",
        pixel_size_m=pixel_m,
        area_km2=16.0,
        min_elev_m=float(np.min(elev)),
        max_elev_m=float(np.max(elev)),
        mean_elev_m=float(np.mean(elev)),
    )


def test_geometry_and_area_validation():
    poly = center_box_to_polygon(7.705, 45.985, 5.0, 5.0)
    ok, area, _ = validate_aoi_area(poly)
    assert ok is True
    assert 24.5 <= area <= 25.5
    assert detect_utm_epsg(7.705, 45.985) == 32632
    assert detect_utm_epsg(-112.14, 36.06) == 32612
    assert detect_utm_epsg(151.2, -33.8) == 32756

    huge = bbox_to_polygon(7.0, 45.0, 9.0, 47.0)
    ok_huge, area_huge, msg = validate_aoi_area(huge)
    assert ok_huge is False
    assert area_huge > 100.0
    assert "exceeds" in msg

    geojson_bytes = gpd.GeoDataFrame(geometry=[poly], crs="EPSG:4326").to_json().encode("utf-8")
    parsed = parse_uploaded_aoi(geojson_bytes, "test.geojson")
    assert parsed.is_valid
    assert parsed.area > 0


@pytest.mark.parametrize("smoothing", [False, True])
@pytest.mark.parametrize("units", ["Meters", "Feet"])
def test_contour_generation_modes(smoothing: bool, units: str):
    dem = _make_synthetic_dem()
    style = ContourStyleConfig(
        units=units,
        minor_interval=25.0 if units == "Meters" else 50.0,
        major_every=4,
        smoothing_enabled=smoothing,
        smoothing_strength="Medium",
        show_labels=True,
        label_include_unit=True,
    )
    res = generate_contours(dem, style)
    assert res.major_count > 0
    assert res.minor_count > 0
    assert res.total_length_km > 0
    assert not res.labels_gdf.empty
    # Verify 3D Z coordinate matches ELEV attribute
    first_row = res.contours_gdf.iloc[0]
    first_z = first_row.geometry.coords[0][2]
    assert first_z == pytest.approx(first_row["ELEV"], abs=1e-3)
    if units == "Feet":
        assert first_row["UNIT"] == "ft"
        assert res.min_elev_display > dem.min_elev_m * 3.0


def test_all_exporters_roundtrip():
    dem = _make_synthetic_dem()
    style = ContourStyleConfig(
        units="Meters",
        minor_interval=25.0,
        major_every=4,
        major_color="#F59E0B",
        minor_color="#38BDF8",
        major_line_style="Dashed",
        minor_line_style="Solid",
        show_labels=True,
        label_color="#FEF3C7",
        label_halo=True,
    )
    res = generate_contours(dem, style)

    # 1. DXF
    dxf_bytes = export_dxf_bytes(res, style)
    doc = ezdxf.read(io.StringIO(dxf_bytes.decode("utf-8")))
    assert "CONTOUR_MAJOR" in doc.layers
    assert "CONTOUR_MINOR" in doc.layers
    assert "CONTOUR_LABELS" in doc.layers
    assert "AOI_BOUNDARY" in doc.layers
    msp = doc.modelspace()
    lwpolylines = list(msp.query("LWPOLYLINE"))
    mtexts = list(msp.query("MTEXT"))
    assert len(lwpolylines) >= len(res.contours_gdf)
    assert len(mtexts) == len(res.labels_gdf)

    # 2. Shapefile ZIP + QGIS .QML
    shp_zip = export_shapefile_zip_bytes(res, style=style)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        with zipfile.ZipFile(io.BytesIO(shp_zip)) as zf:
            names = set(zf.namelist())
            assert "contours.shp" in names
            assert "contours.qml" in names
            assert "contours.prj" in names
            assert "aoi_boundary.shp" in names
            zf.extractall(tmp)
        gdf_shp = gpd.read_file(tmp / "contours.shp")
        assert len(gdf_shp) == len(res.contours_gdf)
        assert gdf_shp.geometry.iloc[0].has_z

    # 3. GeoPackage
    gpkg_bytes = export_geopackage_bytes(res)
    with tempfile.TemporaryDirectory() as tmpdir:
        gp = Path(tmpdir) / "out.gpkg"
        gp.write_bytes(gpkg_bytes)
        gdf_major = gpd.read_file(gp, layer="contours_major")
        gdf_minor = gpd.read_file(gp, layer="contours_minor")
        assert len(gdf_major) == res.major_count
        assert len(gdf_minor) == res.minor_count

    # 4. Esri File Geodatabase (.gdb.zip)
    gdb_zip = export_filegdb_zip_bytes(res)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        with zipfile.ZipFile(io.BytesIO(gdb_zip)) as zf:
            zf.extractall(tmp)
        gdb_dir = tmp / "contours_database.gdb"
        assert gdb_dir.exists()
        gdf_gdb_all = gpd.read_file(gdb_dir, layer="contours_all")
        gdf_gdb_major = gpd.read_file(gdb_dir, layer="contours_major")
        assert len(gdf_gdb_all) == len(res.contours_gdf)
        assert len(gdf_gdb_major) == res.major_count

    # 5. KMZ
    kmz_bytes = export_kmz_bytes(res, style)
    with zipfile.ZipFile(io.BytesIO(kmz_bytes)) as zf:
        kml_files = [n for n in zf.namelist() if n.endswith(".kml")]
        assert len(kml_files) == 1
        kml_text = zf.read(kml_files[0]).decode("utf-8")
        assert "Major Contours" in kml_text
        assert "Minor Contours" in kml_text

    # 6. GeoJSON
    gj_bytes = export_geojson_bytes(res)
    gdf_gj = gpd.read_file(io.BytesIO(gj_bytes))
    assert len(gdf_gj) == len(res.contours_wgs84_gdf)

    # 7. GeoTIFF (DEM & Hillshade)
    dem_tif = export_dem_geotiff_bytes(dem, hillshade=False)
    hs_tif = export_dem_geotiff_bytes(dem, hillshade=True)
    with rasterio.io.MemoryFile(dem_tif) as mf, mf.open() as ds:
        assert ds.crs.to_epsg() == dem.crs_epsg
        arr = ds.read(1)
        assert np.any(arr > 0)
    with rasterio.io.MemoryFile(hs_tif) as mf, mf.open() as ds:
        arr = ds.read(1)
        assert arr.dtype == np.uint8
        assert np.max(arr) > 0

    # 8. Complete All-in-One Bundle ZIP
    bundle_zip = export_complete_bundle_zip_bytes(dem, res, style)
    with zipfile.ZipFile(io.BytesIO(bundle_zip)) as zf:
        bnames = set(zf.namelist())
        assert "EXPORT_SUMMARY.txt" in bnames
        assert "cad/terracontour_3d.dxf" in bnames
        assert "gis_shapefile/contours.qml" in bnames
        assert "gis_geopackage/terracontour.gpkg" in bnames
        assert "google_earth/terracontour.kmz" in bnames
        assert "raster/terracontour_dem.tif" in bnames


def test_previews_and_custom_geotiff_fetch():
    dem = _make_synthetic_dem()
    minor_rec, major_rec = suggest_contour_interval(dem.min_elev_m, dem.max_elev_m, "Meters")
    assert minor_rec >= 1.0 and major_rec >= 4

    style = ContourStyleConfig(minor_interval=30.0, major_every=4)
    res = generate_contours(dem, style)

    svg_html = build_style_swatch_html(style, dark_bg=True)
    assert "<svg" in svg_html
    assert style.major_color in svg_html

    overlay_rgba, bounds = build_dem_overlay_image(dem)
    assert overlay_rgba.ndim == 3 and overlay_rgba.shape[2] == 4
    assert len(bounds) == 2

    dark_png = render_cad_preview_png(res, style, dark_mode=True)
    light_png = render_cad_preview_png(res, style, dark_mode=False)
    shaded_png = render_cad_preview_png(res, style, dem=dem, render_mode="Shaded Relief + Contours")
    prof_png = render_elevation_profile_png(dem, style, dark_mode=True)
    assert dark_png[:8] == b"\x89PNG\r\n\x1a\n"
    assert light_png[:8] == b"\x89PNG\r\n\x1a\n"
    assert shaded_png[:8] == b"\x89PNG\r\n\x1a\n"
    assert prof_png[:8] == b"\x89PNG\r\n\x1a\n"

    slope = compute_terrain_slope_stats(dem)
    assert slope["max_slope_deg"] >= slope["mean_slope_deg"] > 0

    # Void fill test
    arr_with_hole = dem.elevation.copy()
    arr_with_hole[50:52, 50:52] = np.nan
    filled, n_filled = _fill_small_interior_voids(arr_with_hole, max_gap_px=4)
    assert n_filled == 4
    assert not np.isnan(filled[50, 50])

    # Custom GeoTIFF ingestion
    dem_bytes = export_dem_geotiff_bytes(dem, hillshade=False)
    fetched = fetch_dem_for_aoi(
        source_key="custom_geotiff",
        aoi_wgs84=dem.aoi_wgs84,
        target_epsg=dem.crs_epsg,
        crs_label=dem.crs_label,
        custom_tiff_bytes=dem_bytes,
        use_custom_full_extent=False,
    )
    assert fetched.area_km2 > 10.0
    assert fetched.max_elev_m > fetched.min_elev_m


def test_geocoding_coordinate_parse_and_suggestions(monkeypatch):
    assert _parse_lat_lon("24.7136, 46.6753") == pytest.approx((24.7136, 46.6753))
    assert _parse_lat_lon("24.8608 67.0104") == pytest.approx((24.8608, 67.0104))
    assert _parse_lat_lon("95.0, 46.0") is None
    assert _parse_lat_lon("karachi") is None

    coord_hits = search_place_suggestions("24.7136, 46.6753")
    assert len(coord_hits) == 1
    assert coord_hits[0].source == "Coordinates"

    class _FakeResp:
        def __init__(self, status_code, payload):
            self.status_code = status_code
            self._payload = payload

        def json(self):
            return self._payload

    def _fake_get(url, params=None, headers=None, timeout=6):
        if "open-meteo" in url:
            return _FakeResp(
                200,
                {
                    "results": [
                        {
                            "name": "Karachi",
                            "admin1": "Sindh",
                            "country": "Pakistan",
                            "latitude": 24.8608,
                            "longitude": 67.0104,
                            "feature_code": "PPLA",
                        }
                    ]
                },
            )
        return _FakeResp(
            200,
            {
                "candidates": [
                    {
                        "address": "Karachi, Sindh",
                        "location": {"x": 67.0104, "y": 24.8608},
                        "extent": {"xmin": 66.5, "ymin": 24.4, "xmax": 67.5, "ymax": 25.3},
                    },
                    {
                        "address": "Karachi Cantonment, Sindh, Pakistan",
                        "location": {"x": 67.049, "y": 24.841},
                        "extent": {"xmin": 67.01, "ymin": 24.81, "xmax": 67.09, "ymax": 24.88},
                    },
                ]
            },
        )

    monkeypatch.setattr("src.geocoding.requests.get", _fake_get)
    hits = search_place_suggestions("karachi", max_results=5)
    assert len(hits) == 2
    assert hits[0].label.startswith("Karachi")
    assert isinstance(hits[0], PlaceSuggestion)

    deduped = _dedupe_suggestions(
        [
            PlaceSuggestion("Riyadh, Saudi Arabia", 24.71, 46.67, 11, "Open-Meteo"),
            PlaceSuggestion("Riyadh, Riyadh Region", 24.712, 46.672, 11, "ArcGIS"),
        ],
        limit=5,
    )
    assert len(deduped) == 1

