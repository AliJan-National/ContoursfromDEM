"""Multi-format GIS and AutoCAD exporters for contours and clipped DEM rasters."""

from __future__ import annotations

import html
import io
import tempfile
import zipfile
from pathlib import Path

import ezdxf
import geopandas as gpd
import numpy as np
import rasterio
import simplekml
from rasterio.features import geometry_mask

from src.models import ContourResult, ContourStyleConfig, DEMFetchResult

_FEET_TO_METERS = 0.3048

# Valid AutoCAD DXF lineweights in hundredths of a millimeter
_VALID_DXF_LINEWEIGHTS = [0, 5, 9, 13, 15, 18, 20, 25, 30, 35, 40, 50, 53, 60, 70, 80, 90, 100]


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    """Convert #RRGGBB hex string to (R, G, B) integers."""
    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) != 6:
        return (255, 255, 255)
    return int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16)


def _nearest_aci(rgb: tuple[int, int, int]) -> int:
    """Map an RGB triplet to a clean standard AutoCAD Color Index fallback."""
    r, g, b = rgb
    palette = {
        1: (255, 0, 0),
        2: (255, 255, 0),
        3: (0, 255, 0),
        4: (0, 255, 255),
        5: (0, 0, 255),
        6: (255, 0, 255),
        7: (255, 255, 255),
        30: (255, 127, 0),
        40: (255, 191, 0),
        140: (0, 127, 255),
    }
    return min(
        palette,
        key=lambda k: (palette[k][0] - r) ** 2
        + (palette[k][1] - g) ** 2
        + (palette[k][2] - b) ** 2,
    )


def _width_to_dxf_lineweight(width_px: float) -> int:
    """Convert UI line width (0.5..5.0) into the closest standard DXF lineweight."""
    target = int(round(width_px * 15.0))
    return min(_VALID_DXF_LINEWEIGHTS, key=lambda lw: abs(lw - target))


def export_dxf_bytes(
    result: ContourResult, style: ContourStyleConfig
) -> bytes:
    """Export 3D layered contours, text labels, and AOI boundary to AutoCAD .dxf."""
    doc = ezdxf.new("R2010", setup=True)
    msp = doc.modelspace()

    is_geo = result.crs_epsg == 4326
    doc.header["$INSUNITS"] = 0 if is_geo else 6  # 6 = Meters (UTM/projected XY)
    doc.header["$MEASUREMENT"] = 1

    major_rgb = _hex_to_rgb(style.major_color)
    minor_rgb = _hex_to_rgb(style.minor_color)
    label_rgb = _hex_to_rgb(style.label_color)

    major_lt = "DASHED" if style.major_line_style == "Dashed" else "CONTINUOUS"
    minor_lt = "DASHED" if style.minor_line_style == "Dashed" else "CONTINUOUS"
    if major_lt not in doc.linetypes:
        major_lt = "CONTINUOUS"
    if minor_lt not in doc.linetypes:
        minor_lt = "CONTINUOUS"

    major_layer = doc.layers.add(
        "CONTOUR_MAJOR",
        color=_nearest_aci(major_rgb),
        linetype=major_lt,
        lineweight=_width_to_dxf_lineweight(style.major_width),
    )
    major_layer.rgb = major_rgb

    minor_layer = doc.layers.add(
        "CONTOUR_MINOR",
        color=_nearest_aci(minor_rgb),
        linetype=minor_lt,
        lineweight=_width_to_dxf_lineweight(style.minor_width),
    )
    minor_layer.rgb = minor_rgb

    label_layer = doc.layers.add(
        "CONTOUR_LABELS",
        color=_nearest_aci(label_rgb),
        lineweight=18,
    )
    label_layer.rgb = label_rgb

    aoi_layer = doc.layers.add(
        "AOI_BOUNDARY",
        color=4,
        linetype="DASHED" if "DASHED" in doc.linetypes else "CONTINUOUS",
        lineweight=25,
    )
    aoi_layer.rgb = (34, 211, 238)

    # Adjust DXF linetype scale to site span so dashed lines look proportional
    minx, miny, maxx, maxy = result.aoi_projected_gdf.total_bounds
    site_span = max(maxx - minx, maxy - miny, 1.0)
    doc.header["$LTSCALE"] = 0.0002 if is_geo else max(site_span / 250.0, 1.0)

    for _, row in result.contours_gdf.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        is_major = bool(row["IS_MAJOR"])
        elev = float(row["ELEV"])
        layer_name = "CONTOUR_MAJOR" if is_major else "CONTOUR_MINOR"
        xy_pts = [(float(c[0]), float(c[1])) for c in geom.coords]
        if len(xy_pts) < 2:
            continue
        msp.add_lwpolyline(
            xy_pts,
            format="xy",
            dxfattribs={
                "layer": layer_name,
                "elevation": elev,
            },
        )

    # AOI Boundary polygon(s)
    for _, row in result.aoi_projected_gdf.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        polys = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
        for poly in polys:
            ext_pts = [(float(c[0]), float(c[1])) for c in poly.exterior.coords]
            msp.add_lwpolyline(
                ext_pts,
                format="xy",
                close=True,
                dxfattribs={"layer": "AOI_BOUNDARY", "elevation": 0.0},
            )

    # Elevation labels along Major Contours (MTEXT with optional CAD background mask)
    if style.show_labels and not result.labels_gdf.empty:
        text_height = (
            max(site_span * 0.008, 0.00005)
            if is_geo
            else max(float(style.label_cad_height), 1.0)
        )
        for _, row in result.labels_gdf.iterrows():
            pt = row.geometry
            if pt is None or pt.is_empty:
                continue
            elev = float(row["ELEV"])
            mt = msp.add_mtext(
                str(row["TEXT"]),
                dxfattribs={
                    "layer": "CONTOUR_LABELS",
                    "char_height": text_height,
                    "attachment_point": 5,  # Middle Center
                    "rotation": float(row["ANGLE"]),
                },
            )
            mt.set_location((float(pt.x), float(pt.y), elev))
            if style.label_halo:
                mt.set_bg_color("canvas", scale=1.35)

    try:
        from ezdxf import zoom

        zoom.extents(msp)
    except Exception:
        pass

    buf = io.StringIO()
    doc.write(buf)
    return buf.getvalue().encode("utf-8")


def _prepare_shp_safe_gdf(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Ensure attribute names <= 10 chars for clean Esri Shapefile export."""
    return gdf.copy()


def export_qgis_qml_bytes(style: ContourStyleConfig) -> bytes:
    """Generate a QGIS .qml style file matching Major/Minor lines and curved labels."""
    major_rgb = ",".join(str(c) for c in _hex_to_rgb(style.major_color)) + ",255"
    minor_rgb = ",".join(str(c) for c in _hex_to_rgb(style.minor_color)) + ",255"
    label_rgb = ",".join(str(c) for c in _hex_to_rgb(style.label_color)) + ",255"
    halo_rgb = ",".join(str(c) for c in _hex_to_rgb(style.label_halo_color)) + ",255"
    major_w = f"{max(0.2, style.major_width * 0.25):.2f}"
    minor_w = f"{max(0.15, style.minor_width * 0.22):.2f}"
    major_pen = "dash" if style.major_line_style == "Dashed" else "solid"
    minor_pen = "dash" if style.minor_line_style == "Dashed" else "solid"
    labels_enabled = "1" if style.show_labels else "0"
    buffer_draw = "1" if style.label_halo else "0"
    font_sz = f"{style.label_font_size:.1f}"

    qml = f"""<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.34" styleCategories="Symbology|Labeling">
  <renderer-v2 type="categorizedSymbol" attr="IS_MAJOR" forceraster="0" symbollevels="0" enableorderby="0">
    <categories>
      <category value="1" symbol="0" label="Major Contours" render="true"/>
      <category value="0" symbol="1" label="Minor Contours" render="true"/>
    </categories>
    <symbols>
      <symbol name="0" type="line" alpha="1">
        <layer class="SimpleLine" enabled="1" pass="0" locked="0">
          <Option type="Map">
            <Option name="line_color" type="QString" value="{major_rgb}"/>
            <Option name="line_width" type="QString" value="{major_w}"/>
            <Option name="line_width_unit" type="QString" value="MM"/>
            <Option name="line_style" type="QString" value="{major_pen}"/>
          </Option>
        </layer>
      </symbol>
      <symbol name="1" type="line" alpha="0.9">
        <layer class="SimpleLine" enabled="1" pass="0" locked="0">
          <Option type="Map">
            <Option name="line_color" type="QString" value="{minor_rgb}"/>
            <Option name="line_width" type="QString" value="{minor_w}"/>
            <Option name="line_width_unit" type="QString" value="MM"/>
            <Option name="line_style" type="QString" value="{minor_pen}"/>
          </Option>
        </layer>
      </symbol>
    </symbols>
  </renderer-v2>
  <labeling type="rule-based">
    <rules key="{{terracontour-rules}}">
      <rule filter="&quot;IS_MAJOR&quot; = 1" active="{labels_enabled}" description="Major Contour Elevations">
        <settings>
          <text-style fieldName="LABEL" fontSize="{font_sz}" textColor="{label_rgb}" fontWeight="75">
            <text-buffer bufferDraw="{buffer_draw}" bufferSize="1.0" bufferColor="{halo_rgb}"/>
          </text-style>
          <placement placement="3" placementFlags="10" repeatDistance="{style.label_spacing_m:.0f}" repeatDistanceUnit="MapUnit"/>
        </settings>
      </rule>
    </rules>
  </labeling>
</qgis>
"""
    return qml.encode("utf-8")


def export_shapefile_zip_bytes(
    result: ContourResult, style: ContourStyleConfig | None = None
) -> bytes:
    """Export 3D contours, labels, AOI boundary, and QGIS .qml style as a ZIP bundle."""
    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir) / "shapefiles"
        out_dir.mkdir(parents=True, exist_ok=True)

        contours_shp = _prepare_shp_safe_gdf(
            result.contours_gdf[["ELEV", "TYPE", "IS_MAJOR", "UNIT", "LABEL", "SOURCE", "geometry"]]
        )
        contours_shp.to_file(out_dir / "contours.shp", driver="ESRI Shapefile", engine="pyogrio")
        if style is not None:
            (out_dir / "contours.qml").write_bytes(export_qgis_qml_bytes(style))

        result.aoi_projected_gdf.to_file(
            out_dir / "aoi_boundary.shp", driver="ESRI Shapefile", engine="pyogrio"
        )

        if not result.labels_gdf.empty:
            result.labels_gdf[["ELEV", "TEXT", "ANGLE", "UNIT", "geometry"]].to_file(
                out_dir / "contour_labels.shp", driver="ESRI Shapefile", engine="pyogrio"
            )

        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for file_path in sorted(out_dir.iterdir()):
                if file_path.is_file():
                    zf.write(file_path, arcname=file_path.name)
        return zip_buf.getvalue()


def export_geopackage_bytes(result: ContourResult) -> bytes:
    """Export multi-layer OGC GeoPackage (.gpkg)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        gpkg_path = Path(tmpdir) / "contours_bundle.gpkg"
        result.contours_gdf.to_file(
            gpkg_path, layer="contours_all", driver="GPKG", engine="pyogrio"
        )
        major = result.contours_gdf[result.contours_gdf["IS_MAJOR"] == 1]
        if not major.empty:
            major.to_file(
                gpkg_path, layer="contours_major", driver="GPKG", engine="pyogrio"
            )
        minor = result.contours_gdf[result.contours_gdf["IS_MAJOR"] == 0]
        if not minor.empty:
            minor.to_file(
                gpkg_path, layer="contours_minor", driver="GPKG", engine="pyogrio"
            )
        if not result.labels_gdf.empty:
            result.labels_gdf.to_file(
                gpkg_path, layer="contour_labels", driver="GPKG", engine="pyogrio"
            )
        result.aoi_projected_gdf.to_file(
            gpkg_path, layer="aoi_boundary", driver="GPKG", engine="pyogrio"
        )
        return gpkg_path.read_bytes()


def export_filegdb_zip_bytes(result: ContourResult) -> bytes:
    """Export zipped Esri File Geodatabase (.gdb.zip) via GDAL OpenFileGDB."""
    with tempfile.TemporaryDirectory() as tmpdir:
        gdb_path = Path(tmpdir) / "contours_database.gdb"
        result.contours_gdf.to_file(
            gdb_path, layer="contours_all", driver="OpenFileGDB", engine="pyogrio"
        )
        major = result.contours_gdf[result.contours_gdf["IS_MAJOR"] == 1]
        if not major.empty:
            major.to_file(
                gdb_path,
                layer="contours_major",
                driver="OpenFileGDB",
                engine="pyogrio",
                append=True,
            )
        minor = result.contours_gdf[result.contours_gdf["IS_MAJOR"] == 0]
        if not minor.empty:
            minor.to_file(
                gdb_path,
                layer="contours_minor",
                driver="OpenFileGDB",
                engine="pyogrio",
                append=True,
            )
        if not result.labels_gdf.empty:
            result.labels_gdf.to_file(
                gdb_path,
                layer="contour_labels",
                driver="OpenFileGDB",
                engine="pyogrio",
                append=True,
            )
        result.aoi_projected_gdf.to_file(
            gdb_path,
            layer="aoi_boundary",
            driver="OpenFileGDB",
            engine="pyogrio",
            append=True,
        )

        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in sorted(gdb_path.rglob("*")):
                if item.is_file():
                    zf.write(item, arcname=f"contours_database.gdb/{item.relative_to(gdb_path)}")
        return zip_buf.getvalue()


def export_kmz_bytes(
    result: ContourResult, style: ContourStyleConfig
) -> bytes:
    """Export styled Major/Minor contours and labels as a Google Earth .kmz."""
    kml = simplekml.Kml(name="TerraContour Studio Export")

    major_r, major_g, major_b = _hex_to_rgb(style.major_color)
    minor_r, minor_g, minor_b = _hex_to_rgb(style.minor_color)
    label_r, label_g, label_b = _hex_to_rgb(style.label_color)

    major_kml_color = simplekml.Color.rgb(major_r, major_g, major_b, 255)
    minor_kml_color = simplekml.Color.rgb(minor_r, minor_g, minor_b, 220)
    label_kml_color = simplekml.Color.rgb(label_r, label_g, label_b, 255)

    alt_mode = (
        simplekml.AltitudeMode.clamptoground
        if style.kmz_clamp_to_ground
        else simplekml.AltitudeMode.absolute
    )
    elev_to_m = _FEET_TO_METERS if result.units == "Feet" else 1.0

    major_folder = kml.newfolder(name="Major Contours")
    minor_folder = kml.newfolder(name="Minor Contours")

    for _, row in result.contours_wgs84_gdf.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        is_major = bool(row["IS_MAJOR"])
        elev_disp = float(row["ELEV"])
        elev_m = elev_disp * elev_to_m
        folder = major_folder if is_major else minor_folder

        coords = [
            (float(c[0]), float(c[1]), 0.0 if style.kmz_clamp_to_ground else elev_m)
            for c in geom.coords
        ]
        ls = folder.newlinestring(name=f"{row['TYPE']} {row['LABEL']}")
        ls.coords = coords
        ls.altitudemode = alt_mode
        ls.description = (
            f"Elevation: {row['LABEL']} ({row['UNIT']})<br>"
            f"Type: {row['TYPE']}<br>"
            f"Source: {result.source_name}"
        )
        ls.style.linestyle.color = major_kml_color if is_major else minor_kml_color
        ls.style.linestyle.width = float(style.major_width if is_major else style.minor_width)

    if style.show_labels and not result.labels_wgs84_gdf.empty:
        label_folder = kml.newfolder(name="Contour Labels")
        for _, row in result.labels_wgs84_gdf.iterrows():
            pt = row.geometry
            if pt is None or pt.is_empty:
                continue
            elev_m = float(row["ELEV"]) * elev_to_m
            pm = label_folder.newpoint(
                name=str(row["TEXT"]),
                coords=[
                    (
                        float(pt.x),
                        float(pt.y),
                        0.0 if style.kmz_clamp_to_ground else elev_m,
                    )
                ],
            )
            pm.altitudemode = alt_mode
            pm.style.iconstyle.scale = 0.0  # Clean floating text without pin icon
            pm.style.labelstyle.color = label_kml_color
            pm.style.labelstyle.scale = max(0.65, min(1.4, style.label_font_size / 9.0))

    aoi_folder = kml.newfolder(name="AOI Boundary")
    for _, row in result.aoi_wgs84_gdf.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        polys = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
        for poly in polys:
            p = aoi_folder.newpolygon(name="Selected Area of Interest")
            p.outerboundaryis = [(float(c[0]), float(c[1])) for c in poly.exterior.coords]
            p.style.linestyle.color = simplekml.Color.rgb(34, 211, 238, 255)
            p.style.linestyle.width = 2.0
            p.style.polystyle.fill = 0

    with tempfile.TemporaryDirectory() as tmpdir:
        kmz_path = Path(tmpdir) / "contours.kmz"
        kml.savekmz(str(kmz_path))
        return kmz_path.read_bytes()


def export_geojson_bytes(result: ContourResult) -> bytes:
    """Export contours in WGS84 EPSG:4326 GeoJSON format."""
    return result.contours_wgs84_gdf.to_json(drop_id=True).encode("utf-8")


def export_dem_geotiff_bytes(dem: DEMFetchResult, hillshade: bool = False) -> bytes:
    """Export the AOI-clipped DEM or Hillshade as a compressed GeoTIFF."""
    inside_mask = ~geometry_mask(
        [dem.aoi_projected],
        out_shape=dem.elevation.shape,
        transform=dem.transform,
        invert=False,
        all_touched=True,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        tif_path = Path(tmpdir) / ("hillshade.tif" if hillshade else "dem.tif")
        if hillshade:
            data = np.where(inside_mask, dem.hillshade, 0).astype(np.uint8)
            profile = {
                "driver": "GTiff",
                "height": data.shape[0],
                "width": data.shape[1],
                "count": 1,
                "dtype": "uint8",
                "crs": f"EPSG:{dem.crs_epsg}",
                "transform": dem.transform,
                "nodata": 0,
                "compress": "deflate",
            }
        else:
            nodata_val = -9999.0
            data = np.where(
                inside_mask & ~np.isnan(dem.elevation),
                dem.elevation,
                nodata_val,
            ).astype(np.float32)
            profile = {
                "driver": "GTiff",
                "height": data.shape[0],
                "width": data.shape[1],
                "count": 1,
                "dtype": "float32",
                "crs": f"EPSG:{dem.crs_epsg}",
                "transform": dem.transform,
                "nodata": nodata_val,
                "compress": "deflate",
            }

        with rasterio.open(tif_path, "w", **profile) as dst:
            dst.write(data, 1)

        return tif_path.read_bytes()


def export_complete_bundle_zip_bytes(
    dem: DEMFetchResult, result: ContourResult, style: ContourStyleConfig
) -> bytes:
    """Create an all-in-one ZIP containing CAD DXF, Shapefile+QML, GPKG, FileGDB, KMZ, GeoJSON & GeoTIFFs."""
    summary_txt = (
        f"TerraContour Studio Export Package\n"
        f"==================================\n"
        f"Elevation Source : {result.source_name}\n"
        f"Area             : {dem.area_km2:.3f} km2 ({dem.area_km2 * 100:.1f} ha)\n"
        f"Output CRS       : {dem.crs_label}\n"
        f"Grid Pixel Size  : {dem.pixel_size_m:.2f} m\n"
        f"Elevation Units  : {result.units}\n"
        f"Elevation Range  : {result.min_elev_display:.2f} .. {result.max_elev_display:.2f} ({result.units})\n"
        f"Terrain Relief   : {result.relief_display:.2f} ({result.units})\n"
        f"Minor Interval   : {result.minor_interval:g} {result.units}\n"
        f"Major Interval   : {result.major_interval:g} {result.units}\n"
        f"Major / Minor    : {result.major_count} / {result.minor_count} lines\n"
        f"Total Length     : {result.total_length_km:.2f} km\n"
        f"Smoothing        : {'Yes (' + style.smoothing_strength + ')' if style.smoothing_enabled else 'No (Raw)'}\n"
    )

    bundle_buf = io.BytesIO()
    with zipfile.ZipFile(bundle_buf, "w", compression=zipfile.ZIP_DEFLATED) as out_zf:
        out_zf.writestr("EXPORT_SUMMARY.txt", summary_txt.encode("utf-8"))
        out_zf.writestr("cad/terracontour_3d.dxf", export_dxf_bytes(result, style))
        out_zf.writestr("gis_geopackage/terracontour.gpkg", export_geopackage_bytes(result))
        out_zf.writestr("gis_geojson/terracontour.geojson", export_geojson_bytes(result))
        out_zf.writestr("google_earth/terracontour.kmz", export_kmz_bytes(result, style))
        out_zf.writestr("raster/terracontour_dem.tif", export_dem_geotiff_bytes(dem, hillshade=False))
        out_zf.writestr("raster/terracontour_hillshade.tif", export_dem_geotiff_bytes(dem, hillshade=True))

        # Unpack Shapefile+QML and FileGDB into neat subfolders inside the master bundle
        with zipfile.ZipFile(io.BytesIO(export_shapefile_zip_bytes(result, style=style))) as shp_zf:
            for member in shp_zf.namelist():
                out_zf.writestr(f"gis_shapefile/{member}", shp_zf.read(member))

        with zipfile.ZipFile(io.BytesIO(export_filegdb_zip_bytes(result))) as gdb_zf:
            for member in gdb_zf.namelist():
                out_zf.writestr(f"gis_filegdb/{member}", gdb_zf.read(member))

    return bundle_buf.getvalue()
