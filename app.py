"""TerraContour Studio — Global DEM/DSM Contour & GIS/CAD Generator."""

from __future__ import annotations

import hashlib
import html
import json
from dataclasses import asdict, replace

import folium
import pandas as pd
import streamlit as st
from folium.plugins import Draw, Fullscreen, MiniMap, MousePosition
from shapely.geometry import box, mapping
from streamlit_folium import st_folium

from src.contours import generate_contours
from src.dem_fetcher import fetch_dem_for_aoi
from src.exporters import (
    export_dem_geotiff_bytes,
    export_dxf_bytes,
    export_filegdb_zip_bytes,
    export_geojson_bytes,
    export_geopackage_bytes,
    export_kmz_bytes,
    export_shapefile_zip_bytes,
)
from src.geocoding import PlaceSuggestion, search_place_suggestions
from src.geometry import (
    bbox_to_polygon,
    center_box_to_polygon,
    detect_utm_epsg,
    parse_geojson_feature,
    parse_uploaded_aoi,
    resolve_target_crs,
    validate_aoi_area,
)
from src.models import DEM_SOURCES, ContourResult, ContourStyleConfig, DEMFetchResult
from src.preview import (
    build_dem_overlay_image,
    build_style_swatch_html,
    render_cad_preview_png,
)

st.set_page_config(
    page_title="TerraContour Studio | Global DEM/DSM Contours & CAD/GIS",
    page_icon="🗻",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom QGIS / CAD Studio Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
.block-container {
    padding-top: 1.05rem;
    padding-bottom: 1.5rem;
    padding-left: 1.4rem;
    padding-right: 1.4rem;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D1526 0%, #090F1D 100%);
    border-right: 1px solid #1E293B;
}
[data-testid="stSidebar"] .block-container {
    padding-top: 0.9rem;
}
.tc-banner {
    background: linear-gradient(135deg, #0F172A 0%, #162238 55%, #0D2638 100%);
    border: 1px solid #1E3A5F;
    border-radius: 12px;
    padding: 13px 18px;
    margin-bottom: 12px;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.35);
}
.tc-title {
    font-size: 1.32rem;
    font-weight: 700;
    color: #F8FAFC;
    letter-spacing: -0.01em;
    margin: 0;
}
.tc-subtitle {
    font-size: 0.83rem;
    color: #94A3B8;
    margin: 2px 0 0 0;
}
.tc-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}
.tc-badge {
    background: rgba(6, 182, 212, 0.12);
    border: 1px solid rgba(6, 182, 212, 0.35);
    color: #67E8F9;
    border-radius: 999px;
    padding: 4px 11px;
    font-size: 0.76rem;
    font-weight: 600;
}
.tc-badge-amber {
    background: rgba(245, 158, 11, 0.12);
    border: 1px solid rgba(245, 158, 11, 0.35);
    color: #FCD34D;
}
.tc-source-card {
    background: #131E33;
    border: 1px solid #24344D;
    border-left: 3px solid #06B6D4;
    border-radius: 8px;
    padding: 9px 11px;
    margin: 6px 0 10px 0;
    font-size: 0.78rem;
    color: #CBD5E1;
    line-height: 1.4;
}
.tc-kpi {
    background: #111A2E;
    border: 1px solid #1E293B;
    border-radius: 10px;
    padding: 10px 14px;
}
.tc-kpi-label {
    font-size: 0.72rem;
    color: #94A3B8;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.tc-kpi-val {
    font-size: 1.12rem;
    font-weight: 700;
    color: #F8FAFC;
    margin-top: 2px;
}
.tc-export-card {
    background: #111A2E;
    border: 1px solid #1E293B;
    border-radius: 10px;
    padding: 14px 16px;
    margin-bottom: 10px;
}
.tc-export-title {
    font-size: 0.98rem;
    font-weight: 700;
    color: #F8FAFC;
}
.tc-export-desc {
    font-size: 0.80rem;
    color: #94A3B8;
    margin: 4px 0 8px 0;
}
.tc-sidebar-section {
    font-size: 0.76rem;
    font-weight: 700;
    color: #38BDF8;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    margin: 10px 0 4px 0;
}
.tc-suggest-hdr {
    font-size: 0.78rem;
    color: #67E8F9;
    font-weight: 600;
    margin: 2px 0 6px 0;
}
div[data-testid="stTabs"] button[data-baseweb="tab"] {
    font-weight: 600;
    padding: 8px 16px;
}
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Constants, Presets & Demo Locations (Default: Saudi Arabia)
# ---------------------------------------------------------------------------
_DEFAULT_KSA_CENTER = [24.20000, 45.00000]
_DEFAULT_KSA_ZOOM = 6
_DEFAULT_RIYADH_LAT = 24.71360
_DEFAULT_RIYADH_LON = 46.67530

STYLE_PRESETS = {
    "Cyber Survey (Amber + Cyan)": {
        "major_color": "#F59E0B",
        "minor_color": "#38BDF8",
        "label_color": "#FEF3C7",
        "label_halo_color": "#0B1220",
    },
    "Classic Topo (Sienna + Sand)": {
        "major_color": "#C2410C",
        "minor_color": "#D97706",
        "label_color": "#FFFBEB",
        "label_halo_color": "#451A03",
    },
    "AutoCAD Blueprint (Yellow + Blue)": {
        "major_color": "#FACC15",
        "minor_color": "#60A5FA",
        "label_color": "#FFFFFF",
        "label_halo_color": "#0F172A",
    },
    "Satellite Neon (Lime + Magenta)": {
        "major_color": "#A3E635",
        "minor_color": "#E879F9",
        "label_color": "#ECFCCB",
        "label_halo_color": "#090D16",
    },
    "Custom": None,
}

SAMPLE_LOCATIONS = {
    "Select a demo site...": None,
    "AlUla / Sharaan Canyon (Saudi Arabia)": (38.035, 26.645, 5.0, 5.0),
    "Abha / Al-Soudah Mountains (Saudi Arabia)": (42.370, 18.270, 5.0, 5.0),
    "Edge of the World / Tuwaiq (Riyadh, KSA)": (45.992, 24.945, 5.0, 5.0),
    "Hatta Mountains (UAE)": (56.120, 24.800, 5.0, 5.0),
    "Grand Canyon Rim (USA - 3DEP 10m)": (-112.140, 36.060, 5.0, 5.0),
    "Zermatt / Matterhorn Valley (Alps)": (7.705, 45.985, 5.0, 5.0),
}


def _init_session_state() -> None:
    defaults = {
        "map_center": list(_DEFAULT_KSA_CENTER),
        "map_zoom": _DEFAULT_KSA_ZOOM,
        "map_nonce": 0,
        "fly_toggle": False,
        "drawn_aoi": None,
        "_last_map_draw_json": None,
        "dem_cache": {},
        "overlay_cache": {},
        "active_dem": None,
        "active_contours": None,
        "active_style": None,
        "export_cache": {},
        "last_preset": "Cyber Survey (Amber + Cyan)",
        "major_color": "#F59E0B",
        "minor_color": "#38BDF8",
        "label_color": "#FEF3C7",
        "label_halo_color": "#0B1220",
        "place_query_input": "",
        "_last_searched_query": "",
        "place_suggestions": [],
        "selected_place_label": "",
        "goto_lat": _DEFAULT_RIYADH_LAT,
        "goto_lon": _DEFAULT_RIYADH_LON,
        "goto_zoom": 12,
        "sb_center_lat": _DEFAULT_RIYADH_LAT,
        "sb_center_lon": _DEFAULT_RIYADH_LON,
        "aoi_mode": "Draw on Map",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_session_state()


@st.cache_data(ttl=1800, show_spinner=False)
def _cached_place_search(query: str) -> list[dict]:
    """Cache city/place autocomplete queries across reruns."""
    hits = search_place_suggestions(query, max_results=6)
    return [asdict(h) for h in hits]


def _set_map_view(lat: float, lon: float, zoom: int) -> None:
    """Update map view coordinates; micro-epsilon guarantees re-centering if panned away."""
    st.session_state["fly_toggle"] = not st.session_state["fly_toggle"]
    eps = 1e-7 if st.session_state["fly_toggle"] else 0.0
    st.session_state["map_center"] = [round(float(lat), 6) + eps, round(float(lon), 6)]
    st.session_state["map_zoom"] = int(zoom)


def _select_suggestion_cb(sug: dict) -> None:
    """Callback when user clicks a city/place suggestion pill."""
    lat = float(sug["lat"])
    lon = float(sug["lon"])
    zoom = int(sug["zoom"])
    _set_map_view(lat, lon, zoom)
    st.session_state["goto_lat"] = round(lat, 5)
    st.session_state["goto_lon"] = round(lon, 5)
    st.session_state["goto_zoom"] = zoom if zoom in (5, 6, 8, 10, 11, 12, 13, 14, 15) else 12
    st.session_state["sb_center_lat"] = round(lat, 5)
    st.session_state["sb_center_lon"] = round(lon, 5)
    st.session_state["selected_place_label"] = f"{sug['label']} ({lat:.4f}, {lon:.4f})"
    st.session_state["place_suggestions"] = []


def _dismiss_suggestions_cb() -> None:
    st.session_state["place_suggestions"] = []


def _fly_to_goto_cb() -> None:
    lat = float(st.session_state["goto_lat"])
    lon = float(st.session_state["goto_lon"])
    zoom = int(st.session_state["goto_zoom"])
    _set_map_view(lat, lon, zoom)
    st.session_state["sb_center_lat"] = round(lat, 5)
    st.session_state["sb_center_lon"] = round(lon, 5)
    st.session_state["selected_place_label"] = f"Coordinates ({lat:.5f}, {lon:.5f})"


def _create_box_at_goto_cb() -> None:
    lat = float(st.session_state["goto_lat"])
    lon = float(st.session_state["goto_lon"])
    poly = center_box_to_polygon(lon, lat, 4.0, 4.0)
    st.session_state["drawn_aoi"] = poly
    st.session_state["aoi_mode"] = "Draw on Map"
    st.session_state["sb_center_lat"] = round(lat, 5)
    st.session_state["sb_center_lon"] = round(lon, 5)
    _set_map_view(lat, lon, 12)
    st.session_state["selected_place_label"] = f"4×4 km AOI at ({lat:.5f}, {lon:.5f})"


def _demo_site_cb() -> None:
    pick = st.session_state.get("demo_site_select", "Select a demo site...")
    coords = SAMPLE_LOCATIONS.get(pick)
    if coords is None:
        return
    dlon, dlat, dw, dh = coords
    st.session_state["drawn_aoi"] = center_box_to_polygon(dlon, dlat, dw, dh)
    st.session_state["aoi_mode"] = "Draw on Map"
    st.session_state["goto_lat"] = round(dlat, 5)
    st.session_state["goto_lon"] = round(dlon, 5)
    st.session_state["goto_zoom"] = 12
    st.session_state["sb_center_lat"] = round(dlat, 5)
    st.session_state["sb_center_lon"] = round(dlon, 5)
    st.session_state["selected_place_label"] = f"{pick} ({dlat:.4f}, {dlon:.4f})"
    _set_map_view(dlat, dlon, 12)


def _clear_drawn_aoi_cb() -> None:
    st.session_state["drawn_aoi"] = None
    st.session_state["_last_map_draw_json"] = None
    st.session_state["map_nonce"] += 1
    st.session_state["active_dem"] = None
    st.session_state["active_contours"] = None
    st.session_state["export_cache"] = {}


def _style_signature(style: ContourStyleConfig) -> str:
    payload = json.dumps(asdict(style), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _get_or_build_export(
    key: str, builder_fn, result: ContourResult, style: ContourStyleConfig
) -> bytes | None:
    cache_key = f"{id(result)}_{_style_signature(style)}_{key}"
    cache = st.session_state["export_cache"]
    if cache_key not in cache:
        try:
            cache[cache_key] = builder_fn()
        except Exception as exc:
            st.error(f"Could not generate {key}: {exc}")
            return None
    return cache[cache_key]


def _build_invariant_base_map() -> folium.Map:
    """Build a deterministic base Folium map so sidebar reruns never reload tiles."""
    fmap = folium.Map(
        location=list(_DEFAULT_KSA_CENTER),
        zoom_start=_DEFAULT_KSA_ZOOM,
        tiles=None,
        control_scale=True,
    )

    tl_osm = folium.TileLayer(
        tiles="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
        attr="OpenStreetMap contributors",
        name="OpenStreetMap (Streets)",
        show=True,
    )
    tl_osm._id = "osm_streets"
    tl_osm.add_to(fmap)

    tl_sat = folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery",
        name="Satellite Imagery",
        show=False,
    )
    tl_sat._id = "esri_sat"
    tl_sat.add_to(fmap)

    tl_topo = folium.TileLayer(
        tiles="https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png",
        attr="OpenTopoMap (CC-BY-SA)",
        name="Topographic (OpenTopoMap)",
        show=False,
    )
    tl_topo._id = "open_topo"
    tl_topo.add_to(fmap)

    tl_dark = folium.TileLayer(
        tiles="https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png",
        attr="CartoDB Dark Matter",
        name="Dark CAD Base",
        show=False,
    )
    tl_dark._id = "carto_dark"
    tl_dark.add_to(fmap)

    tl_roads = folium.TileLayer(
        tiles="https://services.arcgisonline.com/ArcGIS/rest/services/Reference/World_Transportation/MapServer/tile/{z}/{y}/{x}",
        attr="Esri Roads & Labels",
        name="Street & Road Labels Overlay",
        overlay=True,
        show=False,
    )
    tl_roads._id = "esri_roads"
    tl_roads.add_to(fmap)

    Draw(
        export=False,
        position="topleft",
        draw_options={
            "polyline": False,
            "circle": False,
            "circlemarker": False,
            "marker": False,
            "polygon": {"shapeOptions": {"color": "#22D3EE", "weight": 2}},
            "rectangle": {"shapeOptions": {"color": "#22D3EE", "weight": 2}},
        },
        edit_options={"edit": True, "remove": True},
    ).add_to(fmap)

    MousePosition(position="bottomleft", prefix="Lat / Lon:", num_digits=5).add_to(fmap)
    MiniMap(toggle_display=True, position="bottomright", minimized=True).add_to(fmap)
    Fullscreen(position="topright").add_to(fmap)
    return fmap


def _build_overlay_feature_groups(
    preview_aoi,
    active_dem: DEMFetchResult | None,
    active_contours: ContourResult | None,
    draw_style: ContourStyleConfig,
    show_dem_overlay: bool,
    dem_overlay_mode: str,
) -> list[folium.FeatureGroup]:
    """Create dynamic FeatureGroups overlaid via feature_group_to_add without map reloads."""
    groups: list[folium.FeatureGroup] = []

    if active_dem is not None and show_dem_overlay:
        ov_key = f"{id(active_dem)}_{dem_overlay_mode}"
        ov_cache = st.session_state["overlay_cache"]
        if ov_key not in ov_cache:
            ov_cache.clear()
            ov_cache[ov_key] = build_dem_overlay_image(active_dem, mode=dem_overlay_mode)
        rgba_img, img_bounds = ov_cache[ov_key]
        fg_dem = folium.FeatureGroup(name=f"DEM {dem_overlay_mode}", show=True)
        folium.raster_layers.ImageOverlay(
            image=rgba_img,
            bounds=img_bounds,
            mercator_project=True,
            opacity=0.72,
            name=f"DEM {dem_overlay_mode}",
        ).add_to(fg_dem)
        groups.append(fg_dem)

    if preview_aoi is not None:
        fg_aoi = folium.FeatureGroup(name="AOI Boundary", show=True)
        folium.GeoJson(
            mapping(preview_aoi),
            style_function=lambda _: {
                "color": "#22D3EE",
                "weight": 2.2,
                "dashArray": "6, 4",
                "fillColor": "#06B6D4",
                "fillOpacity": 0.06,
            },
        ).add_to(fg_aoi)
        groups.append(fg_aoi)

    if active_contours is not None:
        wgs_gdf = active_contours.contours_wgs84_gdf

        minor_wgs = wgs_gdf[wgs_gdf["IS_MAJOR"] == 0]
        if not minor_wgs.empty:
            minor_vis = minor_wgs[["ELEV", "TYPE", "LABEL", "UNIT", "geometry"]].copy()
            if len(minor_vis) > 1500:
                minor_vis["geometry"] = minor_vis.geometry.simplify(0.00003, preserve_topology=False)
            minor_dash = "6, 5" if draw_style.minor_line_style == "Dashed" else None
            fg_minor = folium.FeatureGroup(name="Minor Contours", show=True)
            folium.GeoJson(
                minor_vis.__geo_interface__,
                style_function=lambda _, col=draw_style.minor_color, w=draw_style.minor_width, d=minor_dash: {
                    "color": col,
                    "weight": w,
                    "opacity": 0.85,
                    "dashArray": d,
                },
                tooltip=folium.GeoJsonTooltip(
                    fields=["TYPE", "LABEL", "UNIT"],
                    aliases=["Contour:", "Elevation:", "Unit:"],
                ),
            ).add_to(fg_minor)
            groups.append(fg_minor)

        major_wgs = wgs_gdf[wgs_gdf["IS_MAJOR"] == 1]
        if not major_wgs.empty:
            major_vis = major_wgs[["ELEV", "TYPE", "LABEL", "UNIT", "geometry"]].copy()
            if len(major_vis) > 1200:
                major_vis["geometry"] = major_vis.geometry.simplify(0.00003, preserve_topology=False)
            major_dash = "8, 5" if draw_style.major_line_style == "Dashed" else None
            fg_major = folium.FeatureGroup(name="Major Contours", show=True)
            folium.GeoJson(
                major_vis.__geo_interface__,
                style_function=lambda _, col=draw_style.major_color, w=draw_style.major_width, d=major_dash: {
                    "color": col,
                    "weight": w,
                    "opacity": 0.96,
                    "dashArray": d,
                },
                tooltip=folium.GeoJsonTooltip(
                    fields=["TYPE", "LABEL", "UNIT"],
                    aliases=["Contour:", "Elevation:", "Unit:"],
                ),
            ).add_to(fg_major)
            groups.append(fg_major)

        if draw_style.show_labels and not active_contours.labels_wgs84_gdf.empty:
            fg_labels = folium.FeatureGroup(name="Contour Labels", show=True)
            lbl_df = active_contours.labels_wgs84_gdf
            if len(lbl_df) > 180:
                lbl_df = lbl_df.iloc[:: max(1, len(lbl_df) // 180)]
            text_shadow = (
                f"text-shadow: -1px -1px 0 {draw_style.label_halo_color}, "
                f"1px -1px 0 {draw_style.label_halo_color}, "
                f"-1px 1px 0 {draw_style.label_halo_color}, "
                f"1px 1px 0 {draw_style.label_halo_color};"
                if draw_style.label_halo
                else ""
            )
            for _, row in lbl_df.iterrows():
                pt = row.geometry
                if pt is None or pt.is_empty:
                    continue
                rot = -float(row["ANGLE"])
                txt_html = (
                    f'<div style="font-family:monospace;font-weight:700;'
                    f'font-size:{draw_style.label_font_size:.1f}px;'
                    f'color:{draw_style.label_color};white-space:nowrap;'
                    f'transform:translate(-50%,-50%) rotate({rot:.1f}deg);'
                    f'{text_shadow}">{html.escape(str(row["TEXT"]))}</div>'
                )
                folium.Marker(
                    location=[pt.y, pt.x],
                    icon=folium.DivIcon(html=txt_html, icon_size=(0, 0), icon_anchor=(0, 0)),
                ).add_to(fg_labels)
            groups.append(fg_labels)

    return groups


# ---------------------------------------------------------------------------
# Sidebar Controls (QGIS / CAD Toolbox)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🧭 GIS & CAD Toolbox")

    # 1. AOI INPUT
    st.markdown('<div class="tc-sidebar-section">1. Area of Interest (0.05 – 100 km²)</div>', unsafe_allow_html=True)
    aoi_mode = st.radio(
        "Selection Mode",
        ["Draw on Map", "Center + Size (km)", "Bounding Box (Lat/Lon)", "Upload AOI File"],
        key="aoi_mode",
        label_visibility="collapsed",
    )

    candidate_aoi = None
    aoi_parse_error = None

    if aoi_mode == "Draw on Map":
        st.caption("Use the rectangle/polygon tool on the map, or click 'Set 4×4 km Box Here' above the map.")
        if st.session_state["drawn_aoi"] is not None:
            candidate_aoi = st.session_state["drawn_aoi"]
            st.button("Clear Selected Area", on_click=_clear_drawn_aoi_cb, use_container_width=True)
        else:
            st.info("No polygon selected yet. Draw on the map, pick a demo site, or enter Lat/Lon.")

    elif aoi_mode == "Center + Size (km)":
        c1, c2 = st.columns(2)
        c_lat = c1.number_input("Center Lat (°)", min_value=-85.0, max_value=85.0, format="%.5f", key="sb_center_lat")
        c_lon = c2.number_input("Center Lon (°)", min_value=-180.0, max_value=180.0, format="%.5f", key="sb_center_lon")
        s1, s2 = st.columns(2)
        w_km = s1.number_input("Width (km)", min_value=0.3, max_value=20.0, value=4.0, step=0.5)
        h_km = s2.number_input("Height (km)", min_value=0.3, max_value=20.0, value=4.0, step=0.5)
        try:
            candidate_aoi = center_box_to_polygon(c_lon, c_lat, w_km, h_km)
        except Exception as exc:
            aoi_parse_error = str(exc)
        if st.button("🎯 Focus Map on Center", use_container_width=True):
            _set_map_view(c_lat, c_lon, 12)

    elif aoi_mode == "Bounding Box (Lat/Lon)":
        b1, b2 = st.columns(2)
        min_lat = b1.number_input("South Lat (°)", min_value=-85.0, max_value=85.0, value=24.69000, format="%.5f")
        max_lat = b2.number_input("North Lat (°)", min_value=-85.0, max_value=85.0, value=24.73000, format="%.5f")
        b3, b4 = st.columns(2)
        min_lon = b3.number_input("West Lon (°)", min_value=-180.0, max_value=180.0, value=46.65000, format="%.5f")
        max_lon = b4.number_input("East Lon (°)", min_value=-180.0, max_value=180.0, value=46.70000, format="%.5f")
        try:
            candidate_aoi = bbox_to_polygon(min_lon, min_lat, max_lon, max_lat)
        except Exception as exc:
            aoi_parse_error = str(exc)
        if candidate_aoi is not None and st.button("🎯 Focus Map on Box", use_container_width=True):
            _set_map_view(0.5 * (min_lat + max_lat), 0.5 * (min_lon + max_lon), 12)

    else:  # Upload AOI File
        uploaded_aoi = st.file_uploader(
            "Upload GeoJSON, KML, KMZ, GPKG, or Zipped Shapefile (.zip)",
            type=["geojson", "json", "kml", "kmz", "gpkg", "zip"],
        )
        if uploaded_aoi is not None:
            try:
                candidate_aoi = parse_uploaded_aoi(uploaded_aoi.read(), uploaded_aoi.name)
            except Exception as exc:
                aoi_parse_error = str(exc)

    # 2. DEM / DSM SOURCE
    st.markdown('<div class="tc-sidebar-section">2. Elevation Model (DEM / DSM)</div>', unsafe_allow_html=True)
    source_keys = list(DEM_SOURCES.keys())
    selected_source_key = st.selectbox(
        "Elevation Dataset",
        source_keys,
        format_func=lambda k: DEM_SOURCES[k].name,
        label_visibility="collapsed",
    )
    src_spec = DEM_SOURCES[selected_source_key]
    st.markdown(
        f"""<div class="tc-source-card">
        <b>Type:</b> {html.escape(src_spec.model_type)}<br>
        <b>Resolution:</b> {html.escape(src_spec.resolution_label)} &bull; <b>Coverage:</b> {html.escape(src_spec.coverage)}<br>
        <span style="color:#94A3B8;">{html.escape(src_spec.description)}</span>
        </div>""",
        unsafe_allow_html=True,
    )

    opentopo_demtype = "COP30"
    opentopo_api_key = ""
    custom_tiff_bytes: bytes | None = None
    use_custom_full_extent = False

    if src_spec.requires_api_key:
        opentopo_demtype = st.selectbox(
            "OpenTopography Catalog Model",
            ["COP30", "COP90", "SRTMGL1", "SRTMGL3", "AW3D30", "NASADEM", "EU_DEM", "SRTM15Plus"],
        )
        secret_key = ""
        try:
            secret_key = st.secrets.get("OPENTOPO_API_KEY", "")
        except Exception:
            secret_key = ""
        opentopo_api_key = st.text_input(
            "OpenTopography API Key",
            value=secret_key,
            type="password",
            help="Free key from portal.opentopography.org (or store OPENTOPO_API_KEY in Streamlit secrets).",
        )

    if src_spec.is_upload:
        uploaded_tif = st.file_uploader(
            "Upload GeoTIFF DEM / DSM (.tif / .tiff)",
            type=["tif", "tiff"],
        )
        if uploaded_tif is not None:
            custom_tiff_bytes = uploaded_tif.read()
        use_custom_full_extent = st.checkbox(
            "Use uploaded GeoTIFF full extent (if no AOI drawn)",
            value=candidate_aoi is None,
        )

    # 3. CONTOURS & SMOOTHING
    st.markdown('<div class="tc-sidebar-section">3. Contours & Terrain Smoothing</div>', unsafe_allow_html=True)
    u_col1, u_col2 = st.columns(2)
    units = u_col1.selectbox("Elevation Units", ["Meters", "Feet"])
    minor_interval = u_col2.number_input(
        f"Minor Interval ({'m' if units == 'Meters' else 'ft'})",
        min_value=0.25,
        max_value=500.0,
        value=5.0 if units == "Meters" else 10.0,
        step=0.5,
    )
    m_col1, m_col2 = st.columns(2)
    major_every = m_col1.number_input("Major Every Nth", min_value=2, max_value=20, value=5, step=1)
    smoothing_choice = m_col2.selectbox("Smoothing", ["Yes", "No"], index=0)

    smoothing_enabled = smoothing_choice == "Yes"
    smoothing_strength = "Light"
    if smoothing_enabled:
        smoothing_strength = st.select_slider(
            "Smoothing Strength",
            options=["Light", "Medium", "Strong"],
            value="Light",
            help="Smooths 30 m pixel stair-stepping into clean CAD curves.",
        )
    st.caption(
        f"Major Index Contour every **{minor_interval * major_every:g} {'m' if units == 'Meters' else 'ft'}**"
    )

    # 4. LINE & LABEL STYLING + LIVE PREVIEW
    st.markdown('<div class="tc-sidebar-section">4. Line & Label Styling</div>', unsafe_allow_html=True)
    preset_choice = st.selectbox(
        "Color Theme Preset",
        list(STYLE_PRESETS.keys()),
        index=list(STYLE_PRESETS.keys()).index(st.session_state["last_preset"]),
    )
    if preset_choice != st.session_state["last_preset"]:
        st.session_state["last_preset"] = preset_choice
        preset_vals = STYLE_PRESETS.get(preset_choice)
        if preset_vals:
            for pk, pv in preset_vals.items():
                st.session_state[pk] = pv

    with st.expander("Line Colors, Weights & Styles", expanded=True):
        lc1, lc2 = st.columns(2)
        major_color = lc1.color_picker("Major Color", key="major_color")
        minor_color = lc2.color_picker("Minor Color", key="minor_color")

        lw1, lw2 = st.columns(2)
        major_width = lw1.slider("Major Width", 1.0, 5.0, 2.2, 0.2)
        minor_width = lw2.slider("Minor Width", 0.5, 3.0, 1.0, 0.1)

        ls1, ls2 = st.columns(2)
        major_line_style = ls1.selectbox("Major Pattern", ["Solid", "Dashed"], index=0)
        minor_line_style = ls2.selectbox("Minor Pattern", ["Solid", "Dashed"], index=0)

    with st.expander("Contour Text & Label Styling", expanded=True):
        show_labels = st.selectbox("Contour Elevation Labels", ["Yes", "No"], index=0) == "Yes"
        lbl1, lbl2 = st.columns(2)
        label_color = lbl1.color_picker("Text Color", key="label_color")
        label_halo_color = lbl2.color_picker("Halo Color", key="label_halo_color")

        lf1, lf2 = st.columns(2)
        label_font_size = lf1.slider("Preview Font Size", 7.0, 15.0, 9.5, 0.5)
        label_cad_height = lf2.number_input("CAD Text Height (m)", 1.0, 100.0, 10.0, 1.0)

        lh1, lh2 = st.columns(2)
        label_halo = lh1.checkbox("Text Halo Outline", value=True)
        label_include_unit = lh2.checkbox("Show Unit (m/ft)", value=False)
        label_spacing_m = st.slider("Label Spacing (m)", 120, 1500, 420, 30)

    style_cfg = ContourStyleConfig(
        units=units,
        minor_interval=float(minor_interval),
        major_every=int(major_every),
        smoothing_enabled=smoothing_enabled,
        smoothing_strength=smoothing_strength,  # type: ignore[arg-type]
        major_color=major_color,
        minor_color=minor_color,
        major_width=float(major_width),
        minor_width=float(minor_width),
        major_line_style=major_line_style,  # type: ignore[arg-type]
        minor_line_style=minor_line_style,  # type: ignore[arg-type]
        show_labels=show_labels,
        label_color=label_color,
        label_font_size=float(label_font_size),
        label_halo=bool(label_halo),
        label_halo_color=label_halo_color,
        label_spacing_m=float(label_spacing_m),
        label_include_unit=bool(label_include_unit),
        label_cad_height=float(label_cad_height),
    )

    st.markdown(build_style_swatch_html(style_cfg, dark_bg=True), unsafe_allow_html=True)

    # 5. COORDINATE SYSTEM
    st.markdown('<div class="tc-sidebar-section">5. Output Projection (CRS)</div>', unsafe_allow_html=True)
    crs_mode = st.selectbox(
        "Coordinate Reference System",
        ["Auto UTM (Meters)", "WGS84 (EPSG:4326)", "Custom EPSG"],
        label_visibility="collapsed",
    )
    custom_epsg = None
    if crs_mode == "Custom EPSG":
        custom_epsg = int(st.number_input("EPSG Code", min_value=2000, max_value=99999, value=3857, step=1))

    # Validation readout
    aoi_valid = False
    area_km2 = 0.0
    aoi_msg = "Select or draw an Area of Interest (0.05 – 100 km²)."
    if aoi_parse_error:
        aoi_msg = aoi_parse_error
    elif candidate_aoi is not None:
        aoi_valid, area_km2, aoi_msg = validate_aoi_area(candidate_aoi)
    elif src_spec.is_upload and use_custom_full_extent and custom_tiff_bytes is not None:
        aoi_valid = True
        aoi_msg = "Using full extent of uploaded GeoTIFF."

    if aoi_parse_error:
        st.error(aoi_msg)
    elif candidate_aoi is not None:
        if aoi_valid:
            utm_guess = detect_utm_epsg(candidate_aoi.centroid.x, candidate_aoi.centroid.y)
            st.success(f"{aoi_msg} • Auto UTM: EPSG:{utm_guess}")
        else:
            st.warning(aoi_msg)

    generate_clicked = st.button(
        "⚡ Generate Contours",
        type="primary",
        use_container_width=True,
        disabled=not (aoi_valid or (src_spec.is_upload and use_custom_full_extent and custom_tiff_bytes is not None)),
    )

# ---------------------------------------------------------------------------
# Handle Generation Action (with smart DEM caching)
# ---------------------------------------------------------------------------
if generate_clicked:
    try:
        if candidate_aoi is None and not (src_spec.is_upload and use_custom_full_extent):
            raise ValueError("Please define an Area of Interest first.")

        if candidate_aoi is not None:
            target_epsg, crs_label = resolve_target_crs(candidate_aoi, crs_mode, custom_epsg)
            aoi_wkt_hash = hashlib.md5(candidate_aoi.wkt.encode("utf-8")).hexdigest()[:12]
        else:
            target_epsg = 4326 if crs_mode == "WGS84 (EPSG:4326)" else (custom_epsg or 4326)
            crs_label = f"EPSG:{target_epsg}"
            aoi_wkt_hash = "full_raster"

        tif_hash = hashlib.md5(custom_tiff_bytes).hexdigest()[:10] if custom_tiff_bytes else "none"
        dem_cache_key = (
            f"{selected_source_key}|{aoi_wkt_hash}|{target_epsg}|"
            f"{opentopo_demtype}|{tif_hash}|{use_custom_full_extent}"
        )

        with st.spinner(f"Fetching {src_spec.name} and building 3D contours..."):
            if dem_cache_key in st.session_state["dem_cache"]:
                dem_res: DEMFetchResult = st.session_state["dem_cache"][dem_cache_key]
            else:
                fallback_aoi = candidate_aoi if candidate_aoi is not None else box(-1, -1, 1, 1)
                if candidate_aoi is None and crs_mode == "Auto UTM (Meters)":
                    from rasterio.io import MemoryFile
                    from rasterio.warp import transform_bounds

                    with MemoryFile(custom_tiff_bytes) as mf, mf.open() as ds:
                        w_bounds = transform_bounds(ds.crs, "EPSG:4326", *ds.bounds)
                        fallback_aoi = box(*w_bounds)
                        target_epsg, crs_label = resolve_target_crs(
                            fallback_aoi, crs_mode, custom_epsg
                        )

                dem_res = fetch_dem_for_aoi(
                    source_key=selected_source_key,
                    aoi_wgs84=fallback_aoi,
                    target_epsg=target_epsg,
                    crs_label=crs_label,
                    opentopo_demtype=opentopo_demtype,
                    opentopo_api_key=opentopo_api_key,
                    custom_tiff_bytes=custom_tiff_bytes,
                    use_custom_full_extent=use_custom_full_extent,
                )
                if len(st.session_state["dem_cache"]) >= 3:
                    oldest_key = next(iter(st.session_state["dem_cache"]))
                    del st.session_state["dem_cache"][oldest_key]
                st.session_state["dem_cache"][dem_cache_key] = dem_res

            contour_res = generate_contours(dem_res, style_cfg)
            st.session_state["active_dem"] = dem_res
            st.session_state["active_contours"] = contour_res
            st.session_state["active_style"] = style_cfg
            st.session_state["export_cache"] = {}
            c = dem_res.aoi_wgs84.centroid
            _set_map_view(c.y, c.x, 12)
    except Exception as exc:
        st.error(f"Generation failed: {exc}")

active_dem: DEMFetchResult | None = st.session_state.get("active_dem")
active_contours: ContourResult | None = st.session_state.get("active_contours")

# ---------------------------------------------------------------------------
# Header Banner
# ---------------------------------------------------------------------------
badge_area = (
    f"{active_dem.area_km2:.2f} km²"
    if active_dem is not None
    else (f"{area_km2:.2f} km²" if candidate_aoi is not None else "No AOI")
)
badge_crs = f"EPSG:{active_dem.crs_epsg}" if active_dem is not None else crs_mode
badge_status = (
    f"{active_contours.major_count} Major / {active_contours.minor_count} Minor"
    if active_contours is not None
    else "Ready"
)

st.markdown(
    f"""
<div class="tc-banner">
  <div>
    <div class="tc-title">🗻 TerraContour Studio</div>
    <div class="tc-subtitle">QGIS &amp; AutoCAD Terrain Contour Generator &bull; Global Free DEM / DSM Models</div>
  </div>
  <div class="tc-badges">
    <span class="tc-badge">Model: {html.escape(src_spec.name.split('(')[0].strip())}</span>
    <span class="tc-badge">Area: {html.escape(badge_area)}</span>
    <span class="tc-badge">CRS: {html.escape(badge_crs)}</span>
    <span class="tc-badge tc-badge-amber">{html.escape(badge_status)}</span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Main Tabs (QGIS Map Canvas | CAD Vector Preview | Export Center)
# ---------------------------------------------------------------------------
tab_map, tab_cad, tab_export = st.tabs(
    ["🗺️ QGIS Map Canvas (OSM & Satellite)", "📐 CAD / Vector Preview", "📦 Export Center (CAD & GIS)"]
)

with tab_map:
    # Row 1: City / Place Autocomplete Search & Demo Sites
    nav1, nav2, nav3 = st.columns([2.5, 0.9, 1.8])
    place_query = nav1.text_input(
        "Search City or Place",
        key="place_query_input",
        placeholder="Type city or place (e.g. Karachi, Riyadh, AlUla) and press Enter...",
        label_visibility="collapsed",
    )
    search_clicked = nav2.button("🔍 Search", use_container_width=True)
    nav3.selectbox(
        "Demo Sites",
        list(SAMPLE_LOCATIONS.keys()),
        key="demo_site_select",
        on_change=_demo_site_cb,
        label_visibility="collapsed",
    )

    q_clean = place_query.strip()
    if (search_clicked and q_clean) or (
        q_clean and q_clean != st.session_state.get("_last_searched_query", "")
    ):
        st.session_state["_last_searched_query"] = q_clean
        with st.spinner("Searching matching cities & places..."):
            found = _cached_place_search(q_clean)
        st.session_state["place_suggestions"] = found
        if not found:
            st.warning(f"No locations matched '{q_clean}'. Try another spelling or use Latitude / Longitude below.")

    suggestions = st.session_state.get("place_suggestions") or []
    if suggestions:
        st.markdown('<div class="tc-suggest-hdr">📍 Matching Locations — click a suggestion to jump to that city:</div>', unsafe_allow_html=True)
        cols_per_row = 3
        for start in range(0, len(suggestions), cols_per_row):
            chunk = suggestions[start : start + cols_per_row]
            row_cols = st.columns(cols_per_row)
            for idx, sug in enumerate(chunk):
                btn_lbl = f"📍 {sug['label']} ({sug['lat']:.2f}, {sug['lon']:.2f})"
                row_cols[idx].button(
                    btn_lbl,
                    key=f"sug_btn_{start + idx}_{sug['lat']:.4f}_{sug['lon']:.4f}",
                    on_click=_select_suggestion_cb,
                    args=(sug,),
                    use_container_width=True,
                )
        st.button("✕ Hide Suggestions", on_click=_dismiss_suggestions_cb)

    # Row 2: Direct Latitude & Longitude Locator Boxes
    g1, g2, g3, g4, g5 = st.columns([1.2, 1.2, 0.85, 1.15, 1.35])
    g1.number_input(
        "Latitude (°)",
        min_value=-85.0,
        max_value=85.0,
        step=0.01,
        format="%.5f",
        key="goto_lat",
    )
    g2.number_input(
        "Longitude (°)",
        min_value=-180.0,
        max_value=180.0,
        step=0.01,
        format="%.5f",
        key="goto_lon",
    )
    g3.selectbox(
        "Zoom Level",
        [5, 6, 8, 10, 11, 12, 13, 14, 15],
        key="goto_zoom",
    )
    g4.markdown("<div style='height:27px;'></div>", unsafe_allow_html=True)
    g4.button("🎯 Go to Lat / Lon", on_click=_fly_to_goto_cb, use_container_width=True)
    g5.markdown("<div style='height:27px;'></div>", unsafe_allow_html=True)
    g5.button(
        "📐 Set 4×4 km AOI Here",
        on_click=_create_box_at_goto_cb,
        use_container_width=True,
        help="Creates a 4 km × 4 km Area of Interest centered on the Latitude and Longitude above.",
    )

    if st.session_state.get("selected_place_label"):
        st.caption(f"Active Map Focus: **{st.session_state['selected_place_label']}** — use the layer switcher on the top-right of the map to toggle OpenStreetMap, Satellite, or Topo.")

    # Overlay Controls only when contours exist
    if active_dem is not None and active_contours is not None:
        oc1, oc2, oc3 = st.columns([1.3, 1.3, 1.3])
        show_dem_overlay = oc1.checkbox("DEM Hillshade Tint", value=True)
        dem_overlay_mode = oc2.selectbox(
            "Overlay Style", ["Hillshade + Terrain Tint", "Hillshade Only"], label_visibility="collapsed"
        )
        if oc3.button(
            "🔄 Refresh Styles Only",
            use_container_width=True,
            help="Re-apply interval, smoothing, colors & labels without re-downloading DEM",
        ):
            try:
                refreshed = generate_contours(active_dem, style_cfg)
                st.session_state["active_contours"] = refreshed
                st.session_state["active_style"] = style_cfg
                st.session_state["export_cache"] = {}
                active_contours = refreshed
                st.toast("Contours & labels updated in place!")
            except Exception as exc:
                st.error(f"Style update failed: {exc}")
    else:
        show_dem_overlay = False
        dem_overlay_mode = "Hillshade + Terrain Tint"

    # Build invariant base map + dynamic FeatureGroups (prevents full map reloads!)
    base_fmap = _build_invariant_base_map()
    preview_aoi = active_dem.aoi_wgs84 if active_dem is not None else candidate_aoi
    draw_style: ContourStyleConfig = st.session_state.get("active_style") or style_cfg
    overlay_groups = _build_overlay_feature_groups(
        preview_aoi=preview_aoi,
        active_dem=active_dem,
        active_contours=active_contours,
        draw_style=draw_style,
        show_dem_overlay=show_dem_overlay,
        dem_overlay_mode=dem_overlay_mode,
    )

    map_out = st_folium(
        base_fmap,
        width=None,
        height=560,
        center=(float(st.session_state["map_center"][0]), float(st.session_state["map_center"][1])),
        zoom=int(st.session_state["map_zoom"]),
        feature_group_to_add=overlay_groups if overlay_groups else None,
        layer_control=folium.LayerControl(position="topright", collapsed=False),
        returned_objects=["last_active_drawing", "all_drawings"],
        key=f"qgis_map_canvas_{st.session_state['map_nonce']}",
    )

    if aoi_mode == "Draw on Map" and map_out:
        all_drawings = map_out.get("all_drawings")
        if all_drawings is not None:
            if len(all_drawings) == 0:
                if st.session_state.get("_last_map_draw_json") is not None:
                    st.session_state["_last_map_draw_json"] = None
                    st.session_state["drawn_aoi"] = None
                    st.rerun()
            else:
                latest_feat = all_drawings[-1]
                feat_json = json.dumps(latest_feat, sort_keys=True)
                if feat_json != st.session_state.get("_last_map_draw_json"):
                    try:
                        new_poly = parse_geojson_feature(latest_feat)
                        st.session_state["_last_map_draw_json"] = feat_json
                        st.session_state["drawn_aoi"] = new_poly
                        st.rerun()
                    except Exception:
                        pass

    # Terrain & Contour Telemetry KPIs
    if active_dem is not None and active_contours is not None:
        unit_short = "m" if active_contours.units == "Meters" else "ft"
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.markdown(
            f'<div class="tc-kpi"><div class="tc-kpi-label">Min / Max Elevation</div>'
            f'<div class="tc-kpi-val">{active_contours.min_elev_display:.1f} – {active_contours.max_elev_display:.1f} {unit_short}</div></div>',
            unsafe_allow_html=True,
        )
        k2.markdown(
            f'<div class="tc-kpi"><div class="tc-kpi-label">Terrain Relief</div>'
            f'<div class="tc-kpi-val">{active_contours.relief_display:.1f} {unit_short}</div></div>',
            unsafe_allow_html=True,
        )
        k3.markdown(
            f'<div class="tc-kpi"><div class="tc-kpi-label">Major / Minor Lines</div>'
            f'<div class="tc-kpi-val">{active_contours.major_count} / {active_contours.minor_count}</div></div>',
            unsafe_allow_html=True,
        )
        k4.markdown(
            f'<div class="tc-kpi"><div class="tc-kpi-label">Total Contour Length</div>'
            f'<div class="tc-kpi-val">{active_contours.total_length_km:.1f} km</div></div>',
            unsafe_allow_html=True,
        )
        k5.markdown(
            f'<div class="tc-kpi"><div class="tc-kpi-label">Grid Resolution</div>'
            f'<div class="tc-kpi-val">{active_dem.pixel_size_m:.1f} m ({active_dem.elevation.shape[1]}×{active_dem.elevation.shape[0]})</div></div>',
            unsafe_allow_html=True,
        )

        if active_dem.warnings:
            for w in active_dem.warnings:
                st.info(w)

with tab_cad:
    if active_contours is None:
        st.info(
            "Draw or define an Area of Interest in the sidebar and click **Generate Contours** "
            "to inspect the CAD / Vector preview and layer table."
        )
    else:
        cad_top1, cad_top2 = st.columns([2, 1])
        cad_theme = cad_top1.radio(
            "CAD Preview Canvas",
            ["Dark AutoCAD Model-Space", "Light Paper Print Layout"],
            horizontal=True,
        )
        if cad_top2.button("🎨 Update Preview With Current Styles", use_container_width=True):
            try:
                refreshed = generate_contours(active_dem, style_cfg)
                st.session_state["active_contours"] = refreshed
                st.session_state["active_style"] = style_cfg
                st.session_state["export_cache"] = {}
                active_contours = refreshed
            except Exception as exc:
                st.error(f"Update failed: {exc}")

        render_style: ContourStyleConfig = st.session_state.get("active_style") or style_cfg
        cad_png = render_cad_preview_png(
            active_contours,
            render_style,
            dark_mode=(cad_theme == "Dark AutoCAD Model-Space"),
        )
        st.image(cad_png, use_container_width=True)

        st.markdown("#### Layer & Attribute Inspector")
        layer_summary = pd.DataFrame(
            [
                {
                    "Layer": "CONTOUR_MAJOR",
                    "Feature Count": active_contours.major_count,
                    "Interval": f"{active_contours.major_interval:g} {render_style.units}",
                    "Color": render_style.major_color,
                    "Pattern": render_style.major_line_style,
                },
                {
                    "Layer": "CONTOUR_MINOR",
                    "Feature Count": active_contours.minor_count,
                    "Interval": f"{active_contours.minor_interval:g} {render_style.units}",
                    "Color": render_style.minor_color,
                    "Pattern": render_style.minor_line_style,
                },
                {
                    "Layer": "CONTOUR_LABELS",
                    "Feature Count": len(active_contours.labels_gdf),
                    "Interval": f"Every {render_style.label_spacing_m:.0f} m" if render_style.show_labels else "Disabled",
                    "Color": render_style.label_color,
                    "Pattern": f"Text ({render_style.label_cad_height:g} m CAD)",
                },
                {
                    "Layer": "AOI_BOUNDARY",
                    "Feature Count": len(active_contours.aoi_projected_gdf),
                    "Interval": f"{active_dem.area_km2:.2f} km²",
                    "Color": "#22D3EE",
                    "Pattern": "Dashed",
                },
            ]
        )
        st.dataframe(layer_summary, use_container_width=True, hide_index=True)

        with st.expander("Sample Contour Attribute Table (First 50 Features)"):
            attr_cols = ["ELEV", "TYPE", "UNIT", "LABEL", "LSTYLE", "SOURCE"]
            st.dataframe(
                active_contours.contours_gdf[attr_cols].head(50),
                use_container_width=True,
                hide_index=True,
            )

with tab_export:
    if active_dem is None or active_contours is None:
        st.info(
            "Generate contours first to unlock AutoCAD `.dxf`, Shapefile `.shp`, "
            "GeoPackage `.gpkg`, Esri File Geodatabase `.gdb`, Google Earth `.kmz`, and GeoTIFF exports."
        )
    else:
        base_exp_style: ContourStyleConfig = st.session_state.get("active_style") or style_cfg
        kmz_clamp = st.radio(
            "Google Earth KMZ Elevation Mode",
            ["Drape on Google Earth Terrain (Clamp to Ground)", "3D Absolute Elevation (Meters)"],
            horizontal=True,
        )
        exp_style = replace(base_exp_style, kmz_clamp_to_ground=kmz_clamp.startswith("Drape"))

        st.caption(
            f"Export CRS: **EPSG:{active_contours.crs_epsg}** (Vector GIS/CAD & GeoTIFF) • "
            f"**EPSG:4326** (KMZ & GeoJSON) • Smoothing: **{'Yes (' + exp_style.smoothing_strength + ')' if exp_style.smoothing_enabled else 'No (Raw)'}**"
        )

        e1, e2 = st.columns(2)

        with e1:
            st.markdown(
                '<div class="tc-export-card"><div class="tc-export-title">📐 AutoCAD Drawing (.dxf)</div>'
                '<div class="tc-export-desc">3D layered polylines (CONTOUR_MAJOR, CONTOUR_MINOR, AOI_BOUNDARY) with true Z elevations, custom colors, dashed linetypes, and rotated elevation TEXT labels.</div></div>',
                unsafe_allow_html=True,
            )
            dxf_bytes = _get_or_build_export(
                "dxf", lambda: export_dxf_bytes(active_contours, exp_style), active_contours, exp_style
            )
            if dxf_bytes:
                st.download_button(
                    "Download AutoCAD .DXF",
                    data=dxf_bytes,
                    file_name="terracontour_3d.dxf",
                    mime="application/dxf",
                    use_container_width=True,
                )

            st.markdown(
                '<div class="tc-export-card"><div class="tc-export-title">🗂️ Esri Shapefile Bundle (.shp.zip)</div>'
                '<div class="tc-export-desc">3D PolylineZ contours.shp + contour_labels.shp + aoi_boundary.shp with .prj projection and attribute table.</div></div>',
                unsafe_allow_html=True,
            )
            shp_bytes = _get_or_build_export(
                "shp", lambda: export_shapefile_zip_bytes(active_contours), active_contours, exp_style
            )
            if shp_bytes:
                st.download_button(
                    "Download Shapefile .ZIP",
                    data=shp_bytes,
                    file_name="terracontour_shapefiles.zip",
                    mime="application/zip",
                    use_container_width=True,
                )

            st.markdown(
                '<div class="tc-export-card"><div class="tc-export-title">🌍 Google Earth (.kmz)</div>'
                '<div class="tc-export-desc">Organized Major/Minor folders with your chosen colors, line widths, elevation popups, and clean floating contour labels.</div></div>',
                unsafe_allow_html=True,
            )
            kmz_bytes = _get_or_build_export(
                f"kmz_{exp_style.kmz_clamp_to_ground}",
                lambda: export_kmz_bytes(active_contours, exp_style),
                active_contours,
                exp_style,
            )
            if kmz_bytes:
                st.download_button(
                    "Download Google Earth .KMZ",
                    data=kmz_bytes,
                    file_name="terracontour.kmz",
                    mime="application/vnd.google-earth.kmz",
                    use_container_width=True,
                )

            st.markdown(
                '<div class="tc-export-card"><div class="tc-export-title">🌐 GeoJSON (.geojson)</div>'
                '<div class="tc-export-desc">Lightweight WGS84 EPSG:4326 vector contours for web maps, QGIS, and Leaflet/Mapbox workflows.</div></div>',
                unsafe_allow_html=True,
            )
            geojson_bytes = _get_or_build_export(
                "geojson", lambda: export_geojson_bytes(active_contours), active_contours, exp_style
            )
            if geojson_bytes:
                st.download_button(
                    "Download .GEOJSON",
                    data=geojson_bytes,
                    file_name="terracontour.geojson",
                    mime="application/geo+json",
                    use_container_width=True,
                )

        with e2:
            st.markdown(
                '<div class="tc-export-card"><div class="tc-export-title">🛢️ OGC GeoPackage (.gpkg)</div>'
                '<div class="tc-export-desc">Modern single-file GIS database with separate layers for contours_all, contours_major, contours_minor, contour_labels, and aoi_boundary.</div></div>',
                unsafe_allow_html=True,
            )
            gpkg_bytes = _get_or_build_export(
                "gpkg", lambda: export_geopackage_bytes(active_contours), active_contours, exp_style
            )
            if gpkg_bytes:
                st.download_button(
                    "Download GeoPackage .GPKG",
                    data=gpkg_bytes,
                    file_name="terracontour.gpkg",
                    mime="application/geopackage+sqlite3",
                    use_container_width=True,
                )

            st.markdown(
                '<div class="tc-export-card"><div class="tc-export-title">🏛️ Esri File Geodatabase (.gdb.zip)</div>'
                '<div class="tc-export-desc">Native zipped .gdb directory written via GDAL OpenFileGDB containing Major, Minor, All, Label, and AOI feature classes for ArcGIS Pro / ArcMap.</div></div>',
                unsafe_allow_html=True,
            )
            gdb_bytes = _get_or_build_export(
                "gdb", lambda: export_filegdb_zip_bytes(active_contours), active_contours, exp_style
            )
            if gdb_bytes:
                st.download_button(
                    "Download Esri FileGDB .GDB.ZIP",
                    data=gdb_bytes,
                    file_name="terracontour_filegdb.gdb.zip",
                    mime="application/zip",
                    use_container_width=True,
                )

            st.markdown(
                '<div class="tc-export-card"><div class="tc-export-title">🗻 Clipped DEM Raster (.tif)</div>'
                '<div class="tc-export-desc">32-bit floating-point elevation GeoTIFF clipped to your AOI in the selected CRS (values in meters).</div></div>',
                unsafe_allow_html=True,
            )
            dem_tif_bytes = _get_or_build_export(
                "dem_tif",
                lambda: export_dem_geotiff_bytes(active_dem, hillshade=False),
                active_contours,
                exp_style,
            )
            if dem_tif_bytes:
                st.download_button(
                    "Download DEM .TIF",
                    data=dem_tif_bytes,
                    file_name="terracontour_dem.tif",
                    mime="image/tiff",
                    use_container_width=True,
                )

            st.markdown(
                '<div class="tc-export-card"><div class="tc-export-title">🌒 Clipped Hillshade Raster (.tif)</div>'
                '<div class="tc-export-desc">8-bit shaded relief GeoTIFF ready for QGIS, ArcGIS, or Civil 3D background underlays.</div></div>',
                unsafe_allow_html=True,
            )
            hs_tif_bytes = _get_or_build_export(
                "hs_tif",
                lambda: export_dem_geotiff_bytes(active_dem, hillshade=True),
                active_contours,
                exp_style,
            )
            if hs_tif_bytes:
                st.download_button(
                    "Download Hillshade .TIF",
                    data=hs_tif_bytes,
                    file_name="terracontour_hillshade.tif",
                    mime="image/tiff",
                    use_container_width=True,
                )
