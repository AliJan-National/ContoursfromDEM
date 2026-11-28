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

from src.contours import generate_contours, suggest_contour_interval
from src.dem_fetcher import fetch_dem_for_aoi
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
from src.geocoding import search_place_suggestions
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
    compute_terrain_slope_stats,
    render_cad_preview_png,
    render_elevation_profile_png,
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
    padding-top: 0.95rem;
    padding-bottom: 1.4rem;
    padding-left: 1.35rem;
    padding-right: 1.35rem;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0C1425 0%, #080E1B 100%);
    border-right: 1px solid #1E293B;
}
[data-testid="stSidebar"] .block-container {
    padding-top: 0.8rem;
}
.tc-banner {
    background: linear-gradient(135deg, #0F172A 0%, #15233B 55%, #0C2A3E 100%);
    border: 1px solid #1E3A5F;
    border-radius: 12px;
    padding: 13px 18px;
    margin-bottom: 10px;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    box-shadow: 0 6px 24px rgba(0, 0, 0, 0.38);
}
.tc-title {
    font-size: 1.32rem;
    font-weight: 700;
    color: #F8FAFC;
    letter-spacing: -0.01em;
    margin: 0;
}
.tc-subtitle {
    font-size: 0.82rem;
    color: #94A3B8;
    margin: 2px 0 0 0;
}
.tc-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}
.tc-badge {
    background: rgba(6, 182, 212, 0.13);
    border: 1px solid rgba(6, 182, 212, 0.38);
    color: #67E8F9;
    border-radius: 999px;
    padding: 4px 11px;
    font-size: 0.75rem;
    font-weight: 600;
}
.tc-badge-amber {
    background: rgba(245, 158, 11, 0.13);
    border: 1px solid rgba(245, 158, 11, 0.38);
    color: #FCD34D;
}
.tc-source-card {
    background: #121D33;
    border: 1px solid #24344D;
    border-left: 3px solid #06B6D4;
    border-radius: 8px;
    padding: 8px 10px;
    margin: 5px 0 8px 0;
    font-size: 0.77rem;
    color: #CBD5E1;
    line-height: 1.38;
}
.tc-status-strip {
    background: #101A2F;
    border: 1px solid #1E293B;
    border-radius: 8px;
    padding: 7px 12px;
    margin: 4px 0 8px 0;
    font-size: 0.80rem;
    color: #CBD5E1;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
}
.tc-kpi {
    background: linear-gradient(180deg, #121C32 0%, #0E1629 100%);
    border: 1px solid #1E293B;
    border-radius: 10px;
    padding: 10px 13px;
}
.tc-kpi-label {
    font-size: 0.71rem;
    color: #94A3B8;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.tc-kpi-val {
    font-size: 1.08rem;
    font-weight: 700;
    color: #F8FAFC;
    margin-top: 2px;
}
.tc-bundle-card {
    background: linear-gradient(135deg, #0E223A 0%, #112A3E 100%);
    border: 1px solid #0891B2;
    border-radius: 12px;
    padding: 14px 18px;
    margin-bottom: 14px;
}
.tc-export-card {
    background: #111A2E;
    border: 1px solid #1E293B;
    border-radius: 10px;
    padding: 13px 15px;
    margin-bottom: 8px;
}
.tc-export-title {
    font-size: 0.96rem;
    font-weight: 700;
    color: #F8FAFC;
}
.tc-export-desc {
    font-size: 0.79rem;
    color: #94A3B8;
    margin: 4px 0 6px 0;
}
.tc-sidebar-section {
    font-size: 0.74rem;
    font-weight: 700;
    color: #38BDF8;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    margin: 9px 0 4px 0;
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

_BOX_SIZE_OPTIONS = {
    "2×2 km (4 km²)": 2.0,
    "4×4 km (16 km²)": 4.0,
    "6×6 km (36 km²)": 6.0,
    "8×8 km (64 km²)": 8.0,
    "10×10 km (100 km²)": 10.0,
}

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
        "selected_place_label": "Saudi Arabia (Default View)",
        "goto_lat": _DEFAULT_RIYADH_LAT,
        "goto_lon": _DEFAULT_RIYADH_LON,
        "goto_zoom": 12,
        "goto_box_size": "4×4 km (16 km²)",
        "sb_center_lat": _DEFAULT_RIYADH_LAT,
        "sb_center_lon": _DEFAULT_RIYADH_LON,
        "aoi_mode": "Draw on Map",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_session_state()


def _fmt_size(raw_bytes: bytes | None) -> str:
    if not raw_bytes:
        return ""
    kb = len(raw_bytes) / 1024.0
    if kb >= 1024.0:
        return f" ({kb / 1024.0:.2f} MB)"
    return f" ({kb:.0f} KB)"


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
    size_km = _BOX_SIZE_OPTIONS.get(st.session_state.get("goto_box_size", "4×4 km (16 km²)"), 4.0)
    poly = center_box_to_polygon(lon, lat, size_km, size_km)
    st.session_state["drawn_aoi"] = poly
    st.session_state["aoi_mode"] = "Draw on Map"
    st.session_state["sb_center_lat"] = round(lat, 5)
    st.session_state["sb_center_lon"] = round(lon, 5)
    zoom = 13 if size_km <= 2.0 else (12 if size_km <= 6.0 else 11)
    _set_map_view(lat, lon, zoom)
    st.session_state["selected_place_label"] = (
        f"{size_km:g}×{size_km:g} km AOI at ({lat:.5f}, {lon:.5f})"
    )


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

    tl_sat = folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery",
        name="Satellite Imagery",
        show=True,
    )
    tl_sat._id = "esri_sat"
    tl_sat.add_to(fmap)

    tl_osm = folium.TileLayer(
        tiles="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
        attr="OpenStreetMap contributors",
        name="OpenStreetMap (Streets)",
        show=False,
    )
    tl_osm._id = "osm_streets"
    tl_osm.add_to(fmap)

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

    tl_places = folium.TileLayer(
        tiles="https://services.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}",
        attr="Esri City & Country Labels",
        name="City & Place Labels",
        overlay=True,
        show=True,
    )
    tl_places._id = "esri_places"
    tl_places.add_to(fmap)

    tl_roads = folium.TileLayer(
        tiles="https://services.arcgisonline.com/ArcGIS/rest/services/Reference/World_Transportation/MapServer/tile/{z}/{y}/{x}",
        attr="Esri Roads Overlay",
        name="Street & Road Lines",
        overlay=True,
        show=True,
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
# Sidebar Controls (Clean, Scannable GIS & CAD Toolbox)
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
        if st.session_state["drawn_aoi"] is not None:
            candidate_aoi = st.session_state["drawn_aoi"]
            st.button("Clear Selected Area", on_click=_clear_drawn_aoi_cb, use_container_width=True)
        else:
            st.caption("Draw a box/polygon on the map, pick a demo site, or click **Set AOI Here**.")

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

    else:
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
        <b>Resolution:</b> {html.escape(src_spec.resolution_label)} &bull; <b>Coverage:</b> {html.escape(src_spec.coverage)}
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
    units = u_col1.selectbox("Units", ["Meters", "Feet"])
    interval_mode = u_col2.selectbox("Interval Mode", ["Auto (Best Fit)", "Custom"])

    if interval_mode == "Auto (Best Fit)":
        active_dem_cur: DEMFetchResult | None = st.session_state.get("active_dem")
        if active_dem_cur is not None:
            minor_interval, major_every = suggest_contour_interval(
                active_dem_cur.min_elev_m, active_dem_cur.max_elev_m, units  # type: ignore[arg-type]
            )
        else:
            minor_interval = 5.0 if units == "Meters" else 10.0
            major_every = 5
        st.caption(
            f"Auto-fit picks ideal spacing from terrain relief (current: **{minor_interval:g}** / **{minor_interval * major_every:g} {'m' if units == 'Meters' else 'ft'}**)"
        )
    else:
        ic1, ic2 = st.columns(2)
        minor_interval = ic1.number_input(
            f"Minor ({'m' if units == 'Meters' else 'ft'})",
            min_value=0.25,
            max_value=500.0,
            value=5.0 if units == "Meters" else 10.0,
            step=0.5,
        )
        major_every = ic2.number_input("Major Every", min_value=2, max_value=20, value=5, step=1)
        st.caption(
            f"Major Index Contour every **{minor_interval * major_every:g} {'m' if units == 'Meters' else 'ft'}**"
        )

    sm1, sm2 = st.columns(2)
    smoothing_choice = sm1.selectbox("Smoothing", ["Yes", "No"], index=0)
    smoothing_enabled = smoothing_choice == "Yes"
    if smoothing_enabled:
        smoothing_strength = sm2.selectbox("Strength", ["Light", "Medium", "Strong"], index=0)
    else:
        smoothing_strength = "Light"
        sm2.caption("Raw DEM grid")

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

    sc1, sc2, sc3 = st.columns(3)
    major_color = sc1.color_picker("Major", key="major_color")
    minor_color = sc2.color_picker("Minor", key="minor_color")
    label_color = sc3.color_picker("Label", key="label_color")

    sw1, sw2, sw3 = st.columns(3)
    major_width = sw1.slider("Maj W", 1.0, 5.0, 2.2, 0.2)
    minor_width = sw2.slider("Min W", 0.5, 3.0, 1.0, 0.1)
    show_labels = sw3.selectbox("Labels", ["Yes", "No"], index=0) == "Yes"

    with st.expander("⚙️ Advanced Line, Label & Noise Filters", expanded=False):
        ls1, ls2 = st.columns(2)
        major_line_style = ls1.selectbox("Major Pattern", ["Solid", "Dashed"], index=0)
        minor_line_style = ls2.selectbox("Minor Pattern", ["Solid", "Dashed"], index=0)

        lf1, lf2 = st.columns(2)
        label_font_size = lf1.slider("Preview Font Size", 7.0, 15.0, 9.5, 0.5)
        label_cad_height = lf2.number_input("CAD Text Height (m)", 1.0, 100.0, 10.0, 1.0)

        lh1, lh2 = st.columns(2)
        label_halo = lh1.checkbox("Text Halo / CAD Mask", value=True)
        label_halo_color = lh2.color_picker("Halo Color", key="label_halo_color")

        lu1, lu2 = st.columns(2)
        label_include_unit = lu1.checkbox("Unit Suffix (m/ft)", value=False)
        min_contour_length_m = lu2.number_input(
            "Noise Loop Filter (m)",
            min_value=0.0,
            max_value=500.0,
            value=60.0 if smoothing_enabled else 0.0,
            step=20.0,
            help="Removes tiny closed noise loops shorter than this length.",
        )
        label_spacing_m = st.slider("Label Spacing (m)", 120, 1500, 420, 30)

    style_cfg = ContourStyleConfig(
        units=units,  # type: ignore[arg-type]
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
        min_contour_length_m=float(min_contour_length_m),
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

    generate_clicked = st.button(
        "⚡ Generate Contours",
        type="primary",
        use_container_width=True,
        disabled=not (aoi_valid or (src_spec.is_upload and use_custom_full_extent and custom_tiff_bytes is not None)),
    )

# ---------------------------------------------------------------------------
# Handle Generation Action (with smart DEM caching + Auto Interval)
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

            effective_style = style_cfg
            if interval_mode == "Auto (Best Fit)":
                auto_minor, auto_major_every = suggest_contour_interval(
                    dem_res.min_elev_m, dem_res.max_elev_m, units  # type: ignore[arg-type]
                )
                effective_style = replace(
                    style_cfg, minor_interval=auto_minor, major_every=auto_major_every
                )

            contour_res = generate_contours(dem_res, effective_style)
            st.session_state["active_dem"] = dem_res
            st.session_state["active_contours"] = contour_res
            st.session_state["active_style"] = effective_style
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
    <div class="tc-subtitle">QGIS &amp; AutoCAD Terrain Contour Workstation &bull; Global Free DEM / DSM Models</div>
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
# Main Tabs (QGIS Map Canvas | CAD & Terrain Analysis | Export Center)
# ---------------------------------------------------------------------------
tab_map, tab_cad, tab_export = st.tabs(
    [
        "🗺️ QGIS Map Canvas (Satellite & OSM)",
        "📐 CAD Preview & Terrain Analysis",
        "📦 Export Center (CAD & GIS)",
    ]
)

with tab_map:
    # Row 1: City / Place Autocomplete Search & Demo Sites
    nav1, nav2, nav3 = st.columns([2.6, 0.9, 1.8])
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
        st.markdown(
            '<div class="tc-suggest-hdr">📍 Matching Locations — click a suggestion to jump straight there:</div>',
            unsafe_allow_html=True,
        )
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

    # Row 2: Direct Latitude & Longitude Locator + Quick AOI Box Size
    g1, g2, g3, g4, g5, g6 = st.columns([1.05, 1.05, 0.72, 1.15, 1.05, 1.15])
    g1.number_input("Latitude (°)", min_value=-85.0, max_value=85.0, step=0.01, format="%.5f", key="goto_lat")
    g2.number_input("Longitude (°)", min_value=-180.0, max_value=180.0, step=0.01, format="%.5f", key="goto_lon")
    g3.selectbox("Zoom", [5, 6, 8, 10, 11, 12, 13, 14, 15], key="goto_zoom")
    g4.selectbox("Quick AOI Size", list(_BOX_SIZE_OPTIONS.keys()), key="goto_box_size")
    g5.markdown("<div style='height:27px;'></div>", unsafe_allow_html=True)
    g5.button("🎯 Go to Lat/Lon", on_click=_fly_to_goto_cb, use_container_width=True)
    g6.markdown("<div style='height:27px;'></div>", unsafe_allow_html=True)
    g6.button(
        "📐 Set AOI Here",
        on_click=_create_box_at_goto_cb,
        use_container_width=True,
        help="Creates an Area of Interest of the selected size centered on Latitude & Longitude.",
    )

    # Compact AOI & Basemap Status Strip
    utm_txt = (
        f"EPSG:{detect_utm_epsg(candidate_aoi.centroid.x, candidate_aoi.centroid.y)}"
        if candidate_aoi is not None
        else "Auto UTM"
    )
    aoi_status_html = (
        f"<span style='color:#34D399;font-weight:600;'>✅ {html.escape(aoi_msg)} &bull; {utm_txt}</span>"
        if aoi_valid
        else f"<span style='color:#FBBF24;font-weight:600;'>⚠️ {html.escape(aoi_msg)}</span>"
    )
    focus_txt = html.escape(st.session_state.get("selected_place_label", ""))
    st.markdown(
        f'<div class="tc-status-strip"><span>{aoi_status_html}</span>'
        f'<span style="color:#94A3B8;">Map Focus: <b style="color:#E2E8F0;">{focus_txt}</b> &bull; Switch Satellite / OSM top-right</span></div>',
        unsafe_allow_html=True,
    )

    if active_dem is not None and active_contours is not None:
        oc1, oc2, oc3 = st.columns([1.2, 1.3, 1.3])
        show_dem_overlay = oc1.checkbox("DEM Hillshade Tint", value=True)
        dem_overlay_mode = oc2.selectbox(
            "Overlay Style", ["Hillshade + Terrain Tint", "Hillshade Only"], label_visibility="collapsed"
        )
        if oc3.button(
            "🔄 Refresh Styles & Interval",
            use_container_width=True,
            help="Re-apply interval, smoothing, colors & labels without re-downloading DEM",
        ):
            try:
                eff_style = style_cfg
                if interval_mode == "Auto (Best Fit)":
                    am, ame = suggest_contour_interval(
                        active_dem.min_elev_m, active_dem.max_elev_m, units  # type: ignore[arg-type]
                    )
                    eff_style = replace(style_cfg, minor_interval=am, major_every=ame)
                refreshed = generate_contours(active_dem, eff_style)
                st.session_state["active_contours"] = refreshed
                st.session_state["active_style"] = eff_style
                st.session_state["export_cache"] = {}
                active_contours = refreshed
                st.toast("Contours & labels updated in place!")
            except Exception as exc:
                st.error(f"Style update failed: {exc}")
    else:
        show_dem_overlay = False
        dem_overlay_mode = "Hillshade + Terrain Tint"

    # Invariant Base Map + Dynamic Overlays (prevents tile reload on widget edits!)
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
            f'<div class="tc-kpi"><div class="tc-kpi-label">Intervals (Min / Maj)</div>'
            f'<div class="tc-kpi-val">{active_contours.minor_interval:g} / {active_contours.major_interval:g} {unit_short}</div></div>',
            unsafe_allow_html=True,
        )
        k4.markdown(
            f'<div class="tc-kpi"><div class="tc-kpi-label">Major / Minor Lines</div>'
            f'<div class="tc-kpi-val">{active_contours.major_count} / {active_contours.minor_count} ({active_contours.total_length_km:.1f} km)</div></div>',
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
    if active_dem is None or active_contours is None:
        st.info(
            "Select an Area of Interest and click **⚡ Generate Contours** to inspect the CAD preview, "
            "shaded relief map, slope analytics, and terrain cross-section profiles."
        )
    else:
        cad_top1, cad_top2 = st.columns([2.4, 1.0])
        cad_theme = cad_top1.radio(
            "Vector Render Mode",
            ["Dark AutoCAD Model-Space", "Shaded Relief + Contours", "Light Paper Print Layout"],
            horizontal=True,
        )
        if cad_top2.button("🎨 Apply Current Styles", use_container_width=True):
            try:
                eff_style = style_cfg
                if interval_mode == "Auto (Best Fit)":
                    am, ame = suggest_contour_interval(
                        active_dem.min_elev_m, active_dem.max_elev_m, units  # type: ignore[arg-type]
                    )
                    eff_style = replace(style_cfg, minor_interval=am, major_every=ame)
                refreshed = generate_contours(active_dem, eff_style)
                st.session_state["active_contours"] = refreshed
                st.session_state["active_style"] = eff_style
                st.session_state["export_cache"] = {}
                active_contours = refreshed
            except Exception as exc:
                st.error(f"Update failed: {exc}")

        render_style: ContourStyleConfig = st.session_state.get("active_style") or style_cfg
        is_dark_canvas = cad_theme != "Light Paper Print Layout"

        cad_png = render_cad_preview_png(
            active_contours,
            render_style,
            dark_mode=is_dark_canvas,
            dem=active_dem,
            render_mode=cad_theme,
        )
        st.image(cad_png, use_container_width=True)

        # Slope Analytics + Cross-Section Profiles
        slope_stats = compute_terrain_slope_stats(active_dem)
        s1, s2, s3, s4 = st.columns(4)
        s1.markdown(
            f'<div class="tc-kpi"><div class="tc-kpi-label">Mean Terrain Slope</div>'
            f'<div class="tc-kpi-val">{slope_stats["mean_slope_deg"]:.1f}°</div></div>',
            unsafe_allow_html=True,
        )
        s2.markdown(
            f'<div class="tc-kpi"><div class="tc-kpi-label">95th Percentile Slope</div>'
            f'<div class="tc-kpi-val">{slope_stats["p95_slope_deg"]:.1f}°</div></div>',
            unsafe_allow_html=True,
        )
        s3.markdown(
            f'<div class="tc-kpi"><div class="tc-kpi-label">Steepest Slope</div>'
            f'<div class="tc-kpi-val">{slope_stats["max_slope_deg"]:.1f}°</div></div>',
            unsafe_allow_html=True,
        )
        s4.markdown(
            f'<div class="tc-kpi"><div class="tc-kpi-label">Steep Terrain (≥ 15°)</div>'
            f'<div class="tc-kpi-val">{slope_stats["steep_pct"]:.1f}% of AOI</div></div>',
            unsafe_allow_html=True,
        )

        st.markdown("#### Elevation Cross-Section Profiles")
        prof_png = render_elevation_profile_png(active_dem, render_style, dark_mode=is_dark_canvas)
        st.image(prof_png, use_container_width=True)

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
                    "Pattern": f"MTEXT ({render_style.label_cad_height:g} m CAD)",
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
            "Generate contours first to unlock AutoCAD `.dxf`, Shapefile `.shp` (with QGIS `.qml` style), "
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
            f"Export CRS: **EPSG:{active_contours.crs_epsg}** (CAD, Shapefile, GPKG, FileGDB, GeoTIFF) • "
            f"**EPSG:4326** (KMZ & GeoJSON) • Smoothing: **{'Yes (' + exp_style.smoothing_strength + ')' if exp_style.smoothing_enabled else 'No (Raw)'}**"
        )

        # Master Complete Bundle Card
        st.markdown(
            '<div class="tc-bundle-card">'
            '<div class="tc-export-title">📦 Complete CAD + GIS Project Bundle (.zip)</div>'
            '<div class="tc-export-desc">One-click archive containing AutoCAD .DXF (with masked MTEXT labels), Shapefile + QGIS .QML auto-style, GeoPackage, Esri FileGDB, Google Earth .KMZ, GeoJSON, DEM &amp; Hillshade GeoTIFFs, and Summary Report.</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        bundle_bytes = _get_or_build_export(
            f"bundle_{exp_style.kmz_clamp_to_ground}",
            lambda: export_complete_bundle_zip_bytes(active_dem, active_contours, exp_style),
            active_contours,
            exp_style,
        )
        if bundle_bytes:
            st.download_button(
                f"⬇️ Download Complete CAD + GIS Bundle{_fmt_size(bundle_bytes)}",
                data=bundle_bytes,
                file_name="terracontour_complete_bundle.zip",
                mime="application/zip",
                type="primary",
                use_container_width=True,
            )

        st.markdown("---")
        e1, e2 = st.columns(2)

        with e1:
            st.markdown(
                '<div class="tc-export-card"><div class="tc-export-title">📐 AutoCAD Drawing (.dxf)</div>'
                '<div class="tc-export-desc">3D layered polylines (CONTOUR_MAJOR, CONTOUR_MINOR, AOI_BOUNDARY) with true Z elevations, custom colors, dashed linetypes, and background-masked MTEXT elevation labels.</div></div>',
                unsafe_allow_html=True,
            )
            dxf_bytes = _get_or_build_export(
                "dxf", lambda: export_dxf_bytes(active_contours, exp_style), active_contours, exp_style
            )
            if dxf_bytes:
                st.download_button(
                    f"Download AutoCAD .DXF{_fmt_size(dxf_bytes)}",
                    data=dxf_bytes,
                    file_name="terracontour_3d.dxf",
                    mime="application/dxf",
                    use_container_width=True,
                )

            st.markdown(
                '<div class="tc-export-card"><div class="tc-export-title">🗂️ Esri Shapefile + QGIS Style (.shp.zip)</div>'
                '<div class="tc-export-desc">3D PolylineZ contours.shp + contours.qml (auto-styles Major/Minor colors &amp; labels in QGIS) + contour_labels.shp + aoi_boundary.shp.</div></div>',
                unsafe_allow_html=True,
            )
            shp_bytes = _get_or_build_export(
                "shp", lambda: export_shapefile_zip_bytes(active_contours, style=exp_style), active_contours, exp_style
            )
            if shp_bytes:
                st.download_button(
                    f"Download Shapefile .ZIP{_fmt_size(shp_bytes)}",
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
                    f"Download Google Earth .KMZ{_fmt_size(kmz_bytes)}",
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
                    f"Download .GEOJSON{_fmt_size(geojson_bytes)}",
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
                    f"Download GeoPackage .GPKG{_fmt_size(gpkg_bytes)}",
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
                    f"Download Esri FileGDB .GDB.ZIP{_fmt_size(gdb_bytes)}",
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
                    f"Download DEM .TIF{_fmt_size(dem_tif_bytes)}",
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
                    f"Download Hillshade .TIF{_fmt_size(hs_tif_bytes)}",
                    data=hs_tif_bytes,
                    file_name="terracontour_hillshade.tif",
                    mime="image/tiff",
                    use_container_width=True,
                )
