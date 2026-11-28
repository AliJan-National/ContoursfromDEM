"""Data models and catalog definitions for TerraContour Studio."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import geopandas as gpd
import numpy as np
from rasterio.transform import Affine
from shapely.geometry.base import BaseGeometry

UnitType = Literal["Meters", "Feet"]
LineStyleType = Literal["Solid", "Dashed"]
SmoothingStrength = Literal["Light", "Medium", "Strong"]


@dataclass(frozen=True)
class DEMSourceSpec:
    """Metadata describing an elevation data source."""

    key: str
    name: str
    model_type: str
    resolution_label: str
    native_resolution_m: float
    coverage: str
    provider: str
    description: str
    requires_api_key: bool = False
    is_upload: bool = False


DEM_SOURCES: dict[str, DEMSourceSpec] = {
    "copernicus_glo30": DEMSourceSpec(
        key="copernicus_glo30",
        name="Copernicus DEM GLO-30 (30 m DSM)",
        model_type="DSM (Surface — includes canopy/buildings)",
        resolution_label="~30 m (1 arc-sec)",
        native_resolution_m=30.0,
        coverage="Global",
        provider="ESA / AWS Open Data (Keyless COG)",
        description=(
            "TanDEM-X-derived global Digital Surface Model streamed directly "
            "as Cloud-Optimized GeoTIFFs. Best overall keyless global accuracy."
        ),
    ),
    "aws_terrarium": DEMSourceSpec(
        key="aws_terrarium",
        name="AWS Terrain Tiles (1–30 m Blended DEM)",
        model_type="DEM / Blended Multi-Source",
        resolution_label="1–30 m (Regional high-res + 30 m global)",
        native_resolution_m=10.0,
        coverage="Global (High-res in US/UK/EU/Arctic)",
        provider="AWS Open Data / Tilezen (Keyless)",
        description=(
            "Composite global elevation tiles blending 1–10 m USGS 3DEP, UK DEFRA, "
            "ArcticDEM, and EU datasets with global SRTM."
        ),
    ),
    "copernicus_glo90": DEMSourceSpec(
        key="copernicus_glo90",
        name="Copernicus DEM GLO-90 (90 m DSM)",
        model_type="DSM (Surface — includes canopy/buildings)",
        resolution_label="~90 m (3 arc-sec)",
        native_resolution_m=90.0,
        coverage="Global",
        provider="ESA / AWS Open Data (Keyless COG)",
        description=(
            "Coarser 90 m TanDEM-X-derived global surface model. Very fast for "
            "broad 50–100 km² regional overviews."
        ),
    ),
    "nasadem": DEMSourceSpec(
        key="nasadem",
        name="NASADEM / SRTM GL1 (30 m)",
        model_type="Near-Ground DSM (SRTM Reprocessed)",
        resolution_label="~30 m (1 arc-sec)",
        native_resolution_m=30.0,
        coverage="Global (±60° Latitude)",
        provider="NASA / Microsoft Planetary Computer (Keyless)",
        description=(
            "Void-filled, reprocessed SRTM mission elevation dataset streamed "
            "keyless via Planetary Computer STAC."
        ),
    ),
    "alos_aw3d30": DEMSourceSpec(
        key="alos_aw3d30",
        name="ALOS World 3D AW3D30 (30 m DSM)",
        model_type="DSM (Optical Stereo)",
        resolution_label="~30 m (1 arc-sec)",
        native_resolution_m=30.0,
        coverage="Global",
        provider="JAXA / Microsoft Planetary Computer (Keyless)",
        description=(
            "Global 30 m optical stereo Digital Surface Model from JAXA ALOS PRISM."
        ),
    ),
    "usgs_3dep_10m": DEMSourceSpec(
        key="usgs_3dep_10m",
        name="USGS 3DEP Seamless (10 m Bare-Earth DEM)",
        model_type="DEM / DTM (Bare Earth)",
        resolution_label="~10 m (1/3 arc-sec)",
        native_resolution_m=10.0,
        coverage="United States & Territories",
        provider="USGS / Microsoft Planetary Computer (Keyless)",
        description=(
            "High-resolution bare-earth LiDAR/IfSAR terrain model across the US."
        ),
    ),
    "opentopography": DEMSourceSpec(
        key="opentopography",
        name="OpenTopography Global DEM API (Key Required)",
        model_type="Configurable (COP30 / SRTM / AW3D30 / EU-DEM)",
        resolution_label="30 m – 90 m",
        native_resolution_m=30.0,
        coverage="Global / Regional",
        provider="OpenTopography API",
        description=(
            "Fetches directly from OpenTopography using your free personal API key "
            "(or Streamlit secrets)."
        ),
        requires_api_key=True,
    ),
    "custom_geotiff": DEMSourceSpec(
        key="custom_geotiff",
        name="Upload Custom DEM / DSM GeoTIFF (.tif)",
        model_type="User Raster (Drone / LiDAR / 12.5 m ALOS / Survey)",
        resolution_label="Native Raster Resolution",
        native_resolution_m=5.0,
        coverage="Local File Extent",
        provider="User Upload",
        description=(
            "Bring any local .tif/.tiff file (e.g., UAV photogrammetry, 12.5 m "
            "ALOS PALSAR, or national LiDAR) and export styled CAD & GIS files."
        ),
        is_upload=True,
    ),
}


@dataclass
class ContourStyleConfig:
    """User-configurable contour generation, line styling, and label styling."""

    units: UnitType = "Meters"
    minor_interval: float = 5.0
    major_every: int = 5
    smoothing_enabled: bool = True
    smoothing_strength: SmoothingStrength = "Light"

    # Line styling
    major_color: str = "#F59E0B"
    minor_color: str = "#38BDF8"
    major_width: float = 2.2
    minor_width: float = 1.0
    major_line_style: LineStyleType = "Solid"
    minor_line_style: LineStyleType = "Solid"

    # Label styling
    show_labels: bool = True
    label_color: str = "#FEF3C7"
    label_font_size: float = 9.0
    label_halo: bool = True
    label_halo_color: str = "#0B1220"
    label_spacing_m: float = 450.0
    label_include_unit: bool = False
    label_cad_height: float = 8.0
    kmz_clamp_to_ground: bool = True

    # Engineering cleanup & CAD refinement
    min_contour_length_m: float = 60.0
    simplify_tolerance_m: float = 0.0


@dataclass
class DEMFetchResult:
    """Clipped, projected elevation grid and hillshade metadata."""

    elevation: np.ndarray  # float32 array (rows, cols) in meters, NaN for nodata
    hillshade: np.ndarray  # uint8 array (rows, cols)
    transform: Affine
    crs_epsg: int
    crs_label: str
    aoi_wgs84: BaseGeometry
    aoi_projected: BaseGeometry
    bounds_wgs84: tuple[float, float, float, float]  # minx, miny, maxx, maxy
    bounds_projected: tuple[float, float, float, float]
    source_key: str
    source_name: str
    pixel_size_m: float
    area_km2: float
    min_elev_m: float
    max_elev_m: float
    mean_elev_m: float
    warnings: list[str] = field(default_factory=list)


@dataclass
class ContourResult:
    """Generated 3D contour lines, label points, and telemetry metrics."""

    contours_gdf: gpd.GeoDataFrame  # Projected CRS with 3D LineStringZ geometries
    contours_wgs84_gdf: gpd.GeoDataFrame  # EPSG:4326 with 3D geometries for map/KMZ/GeoJSON
    labels_gdf: gpd.GeoDataFrame  # Projected Point geometries with angle, text, elev
    labels_wgs84_gdf: gpd.GeoDataFrame  # EPSG:4326 label points
    aoi_projected_gdf: gpd.GeoDataFrame
    aoi_wgs84_gdf: gpd.GeoDataFrame
    crs_epsg: int
    units: UnitType
    minor_interval: float
    major_interval: float
    major_count: int
    minor_count: int
    total_length_km: float
    min_elev_display: float
    max_elev_display: float
    relief_display: float
    source_name: str
    metadata: dict[str, Any] = field(default_factory=dict)
