# TerraContour Studio

A **QGIS & AutoCAD-inspired Streamlit web application** that streams free global Digital Elevation Models (DEM) and Digital Surface Models (DSM) directly from cloud-native open archives, generates styled **3D Major & Minor contours** with elevation text labels, previews them over **OpenStreetMap & Satellite imagery**, and exports ready-to-use **CAD and GIS** deliverables.

---

## Key Features

- **Flexible Area of Interest (0.05 – 100 km²):**
  - Default map opens centered on **Saudi Arabia** with zero-reload basemap switching (**OpenStreetMap**, **Satellite Imagery**, **OpenTopoMap**, and **Dark CAD Base**)
  - **City / Place Autocomplete Search** — type any city (e.g., *Karachi*, *Riyadh*, *AlUla*) to get clickable location suggestions that jump directly there
  - **Direct Latitude & Longitude Locator** — fly straight to coordinates or create a centered 4×4 km AOI in one click
  - Draw Rectangle or Polygon interactively, define Center + Width/Height (km), explicit Lat/Lon Bounding Box, or upload `.geojson` / `.kml` / `.kmz` / `.gpkg` / zipped `.shp`
- **Free Global & Regional DEM / DSM Models (Keyless):**
  - **Copernicus DEM GLO-30 (30 m DSM)** — ESA / AWS Open Data Cloud-Optimized GeoTIFFs
  - **AWS Terrain Tiles (1–30 m Blended DEM)** — Composite global tiles (blends USGS 3DEP, UK DEFRA, ArcticDEM, EU-DEM, and SRTM)
  - **Copernicus DEM GLO-90 (90 m DSM)** — Fast broad overview
  - **NASADEM / SRTM GL1 (30 m)** — Microsoft Planetary Computer STAC
  - **ALOS World 3D AW3D30 (30 m DSM)** — Microsoft Planetary Computer STAC
  - **USGS 3DEP Seamless (10 m Bare-Earth DEM)** — USA via Planetary Computer STAC
  - **OpenTopography Global DEM API** — Optional free API key support (`OPENTOPO_API_KEY` in Streamlit secrets or sidebar)
  - **Upload Custom DEM/DSM GeoTIFF (`.tif`)** — Use drone/UAV, LiDAR, or 12.5 m ALOS PALSAR local rasters
- **QGIS / CAD Contour & Label Styling:**
  - **Auto (Best Fit)** or **Custom** contour intervals in **Meters** or **Feet**
  - **Smoothing (`Yes` / `No`)** dropdown with cubic upsampling, Gaussian terrain smoothing, Chaikin curve smoothing, and micro-loop noise filtering
  - Major & Minor Color Pickers, Line Widths, and Solid / Dashed line patterns
  - Collision-free contour elevation labels placed on the straightest contour arcs (with text color, font size, CAD text height, unit suffix, spacing, and halo/CAD background mask)
  - **Terrain Analytics:** Shaded Relief + Contours print view, West→East / South→North elevation cross-section profiles, and slope analytics
- **Multi-Format GIS & CAD Exports:**
  - **Complete CAD + GIS Bundle (`.zip`)** — one-click archive containing all vector, CAD, raster, and style deliverables
  - **AutoCAD `.dxf`** (layered `CONTOUR_MAJOR`, `CONTOUR_MINOR`, `CONTOUR_LABELS`, `AOI_BOUNDARY` with 3D Z elevations & masked `MTEXT` labels)
  - **Esri Shapefile `.shp` (`.zip`)** (`PolylineZ` + `.prj` + `.cpg` + auto-generated **QGIS `.qml`** style file)
  - **OGC GeoPackage `.gpkg`** (multi-layer vector database)
  - **Esri File Geodatabase `.gdb.zip`** (`OpenFileGDB` feature classes)
  - **Google Earth `.kmz`** (styled Major/Minor folders + floating elevation labels)
  - **GeoJSON `.geojson`**
  - **Clipped DEM & Hillshade GeoTIFFs (`.tif`)**

---

## Note on "12.5 m DEM" (ALOS PALSAR)
The commonly referenced **ALOS PALSAR 12.5 m DEM** is an auxiliary terrain-correction grid derived by resampling **30 m SRTM** (globally) and **10–30 m USGS NED** (USA) onto a 12.5 m grid, and requires NASA Earthdata login + multi-hundred-MB scene downloads. For keyless global accuracy, **Copernicus GLO-30** and **AW3D30** are superior, while **AWS Terrain Tiles** and **USGS 3DEP** provide true 1–10 m data where open national LiDAR exists. If you already possess a local 12.5 m or drone `.tif` file, select **Upload Custom DEM / DSM GeoTIFF (.tif)** in the sidebar.

---

## Project Structure

```text
.
├── app.py                   # Streamlit QGIS/CAD UI & interactive Folium canvas
├── requirements.txt         # Python dependencies (wheel-friendly for Streamlit Cloud)
├── .streamlit/
│   └── config.toml          # Dark GIS/CAD theme configuration
├── src/
│   ├── models.py            # Source catalog & typed configuration dataclasses
│   ├── geometry.py          # AOI parsing, geodesic area validation, Auto-UTM detection
│   ├── dem_fetcher.py       # Cloud-native COG/STAC/Tile DEM & hillshade fetchers
│   ├── contours.py          # 3D contour extraction, smoothing, clipping & labeling
│   ├── exporters.py         # DXF, Shapefile, GPKG, FileGDB, KMZ, GeoJSON & GeoTIFF writers
│   ├── geocoding.py         # Multi-provider city autocomplete & coordinate locator
│   └── preview.py           # Live SVG style swatch, Folium overlays & CAD preview renderer
└── tests/
    └── test_pipeline.py     # Unit & integration tests for contour extraction & exports
```

---

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## Deploy via GitHub → Streamlit Community Cloud

1. Push this repository to a public (or private) **GitHub** repository.
2. Sign in at [share.streamlit.io](https://share.streamlit.io/) and click **New app**.
3. Select your repository, branch, and set **Main file path** to `app.py`.
4. *(Optional)* In **App Settings → Secrets**, add `OPENTOPO_API_KEY = "your_key"` if you want OpenTopography enabled automatically.
5. Click **Deploy** — no `packages.txt` system build is needed because `pyogrio` and `rasterio` ship prebuilt Linux wheels.
