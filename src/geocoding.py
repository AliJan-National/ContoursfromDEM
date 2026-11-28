"""Multi-provider city/place autocomplete and coordinate parsing."""

from __future__ import annotations

import math
from dataclasses import dataclass

import requests


@dataclass(frozen=True)
class PlaceSuggestion:
    """A geocoded location suggestion with smart map zoom."""

    label: str
    lat: float
    lon: float
    zoom: int
    source: str


def _parse_lat_lon(query: str) -> tuple[float, float] | None:
    """Parse 'lat, lon' or 'lat lon' coordinate strings if valid."""
    cleaned = query.strip()
    if not cleaned:
        return None
    if "," in cleaned:
        parts = [p.strip() for p in cleaned.split(",") if p.strip()]
    else:
        parts = cleaned.split()
    if len(parts) != 2:
        return None
    try:
        lat = float(parts[0])
        lon = float(parts[1])
    except ValueError:
        return None
    if -85.0 <= lat <= 85.0 and -180.0 <= lon <= 180.0:
        return lat, lon
    return None


def _zoom_from_openmeteo(feature_code: str | None) -> int:
    code = (feature_code or "").upper()
    if code.startswith("PCLI") or code == "PCL":
        return 6
    if code.startswith("ADM1"):
        return 8
    if code.startswith("ADM2"):
        return 10
    if code in ("PPLC", "PPLA", "PPLA2", "PPL"):
        return 11
    return 12


def _zoom_from_extent(extent: dict | None) -> int:
    if not extent:
        return 12
    try:
        span_lon = abs(float(extent["xmax"]) - float(extent["xmin"]))
        span_lat = abs(float(extent["ymax"]) - float(extent["ymin"]))
        span = max(span_lon, span_lat)
        if span >= 8.0:
            return 5
        if span >= 3.0:
            return 7
        if span >= 0.8:
            return 9
        if span >= 0.15:
            return 11
        if span >= 0.03:
            return 13
        return 14
    except Exception:
        return 12


def _dedupe_suggestions(items: list[PlaceSuggestion], limit: int) -> list[PlaceSuggestion]:
    """Remove duplicate locations that refer to nearly identical coordinates."""
    unique: list[PlaceSuggestion] = []
    for item in items:
        is_dup = False
        for existing in unique:
            dist = math.hypot(item.lat - existing.lat, item.lon - existing.lon)
            if dist < 0.04 and item.label.split(",")[0].strip().lower() == existing.label.split(",")[0].strip().lower():
                is_dup = True
                break
        if not is_dup:
            unique.append(item)
        if len(unique) >= limit:
            break
    return unique


def search_place_suggestions(query: str, max_results: int = 6) -> list[PlaceSuggestion]:
    """Return clickable city, region, or coordinate suggestions for a search query."""
    q = query.strip()
    if len(q) < 2:
        return []

    coord_hit = _parse_lat_lon(q)
    if coord_hit is not None:
        lat, lon = coord_hit
        return [
            PlaceSuggestion(
                label=f"Coordinates ({lat:.5f}, {lon:.5f})",
                lat=lat,
                lon=lon,
                zoom=13,
                source="Coordinates",
            )
        ]

    suggestions: list[PlaceSuggestion] = []

    # 1. Open-Meteo Geocoding (fast, cloud-friendly for cities/countries)
    try:
        resp = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": q, "count": max_results, "language": "en", "format": "json"},
            timeout=6,
        )
        if resp.status_code == 200:
            for item in resp.json().get("results", []):
                parts = [item.get("name"), item.get("admin1"), item.get("country")]
                label = ", ".join(p for p in parts if p)
                if not label:
                    continue
                suggestions.append(
                    PlaceSuggestion(
                        label=label,
                        lat=float(item["latitude"]),
                        lon=float(item["longitude"]),
                        zoom=_zoom_from_openmeteo(item.get("feature_code")),
                        source="Open-Meteo",
                    )
                )
    except Exception:
        pass

    # 2. ArcGIS World Geocoder (handles neighborhoods, landmarks, mountains & addresses)
    try:
        resp = requests.get(
            "https://geocode.arcgis.com/arcgis/rest/services/World/GeocodeServer/findAddressCandidates",
            params={
                "SingleLine": q,
                "maxLocations": max_results,
                "outFields": "PlaceName,City,Region,Country,Type",
                "f": "json",
            },
            timeout=6,
        )
        if resp.status_code == 200:
            for cand in resp.json().get("candidates", []):
                loc = cand.get("location") or {}
                if "x" not in loc or "y" not in loc:
                    continue
                addr = (cand.get("address") or "").strip()
                if not addr:
                    continue
                suggestions.append(
                    PlaceSuggestion(
                        label=addr,
                        lat=float(loc["y"]),
                        lon=float(loc["x"]),
                        zoom=_zoom_from_extent(cand.get("extent")),
                        source="ArcGIS",
                    )
                )
    except Exception:
        pass

    # 3. Nominatim fallback only if both above returned nothing
    if not suggestions:
        try:
            resp = requests.get(
                "https://nominatim.openstreetmap.org/search",
                params={"q": q, "format": "jsonv2", "limit": max_results},
                headers={"User-Agent": "TerraContourStudio/1.0 (github.com/AliJan-National/ContoursfromDEM)"},
                timeout=8,
            )
            if resp.status_code == 200:
                for item in resp.json():
                    suggestions.append(
                        PlaceSuggestion(
                            label=str(item.get("display_name", q))[:90],
                            lat=float(item["lat"]),
                            lon=float(item["lon"]),
                            zoom=11,
                            source="Nominatim",
                        )
                    )
        except Exception:
            pass

    return _dedupe_suggestions(suggestions, limit=max_results)
