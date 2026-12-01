"""Georeferencing and EXIF/camera metadata extraction using Pillow and PyProj."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from PIL import ExifTags, Image
from pyproj import CRS, Geod, Transformer

from app.schemas import CameraMetadata, Detection

WGS84_GEOD = Geod(ellps="WGS84")


def _rational_to_float(value: Any) -> float | None:
    """Convert EXIF rational or numeric value to float."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if hasattr(value, "numerator") and hasattr(value, "denominator"):
        if value.denominator == 0:
            return None
        return float(value.numerator) / float(value.denominator)
    if isinstance(value, tuple) and len(value) == 2 and value[1] != 0:
        return float(value[0]) / float(value[1])
    return None


def _dms_to_decimal(dms: Any, ref: str | None) -> float | None:
    """Convert EXIF degrees/minutes/seconds tuple to signed decimal degrees."""
    if not dms or len(dms) != 3:
        return None
    deg = _rational_to_float(dms[0])
    minutes = _rational_to_float(dms[1])
    seconds = _rational_to_float(dms[2])
    if deg is None or minutes is None or seconds is None:
        return None
    decimal = deg + minutes / 60.0 + seconds / 3600.0
    if ref in ("S", "W"):
        decimal = -decimal
    return decimal


def extract_camera_metadata(
    image_path: Path,
    sidecar_path: Path | None = None,
    override_metadata: dict[str, Any] | None = None,
) -> CameraMetadata:
    """Extract genuine camera/geographic metadata from EXIF, sidecar JSON, or mission manifest."""
    data: dict[str, Any] = {}
    sources: list[str] = []

    # 1. Read EXIF tags if available
    try:
        with Image.open(image_path) as img:
            exif_raw = img.getexif()
            if exif_raw:
                exif_named = {ExifTags.TAGS.get(k, k): v for k, v in exif_raw.items()}
                gps_ifd = exif_raw.get_ifd(ExifTags.IFD.GPSInfo)
                if gps_ifd:
                    gps_named = {ExifTags.GPSTAGS.get(k, k): v for k, v in gps_ifd.items()}
                    lat = _dms_to_decimal(
                        gps_named.get("GPSLatitude"), gps_named.get("GPSLatitudeRef")
                    )
                    lon = _dms_to_decimal(
                        gps_named.get("GPSLongitude"), gps_named.get("GPSLongitudeRef")
                    )
                    alt = _rational_to_float(gps_named.get("GPSAltitude"))
                    if alt is not None and gps_named.get("GPSAltitudeRef") == 1:
                        alt = -alt
                    if lat is not None and lon is not None:
                        data["latitude"] = round(lat, 7)
                        data["longitude"] = round(lon, 7)
                        data.setdefault("gnss_constellation", "EXIF GPS")
                        sources.append("EXIF_GPS")
                    if alt is not None and alt >= 0:
                        data["altitude_m"] = round(alt, 2)
                    direction = _rational_to_float(gps_named.get("GPSImgDirection"))
                    if direction is not None and 0.0 <= direction <= 360.0:
                        data["heading_deg"] = round(direction, 2)

                focal_35 = _rational_to_float(exif_named.get("FocalLengthIn35mmFilm"))
                if focal_35 and focal_35 > 0:
                    # Horizontal FOV for 36mm full-frame equivalent sensor width
                    fov_rad = 2.0 * math.atan(36.0 / (2.0 * focal_35))
                    data["fov_horizontal_deg"] = round(math.degrees(fov_rad), 2)
    except Exception:
        # Non-fatal: image may lack EXIF (e.g. PNG) or be unreadable by PIL EXIF parser
        pass

    # 2. Read sidecar JSON if present
    if sidecar_path and sidecar_path.exists():
        sidecar_data = json.loads(sidecar_path.read_text(encoding="utf-8"))
        for key in (
            "latitude",
            "longitude",
            "altitude_m",
            "heading_deg",
            "pitch_deg",
            "roll_deg",
            "fov_horizontal_deg",
            "gsd_m_per_px",
            "epsg_code",
            "gnss_constellation",
            "positioning_datum",
            "navic_hdop",
            "navic_satellites_used",
            "telemetry_note",
        ):
            if sidecar_data.get(key) is not None:
                data[key] = sidecar_data[key]
        if sidecar_data.get("metadata_source"):
            sources.append(str(sidecar_data["metadata_source"]))
        else:
            sources.append("sidecar_json")

    # 3. Apply explicit mission override metadata (only non-null values)
    if override_metadata:
        for key in (
            "latitude",
            "longitude",
            "altitude_m",
            "heading_deg",
            "pitch_deg",
            "roll_deg",
            "fov_horizontal_deg",
            "gsd_m_per_px",
            "epsg_code",
            "gnss_constellation",
            "positioning_datum",
            "navic_hdop",
            "navic_satellites_used",
            "telemetry_note",
        ):
            if override_metadata.get(key) is not None:
                data[key] = override_metadata[key]
        if override_metadata.get("metadata_source"):
            sources.append(str(override_metadata["metadata_source"]))

    missing_fields: list[str] = []
    if data.get("latitude") is None or data.get("longitude") is None:
        missing_fields.extend(["latitude", "longitude"])
    if data.get("gsd_m_per_px") is None:
        if data.get("altitude_m") is None:
            missing_fields.append("altitude_m")
        if data.get("fov_horizontal_deg") is None:
            missing_fields.append("fov_horizontal_deg")
    if data.get("heading_deg") is None:
        missing_fields.append("heading_deg")

    has_lat_lon = data.get("latitude") is not None and data.get("longitude") is not None
    has_scale = data.get("gsd_m_per_px") is not None or (
        data.get("altitude_m") is not None and data.get("fov_horizontal_deg") is not None
    )

    if has_lat_lon and has_scale:
        status = "verified"
    elif has_lat_lon:
        status = "partial"
    else:
        status = "unavailable"

    return CameraMetadata(
        latitude=data.get("latitude"),
        longitude=data.get("longitude"),
        altitude_m=data.get("altitude_m"),
        heading_deg=data.get("heading_deg"),
        pitch_deg=data.get("pitch_deg"),
        roll_deg=data.get("roll_deg"),
        fov_horizontal_deg=data.get("fov_horizontal_deg"),
        gsd_m_per_px=data.get("gsd_m_per_px"),
        epsg_code=str(data.get("epsg_code") or "EPSG:4326"),
        gnss_constellation=str(data.get("gnss_constellation") or ("operator_supplied" if has_lat_lon else "unavailable")),
        positioning_datum=str(data.get("positioning_datum") or "WGS84"),
        navic_hdop=data.get("navic_hdop"),
        navic_satellites_used=data.get("navic_satellites_used"),
        telemetry_note=data.get("telemetry_note"),
        metadata_source=", ".join(dict.fromkeys(sources)) if sources else "unavailable",
        georeference_status=status,
        missing_fields=missing_fields,
    )


def utm_epsg_from_lat_lon(lat: float, lon: float) -> str:
    """Compute the WGS84 UTM EPSG code for a given latitude and longitude."""
    zone = int((lon + 180.0) / 6.0) + 1
    zone = max(1, min(60, zone))
    base = 32600 if lat >= 0.0 else 32700
    return f"EPSG:{base + zone}"


def compute_gsd_m_per_px(metadata: CameraMetadata, image_width: int) -> float | None:
    """Return ground sample distance (meters/pixel) from metadata or pinhole FOV geometry."""
    if metadata.gsd_m_per_px is not None and metadata.gsd_m_per_px > 0:
        return metadata.gsd_m_per_px
    if (
        metadata.altitude_m is not None
        and metadata.altitude_m > 0
        and metadata.fov_horizontal_deg is not None
        and 0.0 < metadata.fov_horizontal_deg < 180.0
        and image_width > 0
    ):
        footprint_width_m = 2.0 * metadata.altitude_m * math.tan(
            math.radians(metadata.fov_horizontal_deg / 2.0)
        )
        return footprint_width_m / float(image_width)
    return None


def georeference_detections(
    detections: list[Detection],
    metadata: CameraMetadata,
    image_width: int,
    image_height: int,
) -> list[Detection]:
    """Project pixel detections to WGS84 and UTM coordinates when genuine metadata permits."""
    if metadata.latitude is None or metadata.longitude is None:
        for det in detections:
            det.georef_uncertainty_note = (
                "Georeferencing unavailable: missing GPS latitude/longitude metadata."
            )
        return detections

    gsd = compute_gsd_m_per_px(metadata, image_width)
    if gsd is None:
        for det in detections:
            det.georef_uncertainty_note = (
                "Partial metadata only: GPS center known, but missing altitude/FOV or GSD "
                "prevents pixel-to-ground projection."
            )
        return detections

    utm_crs_str = utm_epsg_from_lat_lon(metadata.latitude, metadata.longitude)
    wgs84 = CRS.from_epsg(4326)
    utm_crs = CRS.from_user_input(utm_crs_str)
    to_utm = Transformer.from_crs(wgs84, utm_crs, always_xy=True)
    to_wgs84 = Transformer.from_crs(utm_crs, wgs84, always_xy=True)

    center_easting, center_northing = to_utm.transform(metadata.longitude, metadata.latitude)
    heading_rad = math.radians(metadata.heading_deg or 0.0)
    cos_h = math.cos(heading_rad)
    sin_h = math.sin(heading_rad)

    oblique_note = None
    if (metadata.pitch_deg is not None and abs(metadata.pitch_deg) > 5.0) or (
        metadata.roll_deg is not None and abs(metadata.roll_deg) > 5.0
    ):
        oblique_note = (
            "Oblique camera attitude detected (nadir planar GSD approximation; "
            "ground error may exceed 10m without terrain/orthorectification)."
        )
    elif metadata.heading_deg is None:
        oblique_note = (
            "Heading metadata missing; assumed image-up = North (0 deg). "
            "Orientation error unverified."
        )

    img_cx = image_width / 2.0
    img_cy = image_height / 2.0

    for det in detections:
        px_x, px_y = det.center_px
        # Image-frame local meters: +x_img is right, +y_img is up in image plane
        dx_m = (px_x - img_cx) * gsd
        dy_m = (img_cy - px_y) * gsd

        # Rotate clockwise by camera heading from North
        east_offset = dx_m * cos_h + dy_m * sin_h
        north_offset = -dx_m * sin_h + dy_m * cos_h

        det_easting = center_easting + east_offset
        det_northing = center_northing + north_offset
        det_lon, det_lat = to_wgs84.transform(det_easting, det_northing)

        det.latitude = round(float(det_lat), 7)
        det.longitude = round(float(det_lon), 7)
        det.utm_easting = round(float(det_easting), 2)
        det.utm_northing = round(float(det_northing), 2)
        det.utm_crs = utm_crs_str
        det.georef_uncertainty_note = oblique_note

    return detections


def geodesic_distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute exact WGS84 geodesic distance in meters between two lat/lon points."""
    _, _, distance_m = WGS84_GEOD.inv(lon1, lat1, lon2, lat2)
    return float(distance_m)
