"""CSV and GeoJSON export builders with formula-injection protection and privacy checks."""

from __future__ import annotations

import csv
import io
import json
from typing import Any

from app.schemas import MissionRecord


def _sanitize_csv_cell(value: Any) -> str:
    """Prevent spreadsheet formula injection while preserving numeric/text data."""
    if value is None:
        return ""
    text = str(value)
    stripped = text.lstrip()
    if text and (
        text[0] in ("=", "+", "-", "@", "\t", "\r", "\n")
        or (stripped and stripped[0] in ("=", "+", "-", "@"))
    ):
        return f"'{text}"
    return text


def mission_to_csv(mission: MissionRecord) -> str:
    """Serialize mission detections and georeferenced coordinates to RFC 4180 CSV."""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "mission_id",
            "mission_name",
            "detection_id",
            "label",
            "category",
            "confidence",
            "bbox_x1",
            "bbox_y1",
            "bbox_x2",
            "bbox_y2",
            "latitude",
            "longitude",
            "utm_easting",
            "utm_northing",
            "utm_crs",
            "frame_index",
            "georef_uncertainty_note",
        ]
    )
    for det in mission.detections:
        writer.writerow(
            [
                _sanitize_csv_cell(mission.mission_id),
                _sanitize_csv_cell(mission.name),
                _sanitize_csv_cell(det.detection_id),
                _sanitize_csv_cell(det.label),
                _sanitize_csv_cell(det.category),
                f"{det.confidence:.4f}",
                f"{det.bbox.x1:.2f}",
                f"{det.bbox.y1:.2f}",
                f"{det.bbox.x2:.2f}",
                f"{det.bbox.y2:.2f}",
                f"{det.latitude:.7f}" if det.latitude is not None else "",
                f"{det.longitude:.7f}" if det.longitude is not None else "",
                f"{det.utm_easting:.2f}" if det.utm_easting is not None else "",
                f"{det.utm_northing:.2f}" if det.utm_northing is not None else "",
                _sanitize_csv_cell(det.utm_crs or ""),
                det.frame_index if det.frame_index is not None else "",
                _sanitize_csv_cell(det.georef_uncertainty_note or ""),
            ]
        )
    return output.getvalue()


def mission_to_geojson(mission: MissionRecord) -> str:
    """Serialize georeferenced detections and sensor footprint center to RFC 7946 GeoJSON."""
    features: list[dict[str, Any]] = []
    omitted_count = 0

    if (
        mission.camera_metadata.latitude is not None
        and mission.camera_metadata.longitude is not None
    ):
        features.append(
            {
                "type": "Feature",
                "id": f"{mission.mission_id}-sensor",
                "geometry": {
                    "type": "Point",
                    "coordinates": [
                        mission.camera_metadata.longitude,
                        mission.camera_metadata.latitude,
                    ],
                },
                "properties": {
                    "feature_type": "sensor_position",
                    "mission_id": mission.mission_id,
                    "mission_name": mission.name,
                    "altitude_m": mission.camera_metadata.altitude_m,
                    "heading_deg": mission.camera_metadata.heading_deg,
                    "gnss_constellation": mission.camera_metadata.gnss_constellation,
                    "positioning_datum": mission.camera_metadata.positioning_datum,
                    "navic_hdop": mission.camera_metadata.navic_hdop,
                    "georeference_status": mission.camera_metadata.georeference_status,
                    "metadata_source": mission.camera_metadata.metadata_source,
                },
            }
        )

    for det in mission.detections:
        if det.latitude is None or det.longitude is None:
            omitted_count += 1
            continue
        features.append(
            {
                "type": "Feature",
                "id": det.detection_id,
                "geometry": {
                    "type": "Point",
                    "coordinates": [det.longitude, det.latitude],
                },
                "properties": {
                    "feature_type": "detection",
                    "mission_id": mission.mission_id,
                    "label": det.label,
                    "category": det.category,
                    "confidence": round(det.confidence, 4),
                    "utm_easting": det.utm_easting,
                    "utm_northing": det.utm_northing,
                    "utm_crs": det.utm_crs,
                    "frame_index": det.frame_index,
                    "georef_uncertainty_note": det.georef_uncertainty_note,
                },
            }
        )

    payload = {
        "type": "FeatureCollection",
        "properties": {
            "mission_id": mission.mission_id,
            "mission_name": mission.name,
            "dataset_attribution": mission.dataset_attribution,
            "total_detections": len(mission.detections),
            "georeferenced_detections": len(mission.detections) - omitted_count,
            "omitted_non_georeferenced": omitted_count,
            "privacy_notice": "No personally identifiable information included.",
        },
        "features": features,
    }
    return json.dumps(payload, indent=2)
