"""Unit tests for EXIF/sidecar metadata extraction and PyProj georeferencing."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from app.schemas import BoundingBox, CameraMetadata, Detection
from app.services.georef import (
    compute_gsd_m_per_px,
    extract_camera_metadata,
    geodesic_distance_m,
    georeference_detections,
    utm_epsg_from_lat_lon,
)


def test_missing_metadata_never_fabricates_coordinates(tmp_path: Path) -> None:
    img_path = tmp_path / "plain.png"
    Image.new("RGB", (640, 480), color=(20, 30, 40)).save(img_path)

    meta = extract_camera_metadata(img_path)
    assert meta.georeference_status == "unavailable"
    assert meta.latitude is None
    assert meta.longitude is None
    assert "latitude" in meta.missing_fields

    det = Detection(
        detection_id="D001",
        label="car",
        category="vehicle",
        confidence=0.9,
        bbox=BoundingBox(x1=100, y1=100, x2=150, y2=150),
        center_px=(125.0, 125.0),
    )
    georeference_detections([det], meta, 640, 480)
    assert det.latitude is None
    assert det.longitude is None
    assert det.georef_uncertainty_note is not None


def test_partial_metadata_does_not_project_pixels(tmp_path: Path) -> None:
    img_path = tmp_path / "partial.jpg"
    Image.new("RGB", (800, 600), color=(20, 30, 40)).save(img_path)
    sidecar = tmp_path / "partial.json"
    sidecar.write_text(json.dumps({"latitude": 35.6895, "longitude": 139.6917}), encoding="utf-8")

    meta = extract_camera_metadata(img_path, sidecar_path=sidecar)
    assert meta.georeference_status == "partial"

    det = Detection(
        detection_id="D001",
        label="pedestrian",
        category="person",
        confidence=0.88,
        bbox=BoundingBox(x1=390, y1=290, x2=410, y2=310),
        center_px=(400.0, 300.0),
    )
    georeference_detections([det], meta, 800, 600)
    assert det.latitude is None
    assert "Partial metadata" in (det.georef_uncertainty_note or "")


def test_verified_metadata_projects_utm_and_wgs84() -> None:
    meta = CameraMetadata(
        latitude=56.1705,
        longitude=10.2039,
        altitude_m=50.0,
        heading_deg=0.0,
        fov_horizontal_deg=78.0,
        metadata_source="unit_test",
        georeference_status="verified",
    )
    gsd = compute_gsd_m_per_px(meta, 1920)
    assert gsd is not None and gsd > 0.01
    assert utm_epsg_from_lat_lon(56.1705, 10.2039) == "EPSG:32632"

    center_det = Detection(
        detection_id="D001",
        label="car",
        category="vehicle",
        confidence=0.95,
        bbox=BoundingBox(x1=950, y1=530, x2=970, y2=550),
        center_px=(960.0, 540.0),
    )
    east_det = Detection(
        detection_id="D002",
        label="truck",
        category="vehicle",
        confidence=0.91,
        bbox=BoundingBox(x1=1150, y1=530, x2=1170, y2=550),
        center_px=(1160.0, 540.0),
    )
    georeference_detections([center_det, east_det], meta, 1920, 1080)

    assert center_det.latitude is not None
    assert abs(center_det.latitude - 56.1705) < 1e-5
    assert abs(center_det.longitude - 10.2039) < 1e-5
    assert east_det.longitude is not None and east_det.longitude > center_det.longitude
    dist = geodesic_distance_m(
        center_det.latitude, center_det.longitude, east_det.latitude, east_det.longitude
    )
    expected_m = 200.0 * gsd
    assert abs(dist - expected_m) < 0.25
