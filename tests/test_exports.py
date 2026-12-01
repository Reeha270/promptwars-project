"""Unit tests for CSV formula-injection protection and RFC 7946 GeoJSON export."""

from __future__ import annotations

import json
from datetime import UTC, datetime

from app.schemas import BoundingBox, CameraMetadata, Detection, MissionRecord
from app.services.exports import mission_to_csv, mission_to_geojson


def _sample_mission() -> MissionRecord:
    return MissionRecord(
        mission_id="m-test",
        name="=HYPERLINK(\"http://evil\")",
        source_type="uav_image",
        dataset_attribution="Test Attribution",
        license_info="CC BY 4.0",
        created_at=datetime.now(UTC),
        media_type="image",
        camera_metadata=CameraMetadata(
            latitude=10.0,
            longitude=20.0,
            altitude_m=40.0,
            georeference_status="verified",
            metadata_source="unit_test",
        ),
        detections=[
            Detection(
                detection_id="D001",
                label="car",
                category="vehicle",
                confidence=0.87,
                bbox=BoundingBox(x1=1, y1=2, x2=3, y2=4),
                center_px=(2.0, 3.0),
                latitude=10.0001,
                longitude=20.0002,
                utm_easting=171372.0,
                utm_northing=1106875.0,
                utm_crs="EPSG:32634",
            ),
            Detection(
                detection_id="D002",
                label="pedestrian",
                category="person",
                confidence=0.75,
                bbox=BoundingBox(x1=5, y1=6, x2=7, y2=8),
                center_px=(6.0, 7.0),
            ),
        ],
    )


def test_csv_sanitizes_formula_injection() -> None:
    csv_text = mission_to_csv(_sample_mission())
    assert "'=HYPERLINK" in csv_text
    assert "D001" in csv_text
    assert "10.0001000" in csv_text


def test_csv_sanitizes_leading_whitespace_formula() -> None:
    mission = _sample_mission()
    mission.name = "  =cmd()"
    csv_text = mission_to_csv(mission)
    assert "'  =cmd()" in csv_text


def test_geojson_includes_only_georeferenced_detections() -> None:
    geo = json.loads(mission_to_geojson(_sample_mission()))
    assert geo["type"] == "FeatureCollection"
    assert geo["properties"]["total_detections"] == 2
    assert geo["properties"]["georeferenced_detections"] == 1
    assert geo["properties"]["omitted_non_georeferenced"] == 1
    assert len(geo["features"]) == 2  # sensor_position + D001
