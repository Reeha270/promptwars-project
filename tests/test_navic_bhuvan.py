"""Tests for NavIC-derived telemetry parsing and ISRO Bhuvan endpoint handling."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from app.main import create_app
from app.services.georef import extract_camera_metadata


def test_navic_sidecar_telemetry_preserved_honestly(tmp_path: Path) -> None:
    img_path = tmp_path / "chennai_navic.png"
    Image.new("RGB", (1280, 720), color=(30, 60, 90)).save(img_path)
    sidecar = tmp_path / "chennai_navic.json"
    sidecar.write_text(
        json.dumps(
            {
                "latitude": 13.0125,
                "longitude": 80.2358,
                "altitude_m": 65.0,
                "heading_deg": 45.0,
                "fov_horizontal_deg": 78.0,
                "gnss_constellation": "NavIC (IRNSS L5/S)",
                "positioning_datum": "WGS84",
                "navic_hdop": 1.15,
                "navic_satellites_used": 7,
                "metadata_source": "uav_navic_sidecar",
            }
        ),
        encoding="utf-8",
    )

    meta = extract_camera_metadata(img_path, sidecar_path=sidecar)
    assert meta.georeference_status == "verified"
    assert meta.gnss_constellation == "NavIC (IRNSS L5/S)"
    assert meta.navic_hdop == 1.15
    assert meta.navic_satellites_used == 7


def test_navic_never_fabricated_when_absent(tmp_path: Path) -> None:
    img_path = tmp_path / "plain.png"
    Image.new("RGB", (640, 480), color=(10, 20, 30)).save(img_path)

    meta = extract_camera_metadata(img_path)
    assert meta.gnss_constellation == "unavailable"
    assert meta.navic_hdop is None
    assert meta.navic_satellites_used is None


def test_bhuvan_status_endpoint_returns_valid_structure() -> None:
    app = create_app()
    with TestClient(app) as client:
        res = client.get("/api/system/bhuvan-status")
        assert res.status_code == 200
        body = res.json()
        assert "reachable" in body
        assert "endpoint" in body
