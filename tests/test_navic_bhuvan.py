"""Tests for NavIC-derived telemetry parsing and ISRO Bhuvan endpoint handling."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import httpx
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


def test_video_sidecar_skips_exif_image_open_and_loads_navic(tmp_path: Path) -> None:
    video_path = tmp_path / "chennai_sortie.mp4"
    video_path.write_bytes(b"placeholder-video")
    sidecar = tmp_path / "chennai_sortie.json"
    sidecar.write_text(
        json.dumps(
            {
                "latitude": 13.05,
                "longitude": 80.25,
                "altitude_m": 50.0,
                "fov_horizontal_deg": 78.0,
                "gnss_constellation": "NavIC + GPS Multi-GNSS",
            }
        ),
        encoding="utf-8",
    )
    meta = extract_camera_metadata(video_path, sidecar_path=sidecar)
    assert meta.georeference_status == "verified"
    assert meta.gnss_constellation == "NavIC + GPS Multi-GNSS"


def test_navic_never_fabricated_when_absent(tmp_path: Path) -> None:
    img_path = tmp_path / "plain.png"
    Image.new("RGB", (640, 480), color=(10, 20, 30)).save(img_path)

    meta = extract_camera_metadata(img_path)
    assert meta.gnss_constellation == "unavailable"
    assert meta.navic_hdop is None
    assert meta.navic_satellites_used is None


def test_bhuvan_status_parses_verified_wms_capabilities() -> None:
    xml_bytes = (
        b'<?xml version="1.0" encoding="UTF-8"?>'
        b"<WMT_MS_Capabilities><Service><Name>OGC:WMS</Name></Service>"
        b"<Capability><Layer><Name>bhuvan:chennai_flood</Name>"
        b"<Layer><Name>bhuvan:tn_roads</Name></Layer></Layer></Capability>"
        b"</WMT_MS_Capabilities>"
    )

    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def iter_bytes(self, chunk_size: int = 8192):
            yield xml_bytes

    class _FakeClient:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def __enter__(self) -> _FakeClient:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        @contextmanager
        def stream(self, _method: str, _url: str):
            yield _FakeResp()

    app = create_app()
    with TestClient(app) as client:
        with patch("app.main.httpx.Client", _FakeClient):
            res = client.get("/api/system/bhuvan-status")
    assert res.status_code == 200
    body = res.json()
    assert body["reachable"] is True
    assert body["sample_layers"] == ["bhuvan:chennai_flood", "bhuvan:tn_roads"]


def test_bhuvan_status_handles_timeout_gracefully() -> None:
    class _TimeoutClient:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def __enter__(self) -> _TimeoutClient:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def stream(self, _method: str, _url: str):
            raise httpx.ReadTimeout("timed out")

    app = create_app()
    with TestClient(app) as client:
        with patch("app.main.httpx.Client", _TimeoutClient):
            res = client.get("/api/system/bhuvan-status")
    assert res.status_code == 200
    body = res.json()
    assert body["reachable"] is False
    assert body["sample_layers"] == []
    assert "timed out" in body["reason"]
