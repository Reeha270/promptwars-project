"""Integration tests for FastAPI routes, upload validation, exports, and human review."""

from __future__ import annotations

import io
import json
from datetime import UTC, datetime
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from app.main import create_app
from app.schemas import CameraMetadata, MissionRecord, ResponseRecommendation
from app.services.missions import mission_store


def _make_png_bytes(width: int = 320, height: int = 240) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(45, 70, 95)).save(buf, format="PNG")
    return buf.getvalue()


def test_dashboard_and_health_endpoints() -> None:
    app = create_app()
    with TestClient(app) as client:
        res_html = client.get("/")
        assert res_html.status_code == 200
        assert "ResQOrbit" in res_html.text
        assert 'class="skip-link"' in res_html.text
        assert 'aria-live="polite"' in res_html.text

        res_health = client.get("/api/health")
        assert res_health.status_code == 200
        body = res_health.json()
        assert body["status"] == "ok"


def test_upload_rejects_invalid_extension_and_sanitizes(tmp_path: Path) -> None:
    app = create_app()
    with TestClient(app) as client:
        res_bad = client.post(
            "/api/missions/upload",
            data={"name": "Bad Upload", "run_agents": "false"},
            files={"primary_file": ("../../evil.exe", b"MZ1234", "application/octet-stream")},
        )
        assert res_bad.status_code == 400


def test_upload_valid_image_handles_missing_metadata_and_review_gate() -> None:
    app = create_app()
    with TestClient(app) as client:
        png_bytes = _make_png_bytes()
        res = client.post(
            "/api/missions/upload",
            data={"name": "Unit Upload Test", "run_agents": "false"},
            files={"primary_file": ("field_uav.png", png_bytes, "image/png")},
        )
        assert res.status_code == 200
        mission = res.json()
        assert mission["camera_metadata"]["georeference_status"] == "unavailable"
        assert mission["accuracy_evaluation"]["ten_meter_target_verified"] is False

        mission_id = mission["mission_id"]
        res_csv = client.get(f"/api/missions/{mission_id}/export.csv")
        assert res_csv.status_code == 200
        assert "mission_id,mission_name,detection_id" in res_csv.text

        res_geo = client.get(f"/api/missions/{mission_id}/export.geojson")
        assert res_geo.status_code == 200
        geo_json = json.loads(res_geo.text)
        assert geo_json["type"] == "FeatureCollection"


def test_human_review_update_endpoint() -> None:
    app = create_app()
    rec_mission = MissionRecord(
        mission_id="review-test-01",
        name="Review Gate Test",
        source_type="uav_image",
        dataset_attribution="Test",
        license_info="CC BY 4.0",
        created_at=datetime.now(UTC),
        media_type="image",
        camera_metadata=CameraMetadata(),
        recommendations=[
            ResponseRecommendation(
                recommendation_id="REC-01",
                priority="HIGH",
                title="Dispatch reconnaissance team",
                rationale="Grounded in D001",
                evidence_ids=["D001"],
            )
        ],
    )
    mission_store.save(rec_mission)

    with TestClient(app) as client:
        res = client.patch(
            "/api/missions/review-test-01/recommendations/REC-01/review",
            json={"review_status": "approved"},
        )
        assert res.status_code == 200
        assert res.json()["review_status"] == "approved"
