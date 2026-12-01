"""Integration tests for FastAPI routes, upload validation, exports, and human review."""

from __future__ import annotations

import io
import json
from datetime import UTC, datetime
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.main import create_app
from app.schemas import CameraMetadata, MissionRecord, ResponseRecommendation
from app.services.missions import mission_store


def _make_png_bytes(width: int = 320, height: int = 240) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(45, 70, 95)).save(buf, format="PNG")
    return buf.getvalue()


def _isolated_settings(tmp_path: Path, max_upload_bytes: int = 50 * 1024 * 1024) -> Settings:
    base = Settings()
    uploads = tmp_path / "uploads"
    outputs = tmp_path / "outputs"
    uploads.mkdir(parents=True, exist_ok=True)
    outputs.mkdir(parents=True, exist_ok=True)
    return Settings(
        project_root=base.project_root,
        data_dir=tmp_path,
        samples_dir=base.samples_dir,
        models_dir=base.models_dir,
        uploads_dir=uploads,
        outputs_dir=outputs,
        gemini_api_key="",
        detector_model_path=base.detector_model_path,
        max_upload_bytes=max_upload_bytes,
    )


def test_dashboard_and_health_endpoints_with_security_headers() -> None:
    app = create_app()
    with TestClient(app) as client:
        res_html = client.get("/")
        assert res_html.status_code == 200
        assert "ResQOrbit" in res_html.text
        assert 'class="skip-link"' in res_html.text
        assert 'aria-live="polite"' in res_html.text
        assert res_html.headers.get("x-content-type-options") == "nosniff"
        assert res_html.headers.get("x-frame-options") == "DENY"
        assert res_html.headers.get("referrer-policy") == "strict-origin-when-cross-origin"

        res_health = client.get("/api/health")
        assert res_health.status_code == 200
        assert res_health.json()["status"] == "ok"


def test_upload_rejects_invalid_extension_and_cleans_corrupt_upload(tmp_path: Path) -> None:
    app = create_app()
    iso = _isolated_settings(tmp_path)
    with TestClient(app) as client:
        app.state.settings = iso
        res_bad = client.post(
            "/api/missions/upload",
            data={"name": "Bad Upload", "run_agents": "false"},
            files={"primary_file": ("../../evil.exe", b"MZ1234", "application/octet-stream")},
        )
        assert res_bad.status_code == 400

        res_corrupt = client.post(
            "/api/missions/upload",
            data={"name": "Corrupt JPG", "run_agents": "false"},
            files={"primary_file": ("corrupt.jpg", b"not-a-real-jpeg", "image/jpeg")},
        )
        assert res_corrupt.status_code == 400
        assert list(iso.uploads_dir.iterdir()) == []


def test_upload_rejects_oversized_payload_before_full_buffering(tmp_path: Path) -> None:
    app = create_app()
    iso = _isolated_settings(tmp_path, max_upload_bytes=128)
    with TestClient(app) as client:
        app.state.settings = iso
        res_big = client.post(
            "/api/missions/upload",
            data={"name": "Too Large", "run_agents": "false"},
            files={"primary_file": ("large.png", _make_png_bytes(200, 200), "image/png")},
        )
        assert res_big.status_code == 413
        assert list(iso.uploads_dir.iterdir()) == []


def test_upload_valid_image_isolated_to_tmp_and_exports(tmp_path: Path) -> None:
    app = create_app()
    iso = _isolated_settings(tmp_path)
    with TestClient(app) as client:
        app.state.settings = iso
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
        assert len(list(iso.uploads_dir.iterdir())) == 1

        mission_id = mission["mission_id"]
        res_csv = client.get(f"/api/missions/{mission_id}/export.csv")
        assert res_csv.status_code == 200
        assert "mission_id,mission_name,detection_id" in res_csv.text
        assert f"{mission_id}_detections.csv" in res_csv.headers.get("content-disposition", "")

        res_geo = client.get(f"/api/missions/{mission_id}/export.geojson")
        assert res_geo.status_code == 200
        geo_json = json.loads(res_geo.text)
        assert geo_json["type"] == "FeatureCollection"


def test_human_review_update_persists_status_and_note() -> None:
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
            json={
                "review_status": "approved",
                "reviewer_note": "Confirmed by Chennai EOC shift lead.",
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["review_status"] == "approved"
        assert body["reviewer_note"] == "Confirmed by Chennai EOC shift lead."

        stored = mission_store.get("review-test-01")
        assert stored is not None
        assert stored.recommendations[0].reviewer_note == "Confirmed by Chennai EOC shift lead."
