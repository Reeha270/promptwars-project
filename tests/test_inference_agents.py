"""Unit and integration tests for ONNX inference, decoding, and Gemini agent grounding."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from app.config import Settings
from app.schemas import BoundingBox, CameraMetadata, Detection, MissionRecord
from app.services.agents import run_specialized_agents, verify_gemini_connectivity
from app.services.inference import (
    VISDRONE_CLASSES,
    OnnxDetectorService,
    map_label_to_category,
)


@dataclass
class _DummyTensorMeta:
    name: str
    shape: list[int]


class _FakeOnnxSession:
    """Lightweight fake InferenceSession returning deterministic (1, N, 6) predictions."""

    def __init__(self, raw_output: np.ndarray) -> None:
        self._raw_output = raw_output

    def get_inputs(self) -> list[_DummyTensorMeta]:
        return [_DummyTensorMeta(name="images", shape=[1, 3, 640, 640])]

    def get_outputs(self) -> list[_DummyTensorMeta]:
        return [_DummyTensorMeta(name="output0", shape=list(self._raw_output.shape))]

    def get_providers(self) -> list[str]:
        return ["CPUExecutionProvider"]

    def get_modelmeta(self) -> SimpleNamespace:
        return SimpleNamespace(custom_metadata_map={"description": "FakeVisDroneONNX"})

    def run(self, _output_names: object, _inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
        return [self._raw_output]


def test_category_mapping_covers_domain_classes() -> None:
    assert map_label_to_category("pedestrian") == "person"
    assert map_label_to_category("People") == "person"
    assert map_label_to_category("car") == "vehicle"
    assert map_label_to_category("awning-tricycle") == "vehicle"
    assert map_label_to_category("building") == "building"
    assert map_label_to_category("debris") == "other"


def test_letterbox_preserves_aspect_ratio_and_target_shape() -> None:
    img = np.zeros((300, 600, 3), dtype=np.uint8)
    padded, scale, (pad_x, pad_y) = OnnxDetectorService._letterbox(img, (640, 640))
    assert padded.shape == (640, 640, 3)
    assert abs(scale - (640.0 / 600.0)) < 1e-4
    assert pad_x == 0
    assert pad_y == 160


def test_decode_outputs_nms_free_format() -> None:
    service = OnnxDetectorService()
    # [x1, y1, x2, y2, conf, class_id] in 640x640 letterboxed space
    raw = np.zeros((1, 3, 6), dtype=np.float32)
    raw[0, 0] = [100.0, 120.0, 200.0, 220.0, 0.91, 3.0]  # car
    raw[0, 1] = [10.0, 10.0, 30.0, 40.0, 0.12, 0.0]     # below threshold
    raw[0, 2] = [300.0, 200.0, 340.0, 260.0, 0.78, 0.0]  # pedestrian

    dets = service._decode_outputs(
        raw,
        labels=VISDRONE_CLASSES,
        orig_w=640,
        orig_h=640,
        scale=1.0,
        pad=(0.0, 0.0),
        conf_threshold=0.25,
        iou_threshold=0.45,
    )
    assert len(dets) == 2
    assert dets[0].category == "vehicle"
    assert dets[0].label == "car"
    assert dets[1].category == "person"
    assert dets[1].label == "pedestrian"


def test_decode_outputs_yolov8_raw_format() -> None:
    service = OnnxDetectorService()
    # Shape (1, 4 + 10, 4): 4 anchors, 10 VisDrone classes
    raw = np.zeros((1, 14, 4), dtype=np.float32)
    # Anchor 0: cx=320, cy=320, w=80, h=40, class 5 ('truck') score=0.88
    raw[0, :4, 0] = [320.0, 320.0, 80.0, 40.0]
    raw[0, 4 + 5, 0] = 0.88
    # Anchor 1: overlapping box with lower score -> suppressed by NMS
    raw[0, :4, 1] = [322.0, 322.0, 80.0, 40.0]
    raw[0, 4 + 5, 1] = 0.65

    dets = service._decode_outputs(
        raw,
        labels=VISDRONE_CLASSES,
        orig_w=640,
        orig_h=640,
        scale=1.0,
        pad=(0.0, 0.0),
        conf_threshold=0.25,
        iou_threshold=0.45,
    )
    assert len(dets) == 1
    assert dets[0].label == "truck"
    assert dets[0].category == "vehicle"


def test_shared_image_and_video_inference_pipeline(tmp_path: Path) -> None:
    service = OnnxDetectorService()
    raw = np.zeros((1, 2, 6), dtype=np.float32)
    raw[0, 0] = [50.0, 60.0, 140.0, 150.0, 0.85, 3.0]
    fake_session = _FakeOnnxSession(raw)

    img_path = tmp_path / "sample.png"
    out_img = tmp_path / "out.jpg"
    frame = np.full((480, 640, 3), 80, dtype=np.uint8)
    cv2.imwrite(str(img_path), frame)

    video_path = tmp_path / "sample.avi"
    out_video = tmp_path / "out.mp4"
    out_keyframe = tmp_path / "keyframe.jpg"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (640, 480)
    )
    for _ in range(4):
        writer.write(frame)
    writer.release()

    with patch.object(service, "_load_session", return_value=(fake_session, VISDRONE_CLASSES, "FakeONNX")):
        img_dets, img_metrics, (w, h), cats = service.run_image_inference(
            img_path, out_img, tmp_path / "dummy.onnx"
        )
        assert (w, h) == (640, 480)
        assert len(img_dets) == 1
        assert img_metrics.frames_processed == 1
        assert "vehicle" in cats
        assert out_img.exists()

        vid_dets, vid_metrics, _, _ = service.run_video_inference(
            video_path, out_video, out_keyframe, tmp_path / "dummy.onnx", sample_stride=2
        )
        assert vid_metrics.frames_processed == 2
        assert len(vid_dets) == 2
        assert vid_dets[0].frame_index == 0
        assert vid_dets[1].frame_index == 2
        assert out_keyframe.exists()


def _sample_mission_for_agents() -> MissionRecord:
    return MissionRecord(
        mission_id="agent-test-01",
        name="Chennai Sector Agent Test",
        source_type="uav_image",
        dataset_attribution="Test Dataset",
        license_info="CC BY 4.0",
        created_at=datetime.now(UTC),
        media_type="image",
        camera_metadata=CameraMetadata(
            latitude=13.0827,
            longitude=80.2707,
            altitude_m=50.0,
            georeference_status="verified",
            metadata_source="unit_test",
        ),
        detections=[
            Detection(
                detection_id="D001",
                label="car",
                category="vehicle",
                confidence=0.92,
                bbox=BoundingBox(x1=10, y1=10, x2=60, y2=60),
                center_px=(35.0, 35.0),
                latitude=13.0827,
                longitude=80.2707,
            )
        ],
        detection_counts={"person": 0, "vehicle": 1, "building": 0, "other": 0},
    )


def test_gemini_unavailable_fallback_without_api_key(tmp_path: Path) -> None:
    settings = Settings(project_root=tmp_path, gemini_api_key="")
    status = verify_gemini_connectivity(settings)
    assert status["connected"] is False
    assert status["available_models"] == []

    outputs, recs = run_specialized_agents(_sample_mission_for_agents(), settings)
    assert len(outputs) == 5
    assert all(o.status == "unavailable" for o in outputs)
    assert recs == []


def test_agents_strip_ungrounded_evidence_refs(tmp_path: Path) -> None:
    settings = Settings(project_root=tmp_path, gemini_api_key="test-key-placeholder", gemini_model="gemini-3.8-flash")
    mission = _sample_mission_for_agents()

    agent_json = json.dumps(
        {
            "summary": "Observed stranded vehicle D001.",
            "findings": ["Vehicle D001 detected."],
            "evidence_refs": ["D001", "D999_FAKE"],
            "recommended_actions": ["Verify access around D001."],
        }
    )
    planner_json = json.dumps(
        {
            "summary": "Prioritized check for D001.",
            "findings": ["Single vehicle telemetry validated."],
            "evidence_refs": ["D001", "CELL_FAKE"],
            "recommendations": [
                {
                    "priority": "HIGH",
                    "title": "Inspect flooded vehicle corridor",
                    "rationale": "Grounded in D001.",
                    "evidence_ids": ["D001", "HALLUCINATED_ID"],
                    "detection_id_for_coords": "D001",
                }
            ],
        }
    )

    responses = [
        SimpleNamespace(text=agent_json),
        SimpleNamespace(text=agent_json),
        SimpleNamespace(text=agent_json),
        SimpleNamespace(text=agent_json),
        SimpleNamespace(text=planner_json),
    ]

    seen_models: list[str] = []

    class _FakeModels:
        def generate_content(self, **kwargs: object) -> SimpleNamespace:
            seen_models.append(str(kwargs.get("model", "")))
            return responses.pop(0)

    class _FakeClient:
        def __init__(self, **_kwargs: object) -> None:
            self.models = _FakeModels()

    with patch("app.services.agents.genai.Client", _FakeClient):
        outputs, recs = run_specialized_agents(mission, settings)

    assert len(outputs) == 5
    assert all(o.status == "completed" for o in outputs)
    assert seen_models == ["gemini-3.8-flash"] * 5
    assert all(o.model_used == "gemini-3.8-flash" for o in outputs)
    for output in outputs:
        assert output.evidence_refs == ["D001"]
    assert len(recs) == 1
    assert recs[0].evidence_ids == ["D001"]
    assert recs[0].coordinates == (13.0827, 80.2707)


def test_agents_retry_transient_503_error(tmp_path: Path) -> None:
    settings = Settings(project_root=tmp_path, gemini_api_key="test-key-placeholder", gemini_model="gemini-3.8-flash")
    mission = _sample_mission_for_agents()
    valid_agent = json.dumps(
        {
            "summary": "Recovered after 503.",
            "findings": ["D001 confirmed."],
            "evidence_refs": ["D001"],
            "recommended_actions": [],
        }
    )
    valid_planner = json.dumps(
        {
            "summary": "Planner recovered.",
            "findings": [],
            "evidence_refs": ["D001"],
            "recommendations": [],
        }
    )
    calls = {"count": 0}

    class _FlakyModels:
        def generate_content(self, **_kwargs: object) -> SimpleNamespace:
            calls["count"] += 1
            if calls["count"] == 1:
                raise RuntimeError("503 UNAVAILABLE")
            return SimpleNamespace(text=valid_planner if calls["count"] >= 6 else valid_agent)

    class _FlakyClient:
        def __init__(self, **_kwargs: object) -> None:
            self.models = _FlakyModels()

    with patch("app.services.agents.genai.Client", _FlakyClient), patch("app.services.agents.time.sleep"):
        outputs, _ = run_specialized_agents(mission, settings)

    assert calls["count"] == 6
    assert all(o.status == "completed" for o in outputs)
