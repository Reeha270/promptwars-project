"""Mission orchestration, ingestion, validation, and thread-safe in-memory store."""

from __future__ import annotations

import json
import re
import shutil
import threading
import uuid
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2

from app.config import Settings
from app.schemas import (
    AccuracyEvaluation,
    DamageMetrics,
    Detection,
    InferenceMetrics,
    MissionRecord,
    ResponseRecommendation,
)
from app.services.agents import run_specialized_agents
from app.services.damage import compute_before_after_damage
from app.services.evaluation import evaluate_against_ground_truth
from app.services.georef import extract_camera_metadata, georeference_detections
from app.services.inference import detector_service

ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}
ALLOWED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".webm"}
SAFE_FILENAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def sanitize_filename(filename: str) -> str:
    """Strip directory traversal and unsafe characters from uploaded filenames."""
    base = Path(filename or "upload.bin").name
    cleaned = SAFE_FILENAME_RE.sub("_", base).strip("._")
    return cleaned or "upload.bin"


class MissionStore:
    """Thread-safe store managing curated real missions and uploaded runs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._missions: dict[str, MissionRecord] = {}

    def list_missions(self) -> list[MissionRecord]:
        with self._lock:
            return sorted(
                self._missions.values(),
                key=lambda m: m.created_at,
                reverse=True,
            )

    def get(self, mission_id: str) -> MissionRecord | None:
        with self._lock:
            return self._missions.get(mission_id)

    def save(self, mission: MissionRecord) -> MissionRecord:
        with self._lock:
            self._missions[mission.mission_id] = mission
            return mission

    def update_recommendation_review(
        self,
        mission_id: str,
        rec_id: str,
        review_status: str,
        reviewer_note: str | None = None,
    ) -> ResponseRecommendation | None:
        with self._lock:
            mission = self._missions.get(mission_id)
            if mission is None:
                return None
            for rec in mission.recommendations:
                if rec.recommendation_id == rec_id:
                    rec.review_status = review_status  # type: ignore[assignment]
                    rec.reviewer_note = reviewer_note
                    return rec
            return None


mission_store = MissionStore()


def _to_media_url(path: Path, settings: Settings) -> str | None:
    """Convert a path inside data/samples, data/uploads, or data/outputs into a safe URL."""
    resolved = path.resolve()
    for mount, root in (
        ("/media/samples", settings.samples_dir.resolve()),
        ("/media/uploads", settings.uploads_dir.resolve()),
        ("/media/outputs", settings.outputs_dir.resolve()),
    ):
        try:
            rel = resolved.relative_to(root)
            return f"{mount}/{rel.as_posix()}"
        except ValueError:
            continue
    return None


def _count_categories(detections: list[Detection]) -> dict[str, int]:
    counts = Counter(det.category for det in detections)
    return {
        "person": counts.get("person", 0),
        "vehicle": counts.get("vehicle", 0),
        "building": counts.get("building", 0),
        "other": counts.get("other", 0),
    }


def process_mission(
    mission_id: str,
    name: str,
    source_type: str,
    dataset_attribution: str,
    license_info: str,
    primary_media_path: Path,
    settings: Settings,
    sidecar_metadata_path: Path | None = None,
    override_metadata: dict[str, Any] | None = None,
    pre_image_path: Path | None = None,
    post_image_path: Path | None = None,
    ground_truth_path: Path | None = None,
    run_agents: bool = True,
) -> MissionRecord:
    """Run full ResQOrbit pipeline: metadata, ONNX CPU inference, georef, damage, eval, agents."""
    settings.ensure_directories()
    warnings: list[str] = []

    ext = primary_media_path.suffix.lower()
    is_video = ext in ALLOWED_VIDEO_EXTS
    media_type: str = "video" if is_video else "image"

    if not primary_media_path.exists():
        raise FileNotFoundError(f"Primary media not found: {primary_media_path}")

    # Validate media decodability before inference
    if is_video:
        cap = cv2.VideoCapture(str(primary_media_path))
        ok = cap.isOpened()
        cap.release()
        if not ok:
            raise ValueError(f"Invalid or corrupted video file: {primary_media_path.name}")
    else:
        probe = cv2.imread(str(primary_media_path), cv2.IMREAD_COLOR)
        if probe is None:
            raise ValueError(f"Invalid or unsupported image file: {primary_media_path.name}")

    # Extract genuine camera/geospatial metadata
    camera_meta = extract_camera_metadata(
        image_path=primary_media_path,
        sidecar_path=sidecar_metadata_path,
        override_metadata=override_metadata,
    )

    if camera_meta.georeference_status == "unavailable":
        warnings.append(
            "Georeferencing unavailable: image/video lacks GPS metadata and no coordinates were supplied."
        )
    elif camera_meta.georeference_status == "partial":
        warnings.append(
            "Partial georeferencing only: GPS center available, but missing altitude/FOV or GSD prevents pixel-level projection."
        )

    detections: list[Detection] = []
    inf_metrics: InferenceMetrics | None = None
    annotated_path: Path | None = None
    keyframe_path: Path | None = None
    supported_categories: set[str] = set()

    if settings.detector_model_path.exists():
        if is_video:
            annotated_path = settings.outputs_dir / f"{mission_id}_annotated.mp4"
            keyframe_path = settings.outputs_dir / f"{mission_id}_keyframe.jpg"
            detections, inf_metrics, (img_w, img_h), supported_categories = (
                detector_service.run_video_inference(
                    video_path=primary_media_path,
                    output_video_path=annotated_path,
                    keyframe_output_path=keyframe_path,
                    model_path=settings.detector_model_path,
                )
            )
        else:
            annotated_path = settings.outputs_dir / f"{mission_id}_annotated.jpg"
            detections, inf_metrics, (img_w, img_h), supported_categories = (
                detector_service.run_image_inference(
                    image_path=primary_media_path,
                    output_path=annotated_path,
                    model_path=settings.detector_model_path,
                )
            )

        if "building" not in supported_categories:
            warnings.append(
                f"Active ONNX detector ({settings.detector_model_path.name}) outputs classes for "
                f"{sorted(supported_categories)}; dedicated building footprints are evaluated via "
                "before/after structural change analysis rather than bounding boxes."
            )

        georeference_detections(detections, camera_meta, img_w, img_h)
    else:
        warnings.append(
            f"ONNX detector missing at {settings.detector_model_path}. Run scripts/fetch_assets.py."
        )

    # Before/after damage analysis
    damage_metrics = DamageMetrics(
        status="unavailable",
        reason="No pre/post disaster image pair provided for this mission.",
    )
    if pre_image_path and post_image_path:
        overlay_path = settings.outputs_dir / f"{mission_id}_damage_overlay.png"
        damage_metrics = compute_before_after_damage(
            pre_image_path=pre_image_path,
            post_image_path=post_image_path,
            overlay_output_path=overlay_path,
            pre_media_url=_to_media_url(pre_image_path, settings),
            post_media_url=_to_media_url(post_image_path, settings),
            overlay_media_url=_to_media_url(overlay_path, settings),
        )

    # Independent ground-truth evaluation
    accuracy_eval: AccuracyEvaluation = evaluate_against_ground_truth(
        detections=detections,
        ground_truth_path=ground_truth_path,
    )

    mission = MissionRecord(
        mission_id=mission_id,
        name=name,
        source_type=source_type,  # type: ignore[arg-type]
        dataset_attribution=dataset_attribution,
        license_info=license_info,
        created_at=datetime.now(UTC),
        media_type=media_type,  # type: ignore[arg-type]
        original_media_url=_to_media_url(primary_media_path, settings),
        annotated_media_url=(
            _to_media_url(keyframe_path, settings)
            if is_video and keyframe_path and keyframe_path.exists()
            else (_to_media_url(annotated_path, settings) if annotated_path else None)
        ),
        annotated_video_url=(
            _to_media_url(annotated_path, settings)
            if is_video and annotated_path and annotated_path.exists()
            else None
        ),
        pre_media_url=_to_media_url(pre_image_path, settings) if pre_image_path else None,
        post_media_url=_to_media_url(post_image_path, settings) if post_image_path else None,
        camera_metadata=camera_meta,
        detections=detections,
        detection_counts=_count_categories(detections),
        inference_metrics=inf_metrics,
        damage_metrics=damage_metrics,
        accuracy_evaluation=accuracy_eval,
        warnings=warnings,
    )

    if run_agents:
        visual_path = keyframe_path if (is_video and keyframe_path) else annotated_path
        agent_outputs, recs = run_specialized_agents(
            mission=mission,
            settings=settings,
            visual_evidence_path=visual_path,
        )
        mission.agent_outputs = agent_outputs
        mission.recommendations = recs

    return mission_store.save(mission)


def load_curated_missions(settings: Settings, run_agents: bool = False) -> list[MissionRecord]:
    """Load curated real-world missions described in data/samples/manifest.json."""
    manifest_path = settings.samples_dir / "manifest.json"
    if not manifest_path.exists():
        return []

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    loaded: list[MissionRecord] = []
    for entry in manifest.get("missions", []):
        mission_id = str(entry["mission_id"])
        if mission_store.get(mission_id) is not None:
            loaded.append(mission_store.get(mission_id))  # type: ignore[arg-type]
            continue
        primary_rel = entry.get("primary_media")
        if not primary_rel:
            continue
        primary_path = settings.samples_dir / primary_rel
        if not primary_path.exists():
            continue

        sidecar = (
            settings.samples_dir / entry["sidecar_metadata"]
            if entry.get("sidecar_metadata")
            else None
        )
        pre_path = (
            settings.samples_dir / entry["pre_image"]
            if entry.get("pre_image")
            else None
        )
        post_path = (
            settings.samples_dir / entry["post_image"]
            if entry.get("post_image")
            else None
        )
        gt_path = (
            settings.samples_dir / entry["ground_truth"]
            if entry.get("ground_truth")
            else None
        )

        record = process_mission(
            mission_id=mission_id,
            name=str(entry["name"]),
            source_type=str(entry.get("source_type", "uav_image")),
            dataset_attribution=str(entry.get("dataset_attribution", "Verified Open Dataset")),
            license_info=str(entry.get("license_info", "See dataset attribution")),
            primary_media_path=primary_path,
            settings=settings,
            sidecar_metadata_path=sidecar,
            override_metadata=entry.get("metadata_override"),
            pre_image_path=pre_path,
            post_image_path=post_path,
            ground_truth_path=gt_path,
            run_agents=run_agents,
        )
        loaded.append(record)
    return loaded


def create_upload_mission(
    name: str,
    primary_filename: str,
    primary_bytes: bytes,
    settings: Settings,
    pre_filename: str | None = None,
    pre_bytes: bytes | None = None,
    post_filename: str | None = None,
    post_bytes: bytes | None = None,
    override_metadata: dict[str, Any] | None = None,
    run_agents: bool = True,
) -> MissionRecord:
    """Validate and ingest user-uploaded UAV/satellite imagery or video."""
    mission_id = f"upload-{uuid.uuid4().hex[:8]}"
    safe_primary = sanitize_filename(primary_filename)
    ext = Path(safe_primary).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTS | ALLOWED_VIDEO_EXTS:
        raise ValueError(
            f"Unsupported file extension '{ext}'. Allowed: {sorted(ALLOWED_IMAGE_EXTS | ALLOWED_VIDEO_EXTS)}"
        )
    if len(primary_bytes) == 0 or len(primary_bytes) > settings.max_upload_bytes:
        raise ValueError(
            f"Upload size must be between 1 byte and {settings.max_upload_bytes // (1024 * 1024)} MB."
        )

    mission_upload_dir = settings.uploads_dir / mission_id
    mission_upload_dir.mkdir(parents=True, exist_ok=True)
    try:
        primary_path = mission_upload_dir / safe_primary
        primary_path.write_bytes(primary_bytes)

        pre_path: Path | None = None
        post_path: Path | None = None
        if pre_filename and pre_bytes:
            safe_pre = sanitize_filename(pre_filename)
            if Path(safe_pre).suffix.lower() not in ALLOWED_IMAGE_EXTS:
                raise ValueError("Pre-disaster file must be a supported image format.")
            pre_path = mission_upload_dir / f"pre_{safe_pre}"
            pre_path.write_bytes(pre_bytes)
        if post_filename and post_bytes:
            safe_post = sanitize_filename(post_filename)
            if Path(safe_post).suffix.lower() not in ALLOWED_IMAGE_EXTS:
                raise ValueError("Post-disaster file must be a supported image format.")
            post_path = mission_upload_dir / f"post_{safe_post}"
            post_path.write_bytes(post_bytes)

        # If user uploaded pre+post without separate post as primary, or primary is post:
        if pre_path and not post_path and ext in ALLOWED_IMAGE_EXTS:
            post_path = primary_path

        return process_mission(
            mission_id=mission_id,
            name=name.strip() or f"Uploaded Mission ({safe_primary})",
            source_type="uav_video" if ext in ALLOWED_VIDEO_EXTS else "upload",
            dataset_attribution="User-uploaded imagery/video",
            license_info="User-provided",
            primary_media_path=primary_path,
            settings=settings,
            override_metadata=override_metadata,
            pre_image_path=pre_path,
            post_image_path=post_path,
            ground_truth_path=None,
            run_agents=run_agents,
        )
    except Exception:
        shutil.rmtree(mission_upload_dir, ignore_errors=True)
        raise
