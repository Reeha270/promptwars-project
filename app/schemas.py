"""Pydantic schemas for ResQOrbit API, geospatial metadata, detections, and AI agents."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class CameraMetadata(BaseModel):
    """Genuine camera/sensor metadata extracted from EXIF, sidecar JSON, or mission manifest."""

    latitude: float | None = Field(default=None, ge=-90.0, le=90.0)
    longitude: float | None = Field(default=None, ge=-180.0, le=180.0)
    altitude_m: float | None = Field(default=None, ge=0.0)
    heading_deg: float | None = Field(default=None, ge=0.0, le=360.0)
    pitch_deg: float | None = Field(default=None, ge=-90.0, le=90.0)
    roll_deg: float | None = Field(default=None, ge=-180.0, le=180.0)
    fov_horizontal_deg: float | None = Field(default=None, gt=0.0, lt=180.0)
    gsd_m_per_px: float | None = Field(default=None, gt=0.0)
    epsg_code: str = Field(default="EPSG:4326")
    gnss_constellation: str = Field(default="unavailable")
    positioning_datum: str = Field(default="WGS84")
    navic_hdop: float | None = Field(default=None, ge=0.0)
    navic_satellites_used: int | None = Field(default=None, ge=0)
    telemetry_note: str | None = None
    metadata_source: str = Field(default="unavailable")
    georeference_status: Literal["verified", "partial", "unavailable"] = "unavailable"
    missing_fields: list[str] = Field(default_factory=list)


class BoundingBox(BaseModel):
    """Pixel-space bounding box [x1, y1, x2, y2]."""

    x1: float
    y1: float
    x2: float
    y2: float


class Detection(BaseModel):
    """Single object detection from ONNX CPU runtime."""

    detection_id: str
    label: str
    category: Literal["person", "vehicle", "building", "other"]
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBox
    center_px: tuple[float, float]
    latitude: float | None = None
    longitude: float | None = None
    utm_easting: float | None = None
    utm_northing: float | None = None
    utm_crs: str | None = None
    georef_uncertainty_note: str | None = None
    frame_index: int | None = None


class InferenceMetrics(BaseModel):
    """Measured CPU inference timing and throughput metrics."""

    model_name: str
    model_source: str
    provider: str = "CPUExecutionProvider"
    image_width: int
    image_height: int
    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float
    total_ms: float
    fps_equivalent: float
    frames_processed: int = 1


class DamageMetrics(BaseModel):
    """Genuine pixel/region comparison metrics between pre-disaster and post-disaster imagery."""

    status: Literal["computed", "unavailable"] = "unavailable"
    reason: str | None = None
    pre_image_path: str | None = None
    post_image_path: str | None = None
    overlay_image_url: str | None = None
    mean_abs_diff: float | None = None
    ssim_like_score: float | None = None
    changed_area_pct: float | None = None
    severe_change_pct: float | None = None
    water_expansion_pct: float | None = None
    affected_cells: list[dict[str, Any]] = Field(default_factory=list)


class AccuracyEvaluation(BaseModel):
    """Evaluation against independent ground truth when available."""

    status: Literal["evaluated", "unavailable"] = "unavailable"
    ground_truth_source: str | None = None
    notes: str
    precision: float | None = None
    recall: float | None = None
    f1_score: float | None = None
    iou_threshold: float | None = None
    true_positives: int | None = None
    false_positives: int | None = None
    false_negatives: int | None = None
    spatial_error_m_mean: float | None = None
    ten_meter_target_verified: bool = False


class AgentOutput(BaseModel):
    """Structured output from one specialized Gemini agent."""

    agent_name: str
    role: str
    status: Literal["completed", "unavailable", "error"]
    model_used: str | None = None
    latency_ms: float | None = None
    summary: str
    findings: list[str] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)
    recommended_actions: list[str] = Field(default_factory=list)
    requires_human_review: bool = True
    confidence_note: str = "Human review required before operational dispatch."
    error_detail: str | None = None


class ResponseRecommendation(BaseModel):
    """Evidence-grounded recommendation requiring human review."""

    recommendation_id: str
    priority: Literal["CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO"]
    title: str
    rationale: str
    evidence_ids: list[str]
    coordinates: tuple[float, float] | None = None
    requires_human_review: bool = True
    review_status: Literal["pending_human_review", "approved", "rejected"] = "pending_human_review"
    reviewer_note: str | None = None


class MissionRecord(BaseModel):
    """Complete mission state returned to the dashboard and API clients."""

    mission_id: str
    name: str
    source_type: Literal["uav_image", "uav_video", "satellite_pair", "upload"]
    dataset_attribution: str
    license_info: str
    created_at: datetime
    media_type: Literal["image", "video"]
    original_media_url: str | None = None
    annotated_media_url: str | None = None
    annotated_video_url: str | None = None
    pre_media_url: str | None = None
    post_media_url: str | None = None
    camera_metadata: CameraMetadata
    detections: list[Detection] = Field(default_factory=list)
    detection_counts: dict[str, int] = Field(default_factory=dict)
    inference_metrics: InferenceMetrics | None = None
    damage_metrics: DamageMetrics = Field(default_factory=DamageMetrics)
    accuracy_evaluation: AccuracyEvaluation = Field(
        default_factory=lambda: AccuracyEvaluation(
            status="unavailable",
            notes="No independent ground-truth labels loaded for this mission.",
        )
    )
    agent_outputs: list[AgentOutput] = Field(default_factory=list)
    recommendations: list[ResponseRecommendation] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ReviewUpdateRequest(BaseModel):
    """Human-in-the-loop review update for a recommendation."""

    review_status: Literal["pending_human_review", "approved", "rejected"]
    reviewer_note: str | None = Field(default=None, max_length=500)
