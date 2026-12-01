"""Specialized Gemini AI disaster intelligence agents using google-genai SDK."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from app.config import Settings
from app.schemas import AgentOutput, MissionRecord, ResponseRecommendation


class _AgentStructuredResponse(BaseModel):
    summary: str
    findings: list[str] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)
    recommended_actions: list[str] = Field(default_factory=list)


class _PlannerItem(BaseModel):
    priority: str
    title: str
    rationale: str
    evidence_ids: list[str]
    detection_id_for_coords: str | None = None


class _PlannerStructuredResponse(BaseModel):
    summary: str
    findings: list[str] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)
    recommendations: list[_PlannerItem] = Field(default_factory=list)


AGENT_DEFINITIONS: list[tuple[str, str, str]] = [
    (
        "Image Interpretation Agent",
        "Visual & Sensor Analyst",
        "Analyze the imagery context, visibility, obstructions, and verified ONNX detections. "
        "Cite only real detection IDs (e.g. D001) present in the telemetry.",
    ),
    (
        "Damage Assessment Agent",
        "Change & Flood Analyst",
        "Analyze before/after structural change, SSIM drop, severe change percentage, and water "
        "expansion grid cells. If before/after comparison is unavailable, explicitly state that.",
    ),
    (
        "Spatial Reasoning Agent",
        "Geospatial & Access Analyst",
        "Analyze verified WGS84/UTM coordinates, camera metadata completeness, GSD uncertainty, "
        "and spatial clustering of detections. Never invent coordinates.",
    ),
    (
        "Prioritization Agent",
        "Triage & Severity Lead",
        "Rank affected areas and detection clusters by emergency urgency based strictly on "
        "evidence IDs (detection IDs or grid cell IDs) and observed counts.",
    ),
]


def _build_mission_context(mission: MissionRecord) -> tuple[str, set[str]]:
    """Build compact factual JSON telemetry for Gemini agents and collect valid evidence IDs."""
    valid_ids: set[str] = set()
    det_summary: list[dict[str, Any]] = []
    for det in mission.detections[:40]:
        valid_ids.add(det.detection_id)
        det_summary.append(
            {
                "id": det.detection_id,
                "label": det.label,
                "category": det.category,
                "confidence": det.confidence,
                "lat": det.latitude,
                "lon": det.longitude,
            }
        )

    damage_cells: list[dict[str, Any]] = []
    for cell in mission.damage_metrics.affected_cells:
        valid_ids.add(str(cell["cell_id"]))
        if cell.get("severity") in ("high", "moderate") or cell.get("changed_pct", 0) >= 10:
            damage_cells.append(cell)

    context = {
        "mission_id": mission.mission_id,
        "mission_name": mission.name,
        "dataset_attribution": mission.dataset_attribution,
        "camera_metadata": mission.camera_metadata.model_dump(),
        "detection_counts": mission.detection_counts,
        "total_detections": len(mission.detections),
        "sample_detections": det_summary,
        "damage_metrics": {
            "status": mission.damage_metrics.status,
            "reason": mission.damage_metrics.reason,
            "changed_area_pct": mission.damage_metrics.changed_area_pct,
            "severe_change_pct": mission.damage_metrics.severe_change_pct,
            "water_expansion_pct": mission.damage_metrics.water_expansion_pct,
            "notable_cells": damage_cells[:12],
        },
        "accuracy_evaluation": mission.accuracy_evaluation.model_dump(),
        "warnings": mission.warnings,
    }
    return json.dumps(context, indent=2), valid_ids


def verify_gemini_connectivity(settings: Settings) -> dict[str, Any]:
    """Verify live Gemini API connectivity and list available generateContent models."""
    if not settings.gemini_configured:
        return {
            "connected": False,
            "reason": "GEMINI_API_KEY is not configured in environment.",
            "configured_model": settings.gemini_model,
            "available_models": [],
        }

    try:
        client = genai.Client(api_key=settings.gemini_api_key)
        models: list[str] = []
        for model in client.models.list():
            name = getattr(model, "name", "")
            actions = getattr(model, "supported_actions", []) or []
            if "gemini" in name.lower() and (not actions or "generateContent" in actions):
                models.append(name.removeprefix("models/"))
        return {
            "connected": True,
            "configured_model": settings.gemini_model,
            "available_models": models[:20],
        }
    except Exception as exc:
        return {
            "connected": False,
            "reason": f"Gemini API verification failed: {exc}",
            "configured_model": settings.gemini_model,
            "available_models": [],
        }


def _is_transient_api_error(exc: Exception) -> bool:
    """Return True for transient Gemini API capacity/rate-limit errors (503/429)."""
    msg = str(exc).upper()
    return "503" in msg or "UNAVAILABLE" in msg or "429" in msg or "RESOURCE_EXHAUSTED" in msg


def _generate_with_retry(
    client: genai.Client,
    model: str,
    contents: Any,
    config: types.GenerateContentConfig,
    max_attempts: int = 3,
) -> Any:
    """Call Gemini generate_content with short backoff on transient 503/429 spikes."""
    for attempt in range(max_attempts):
        try:
            return client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
        except Exception as exc:
            if attempt + 1 >= max_attempts or not _is_transient_api_error(exc):
                raise
            time.sleep(1.0 * (attempt + 1))


def run_specialized_agents(
    mission: MissionRecord,
    settings: Settings,
    visual_evidence_path: Path | None = None,
) -> tuple[list[AgentOutput], list[ResponseRecommendation]]:
    """Run all 5 specialized Gemini agents and validate evidence-grounded outputs."""
    if not settings.gemini_configured:
        unavailable_msg = (
            "Gemini API key not configured (GEMINI_API_KEY missing). "
            "AI agent reasoning is unavailable; deterministic CV, damage, and geospatial metrics remain active."
        )
        outputs = [
            AgentOutput(
                agent_name=name,
                role=role,
                status="unavailable",
                summary=unavailable_msg,
                error_detail="GEMINI_API_KEY not set",
            )
            for name, role, _ in AGENT_DEFINITIONS
        ]
        outputs.append(
            AgentOutput(
                agent_name="Response Planning Agent",
                role="Decision Support Coordinator",
                status="unavailable",
                summary=unavailable_msg,
                error_detail="GEMINI_API_KEY not set",
            )
        )
        return outputs, []

    context_json, valid_ids = _build_mission_context(mission)
    client = genai.Client(api_key=settings.gemini_api_key)

    image_part: types.Part | None = None
    if visual_evidence_path and visual_evidence_path.exists():
        suffix = visual_evidence_path.suffix.lower()
        mime_map = {".png": "image/png", ".webp": "image/webp"}
        mime = mime_map.get(suffix, "image/jpeg")
        image_part = types.Part.from_bytes(
            data=visual_evidence_path.read_bytes(),
            mime_type=mime,
        )

    agent_outputs: list[AgentOutput] = []
    prior_summaries: list[str] = []

    for name, role, instruction in AGENT_DEFINITIONS:
        prompt = (
            f"You are the {name} ({role}) in ResQOrbit.\n"
            f"Instructions: {instruction}\n"
            "STRICT GROUNDING RULES:\n"
            "- Only cite evidence_refs that appear in the telemetry IDs below.\n"
            "- Never invent coordinates, counts, or unseen damage.\n"
            "- Explicitly mention missing metadata or unavailable before/after data when applicable.\n\n"
            f"MISSION TELEMETRY:\n{context_json}"
        )
        contents: list[Any] = [prompt]
        if image_part is not None and name in ("Image Interpretation Agent", "Damage Assessment Agent"):
            contents.append(image_part)

        t0 = time.perf_counter()
        try:
            response = _generate_with_retry(
                client=client,
                model=settings.gemini_model,
                contents=contents,
                config=types.GenerateContentConfig(
                    temperature=0.2,
                    response_mime_type="application/json",
                    response_schema=_AgentStructuredResponse,
                ),
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            parsed = _AgentStructuredResponse.model_validate_json(response.text or "{}")
            verified_refs = [ref for ref in parsed.evidence_refs if ref in valid_ids]
            agent_outputs.append(
                AgentOutput(
                    agent_name=name,
                    role=role,
                    status="completed",
                    model_used=settings.gemini_model,
                    latency_ms=elapsed_ms,
                    summary=parsed.summary,
                    findings=parsed.findings,
                    evidence_refs=verified_refs,
                    recommended_actions=parsed.recommended_actions,
                    requires_human_review=True,
                )
            )
            prior_summaries.append(f"{name}: {parsed.summary}")
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            agent_outputs.append(
                AgentOutput(
                    agent_name=name,
                    role=role,
                    status="error",
                    model_used=settings.gemini_model,
                    latency_ms=elapsed_ms,
                    summary="Agent execution failed; see error details.",
                    error_detail=str(exc),
                )
            )

    # 5th Agent: Response Planning Agent synthesizes prior agents into reviewable recommendations
    coord_lookup = {
        d.detection_id: (d.latitude, d.longitude)
        for d in mission.detections
        if d.latitude is not None and d.longitude is not None
    }
    planner_prompt = (
        "You are the Response Planning Agent (Decision Support Coordinator) in ResQOrbit.\n"
        "Synthesize the specialized agent analyses and telemetry into concrete, evidence-grounded "
        "emergency response recommendations requiring human review.\n"
        "Allowed priorities: CRITICAL, HIGH, MEDIUM, LOW, INFO.\n"
        "Cite only real evidence IDs from telemetry.\n\n"
        "PRIOR AGENT SUMMARIES:\n" + "\n".join(prior_summaries) + f"\n\nTELEMETRY:\n{context_json}"
    )

    recommendations: list[ResponseRecommendation] = []
    t0 = time.perf_counter()
    try:
        response = _generate_with_retry(
            client=client,
            model=settings.gemini_model,
            contents=planner_prompt,
            config=types.GenerateContentConfig(
                temperature=0.2,
                response_mime_type="application/json",
                response_schema=_PlannerStructuredResponse,
            ),
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        parsed = _PlannerStructuredResponse.model_validate_json(response.text or "{}")
        verified_refs = [ref for ref in parsed.evidence_refs if ref in valid_ids]
        agent_outputs.append(
            AgentOutput(
                agent_name="Response Planning Agent",
                role="Decision Support Coordinator",
                status="completed",
                model_used=settings.gemini_model,
                latency_ms=elapsed_ms,
                summary=parsed.summary,
                findings=parsed.findings,
                evidence_refs=verified_refs,
                recommended_actions=[item.title for item in parsed.recommendations],
                requires_human_review=True,
            )
        )
        allowed_priorities = {"CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO"}
        for idx, item in enumerate(parsed.recommendations, start=1):
            prio = item.priority.upper()
            if prio not in allowed_priorities:
                prio = "INFO"
            item_refs = [ref for ref in item.evidence_ids if ref in valid_ids]
            coords = (
                coord_lookup.get(item.detection_id_for_coords)
                if item.detection_id_for_coords
                else None
            )
            recommendations.append(
                ResponseRecommendation(
                    recommendation_id=f"REC-{idx:02d}",
                    priority=prio,  # type: ignore[arg-type]
                    title=item.title,
                    rationale=item.rationale,
                    evidence_ids=item_refs,
                    coordinates=coords,
                    requires_human_review=True,
                    review_status="pending_human_review",
                )
            )
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        agent_outputs.append(
            AgentOutput(
                agent_name="Response Planning Agent",
                role="Decision Support Coordinator",
                status="error",
                model_used=settings.gemini_model,
                latency_ms=elapsed_ms,
                summary="Response Planning Agent failed; see error details.",
                error_detail=str(exc),
            )
        )

    return agent_outputs, recommendations
