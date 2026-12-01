"""FastAPI entrypoint and HTTP API routes for ResQOrbit."""

from __future__ import annotations

import re
import statistics
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import cv2
import httpx
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app import __version__
from app.config import Settings, get_settings
from app.schemas import MissionRecord, ReviewUpdateRequest
from app.services.agents import run_specialized_agents, verify_gemini_connectivity
from app.services.exports import mission_to_csv, mission_to_geojson
from app.services.inference import detector_service
from app.services.missions import (
    create_upload_mission,
    load_curated_missions,
    mission_store,
    sanitize_filename,
)

APP_DIR = Path(__file__).resolve().parent
WMS_NAME_RE = re.compile(r"<Name>\s*([^<]{1,120}?)\s*</Name>")
MAX_BHUVAN_BYTES = 65_536
UPLOAD_CHUNK_BYTES = 1024 * 1024


async def _read_upload_bounded(upload: UploadFile, max_bytes: int) -> bytes:
    """Stream an UploadFile in chunks and abort before buffering oversized payloads."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(UPLOAD_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            limit_label = (
                f"{max_bytes // (1024 * 1024)} MB"
                if max_bytes >= 1024 * 1024
                else f"{max_bytes} bytes"
            )
            raise HTTPException(
                status_code=413,
                detail=f"Upload exceeds maximum allowed size of {limit_label}.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize runtime directories and load curated real-world missions at startup."""
    settings = get_settings()
    settings.ensure_directories()
    app.state.settings = settings
    # Load curated missions deterministically without blocking startup on remote Gemini calls
    load_curated_missions(settings, run_agents=False)
    yield


def create_app() -> FastAPI:
    """Construct and configure the ResQOrbit FastAPI application."""
    settings = get_settings()
    settings.ensure_directories()

    application = FastAPI(
        title="ResQOrbit — Agentic AI Disaster Intelligence System",
        version=__version__,
        lifespan=lifespan,
    )
    application.state.settings = settings

    @application.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        return response

    templates = Jinja2Templates(directory=str(APP_DIR / "templates"))
    application.mount("/static", StaticFiles(directory=str(APP_DIR / "static")), name="static")
    application.mount(
        "/media/samples",
        StaticFiles(directory=str(settings.samples_dir)),
        name="media-samples",
    )
    application.mount(
        "/media/uploads",
        StaticFiles(directory=str(settings.uploads_dir)),
        name="media-uploads",
    )
    application.mount(
        "/media/outputs",
        StaticFiles(directory=str(settings.outputs_dir)),
        name="media-outputs",
    )

    @application.get("/", response_class=HTMLResponse)
    async def dashboard(request: Request) -> HTMLResponse:
        current_settings: Settings = request.app.state.settings
        missions = mission_store.list_missions()
        return templates.TemplateResponse(
            request,
            "index.html",
            {
                "version": __version__,
                "gemini_configured": current_settings.gemini_configured,
                "gemini_model": current_settings.gemini_model,
                "detector_available": current_settings.detector_model_path.exists(),
                "detector_name": current_settings.detector_model_path.name,
                "initial_missions": [m.model_dump(mode="json") for m in missions],
            },
        )

    @application.get("/api/health")
    async def health(request: Request) -> dict[str, Any]:
        current_settings: Settings = request.app.state.settings
        return {
            "status": "ok",
            "version": __version__,
            "detector_loaded": current_settings.detector_model_path.exists(),
            "detector_path": current_settings.detector_model_path.name,
            "gemini_configured": current_settings.gemini_configured,
            "gemini_model": current_settings.gemini_model,
            "missions_loaded": len(mission_store.list_missions()),
        }

    @application.get("/api/system/gemini-status")
    async def gemini_status(request: Request) -> dict[str, Any]:
        current_settings: Settings = request.app.state.settings
        return verify_gemini_connectivity(current_settings)

    @application.get("/api/system/bhuvan-status")
    async def bhuvan_status() -> dict[str, Any]:
        """Probe ISRO Bhuvan OGC WMS endpoint live without fabricating integration."""
        wms_url = (
            "https://bhuvan-vec1.nrsc.gov.in/bhuvan/ows"
            "?service=WMS&version=1.1.1&request=GetCapabilities"
        )
        try:
            chunks: list[bytes] = []
            read_total = 0
            with httpx.Client(timeout=8, follow_redirects=False) as client:
                with client.stream("GET", wms_url) as resp:
                    resp.raise_for_status()
                    for chunk in resp.iter_bytes(chunk_size=8192):
                        if not chunk:
                            continue
                        remaining = MAX_BHUVAN_BYTES - read_total
                        if remaining <= 0:
                            break
                        chunks.append(chunk[:remaining])
                        read_total += min(len(chunk), remaining)
                        if read_total >= MAX_BHUVAN_BYTES:
                            break

            body_text = b"".join(chunks).decode("utf-8", errors="ignore")
            if "WMT_MS_Capabilities" not in body_text and "WMS_Capabilities" not in body_text:
                return {
                    "reachable": False,
                    "endpoint": "https://bhuvan-vec1.nrsc.gov.in/bhuvan/ows",
                    "sample_layers": [],
                    "reason": "Response did not contain valid OGC WMS Capabilities XML.",
                }

            discovered: list[str] = []
            for raw_name in WMS_NAME_RE.findall(body_text):
                name = raw_name.strip()
                if name and name != "OGC:WMS" and name not in discovered:
                    discovered.append(name)
                    if len(discovered) >= 15:
                        break

            return {
                "reachable": True,
                "endpoint": "https://bhuvan-vec1.nrsc.gov.in/bhuvan/ows",
                "sample_layers": discovered,
                "note": f"ISRO Bhuvan WMS Capabilities verified ({len(discovered)} sample layer name(s) parsed).",
            }
        except Exception as exc:
            return {
                "reachable": False,
                "endpoint": "https://bhuvan-vec1.nrsc.gov.in/bhuvan/ows",
                "sample_layers": [],
                "reason": f"ISRO Bhuvan WMS probe failed or timed out: {exc}",
            }

    @application.get("/api/missions", response_model=list[MissionRecord])
    async def list_missions() -> list[MissionRecord]:
        return mission_store.list_missions()

    @application.get("/api/missions/{mission_id}", response_model=MissionRecord)
    async def get_mission(mission_id: str) -> MissionRecord:
        mission = mission_store.get(mission_id)
        if mission is None:
            raise HTTPException(status_code=404, detail=f"Mission '{mission_id}' not found.")
        return mission

    @application.post("/api/missions/upload", response_model=MissionRecord)
    async def upload_mission(
        request: Request,
        primary_file: Annotated[UploadFile, File()],
        name: str = Form(default="Field Upload Mission"),
        pre_file: Annotated[UploadFile | None, File()] = None,
        post_file: Annotated[UploadFile | None, File()] = None,
        latitude: float | None = Form(default=None),
        longitude: float | None = Form(default=None),
        altitude_m: float | None = Form(default=None),
        heading_deg: float | None = Form(default=None),
        fov_horizontal_deg: float | None = Form(default=None),
        gsd_m_per_px: float | None = Form(default=None),
        gnss_constellation: str | None = Form(default=None),
        navic_hdop: float | None = Form(default=None),
        run_agents: bool = Form(default=True),
    ) -> MissionRecord:
        current_settings: Settings = request.app.state.settings
        primary_bytes = await _read_upload_bounded(primary_file, current_settings.max_upload_bytes)
        pre_bytes = (
            await _read_upload_bounded(pre_file, current_settings.max_upload_bytes)
            if pre_file and pre_file.filename
            else None
        )
        post_bytes = (
            await _read_upload_bounded(post_file, current_settings.max_upload_bytes)
            if post_file and post_file.filename
            else None
        )

        override: dict[str, Any] = {}
        if any(
            val is not None
            for val in (
                latitude,
                longitude,
                altitude_m,
                heading_deg,
                fov_horizontal_deg,
                gsd_m_per_px,
                gnss_constellation,
                navic_hdop,
            )
        ):
            override = {
                "latitude": latitude,
                "longitude": longitude,
                "altitude_m": altitude_m,
                "heading_deg": heading_deg,
                "fov_horizontal_deg": fov_horizontal_deg,
                "gsd_m_per_px": gsd_m_per_px,
                "gnss_constellation": gnss_constellation,
                "navic_hdop": navic_hdop,
                "metadata_source": "user_supplied_form",
            }

        try:
            return create_upload_mission(
                name=name,
                primary_filename=primary_file.filename or "upload.jpg",
                primary_bytes=primary_bytes,
                settings=current_settings,
                pre_filename=pre_file.filename if pre_file else None,
                pre_bytes=pre_bytes,
                post_filename=post_file.filename if post_file else None,
                post_bytes=post_bytes,
                override_metadata=override or None,
                run_agents=run_agents,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @application.post("/api/missions/{mission_id}/agents/run", response_model=MissionRecord)
    async def trigger_agents(request: Request, mission_id: str) -> MissionRecord:
        current_settings: Settings = request.app.state.settings
        mission = mission_store.get(mission_id)
        if mission is None:
            raise HTTPException(status_code=404, detail=f"Mission '{mission_id}' not found.")

        visual_path: Path | None = None
        if mission.annotated_media_url and mission.annotated_media_url.startswith("/media/outputs/"):
            rel = mission.annotated_media_url.removeprefix("/media/outputs/")
            candidate = current_settings.outputs_dir / rel
            if candidate.exists():
                visual_path = candidate

        outputs, recs = run_specialized_agents(
            mission=mission,
            settings=current_settings,
            visual_evidence_path=visual_path,
        )
        mission.agent_outputs = outputs
        mission.recommendations = recs
        return mission_store.save(mission)

    @application.patch("/api/missions/{mission_id}/recommendations/{rec_id}/review")
    async def update_review(
        mission_id: str,
        rec_id: str,
        payload: ReviewUpdateRequest,
    ) -> dict[str, Any]:
        updated = mission_store.update_recommendation_review(
            mission_id=mission_id,
            rec_id=rec_id,
            review_status=payload.review_status,
            reviewer_note=payload.reviewer_note,
        )
        if updated is None:
            raise HTTPException(
                status_code=404,
                detail=f"Recommendation '{rec_id}' in mission '{mission_id}' not found.",
            )
        return updated.model_dump(mode="json")

    @application.get("/api/missions/{mission_id}/export.csv")
    async def export_csv(mission_id: str) -> Response:
        mission = mission_store.get(mission_id)
        if mission is None:
            raise HTTPException(status_code=404, detail=f"Mission '{mission_id}' not found.")
        csv_body = mission_to_csv(mission)
        safe_id = sanitize_filename(mission.mission_id)
        return Response(
            content=csv_body,
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="{safe_id}_detections.csv"'
            },
        )

    @application.get("/api/missions/{mission_id}/export.geojson")
    async def export_geojson(mission_id: str) -> Response:
        mission = mission_store.get(mission_id)
        if mission is None:
            raise HTTPException(status_code=404, detail=f"Mission '{mission_id}' not found.")
        geojson_body = mission_to_geojson(mission)
        safe_id = sanitize_filename(mission.mission_id)
        return Response(
            content=geojson_body,
            media_type="application/geo+json; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="{safe_id}_geodata.geojson"'
            },
        )

    @application.post("/api/benchmark")
    async def run_cpu_benchmark(request: Request, runs: int = 5) -> JSONResponse:
        current_settings: Settings = request.app.state.settings
        if not current_settings.detector_model_path.exists():
            raise HTTPException(
                status_code=503,
                detail="ONNX detector model not found; cannot run CPU benchmark.",
            )
        runs = max(1, min(20, runs))
        sample_candidates = list(current_settings.samples_dir.glob("**/*.jpg")) + list(
            current_settings.samples_dir.glob("**/*.png")
        )
        if not sample_candidates:
            raise HTTPException(
                status_code=404,
                detail="No real sample image available in data/samples to benchmark.",
            )
        target_img = sample_candidates[0]
        probe = cv2.imread(str(target_img), cv2.IMREAD_COLOR)
        if probe is None:
            raise HTTPException(status_code=500, detail="Sample image could not be decoded.")

        out_tmp = current_settings.outputs_dir / "_benchmark_tmp.jpg"
        latencies_ms: list[float] = []
        inf_only_ms: list[float] = []
        last_metrics = None
        for _ in range(runs):
            t0 = time.perf_counter()
            _, m, _, _ = detector_service.run_image_inference(
                image_path=target_img,
                output_path=out_tmp,
                model_path=current_settings.detector_model_path,
            )
            wall_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(round(wall_ms, 2))
            inf_only_ms.append(m.inference_ms)
            last_metrics = m

        if out_tmp.exists():
            out_tmp.unlink()

        mean_inf = statistics.mean(inf_only_ms)
        return JSONResponse(
            {
                "sample_image": target_img.name,
                "model_name": current_settings.detector_model_path.name,
                "provider": last_metrics.provider if last_metrics else "CPUExecutionProvider",
                "runs": runs,
                "inference_ms_min": round(min(inf_only_ms), 2),
                "inference_ms_mean": round(mean_inf, 2),
                "inference_ms_max": round(max(inf_only_ms), 2),
                "end_to_end_ms_mean": round(statistics.mean(latencies_ms), 2),
                "fps_inference_only": round(1000.0 / mean_inf, 2) if mean_inf > 0 else 0.0,
            }
        )

    return application


app = create_app()
