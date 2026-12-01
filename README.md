# ResQOrbit
### Agentic AI Disaster Intelligence and Geospatial Response Platform

**Live Demo:** https://resqorbit.onrender.com  
**GitHub:** https://github.com/Reeha270/promptwars-project

---

## 1. Overview

ResQOrbit is an AI-powered disaster intelligence platform designed to support disaster assessment and emergency response planning.

It combines computer vision, geospatial processing, before-and-after image analysis, and specialized AI agents to transform aerial imagery and disaster-related information into structured operational insights.

The platform focuses on supporting faster interpretation of disaster-affected areas, identifying visible objects, assessing spatial changes, and organizing information for response planning.

## 2. Problem Statement

Disaster response teams need timely and interpretable information about affected areas.

Conventional assessment can involve reviewing large volumes of imagery and fragmented information manually. This can make it difficult to identify affected locations, understand visible changes, and organize findings efficiently.

ResQOrbit addresses this challenge through an integrated computer vision and geospatial intelligence workflow.

## 3. Key Features

- **Object Detection:** ONNX Runtime CPU inference (`CPUExecutionProvider`) supporting UAV-view people and vehicle classes, with annotated image and video outputs.
- **Geospatial Processing & NavIC Metadata Support:** EXIF GPS extraction, sidecar/operator override ingestion, explicit **NavIC-derived telemetry fields** (`gnss_constellation`, `positioning_datum`, `navic_hdop`, `navic_satellites_used`) when provided in metadata, and WGS84/dynamic UTM projection via PyProj.
- **Before-and-After Analysis:** OpenCV and NumPy-based structural similarity (`SSIM`-like) and intensity change comparison of pre-disaster and post-disaster imagery.
- **Flood Change Estimation:** RGB-based water-change proxy for identifying potential changes in water-covered areas.
- **Spatial Impact Assessment:** 4×4 grid-based summaries of detected changes and affected regions.
- **AI Intelligence Agents & Human-in-the-Loop Gate:** Five specialized Gemini agents (`Image Interpretation`, `Damage Assessment`, `Spatial Reasoning`, `Prioritization`, `Response Planning`) grounded strictly in mission telemetry IDs, paired with an operator review workflow (`pending_human_review`, `approved`, `rejected`, and persisted `reviewer_note`).
- **Interactive Dashboard & Chennai Demonstration Scope:** Responsive dark-navy Leaflet/OpenStreetMap dashboard localized to **Chennai urban flooding** archival demonstration missions (`data/samples/manifest.json`), plus custom upload ingestion.
- **Data Export:** Formula-sanitized CSV and RFC 7946 GeoJSON exports for structured results.
- **Operational Transparency:** Explicit unavailable/partial states when required metadata, ground truth, or imagery is missing, rather than fabricating coordinates, detections, or accuracy claims.

### Implemented vs. External / Unverified Capabilities

| Capability | Status in ResQOrbit | Notes |
|---|---|---|
| ONNX CPU object detection & video/image annotation | **Implemented** | Runs locally via `onnxruntime`; building footprints are not detected by the VisDrone traffic model and are disclosed via mission warnings. |
| Before/after structural & RGB water-proxy analysis | **Implemented** | Requires suitable pre/post image pairs uploaded by the operator or in a mission manifest. |
| NavIC telemetry schema & UI fields | **Implemented (Metadata Ingestion)** | Stores and displays NavIC constellation/HDOP/satellite counts when genuinely supplied in sidecar JSON or upload forms; **does not claim live NavIC receiver hardware lock or verified NavIC positioning accuracy**. |
| Human-in-the-loop recommendation review | **Implemented** | Operator status (`approved`/`rejected`/`pending_human_review`) and `reviewer_note` persist in the mission store. |
| ISRO Bhuvan OGC WMS probe (`/api/system/bhuvan-status`) | **External Dependency Probe** | Queries `bhuvan-vec1.nrsc.gov.in` `GetCapabilities` live and reports reachability/parsed layer names; does **not** claim guaranteed live ISRO data feeds or institutional DMSP integration. |
| 10-meter spatial accuracy target | **Unverified unless Ground Truth Provided** | Computed only when independent ground-truth GPS checkpoints exist; defaults to `ten_meter_target_verified: false`. |

## 4. System Architecture

The application follows a modular architecture.

```text
User
 |
 v
Web Dashboard
 |
 v
FastAPI Backend
 |
 +---- Image / Video Ingestion
 |
 +---- ONNX Object Detection
 |
 +---- Geospatial Processing
 |
 +---- Before / After Analysis
 |
 +---- Specialized Gemini Agents
 |
 v
Mission Evaluation
 |
 +---- Interactive Map
 +---- Impact Summaries
 +---- CSV / GeoJSON Exports
```

### Processing Workflow

1. The user selects or uploads disaster-related imagery.
2. The backend validates the uploaded input.
3. Image processing and object detection are performed.
4. Available metadata is extracted for geospatial processing.
5. Where suitable pre-disaster and post-disaster imagery exists, change analysis is performed.
6. Mission telemetry is passed to specialized AI agents when Gemini is configured.
7. Results are organized into mission summaries and visualizations.
8. Structured outputs can be exported.

## 5. Technology Stack

| Component | Technology |
|---|---|
| Backend | Python, FastAPI |
| Computer Vision | OpenCV |
| Numerical Processing | NumPy |
| AI Inference | ONNX Runtime |
| AI Intelligence | Google Gemini API |
| Geospatial Processing | PyProj |
| Frontend | HTML, CSS, JavaScript |
| Mapping | Leaflet, OpenStreetMap |
| Testing | Pytest |
| Code Quality | Ruff |
| Security Analysis | Bandit |
| Deployment | Docker, Render |
| Version Control | Git, GitHub |

## 6. Project Structure

```text
promptwars-project/
|
+-- app/
|   +-- main.py
|   +-- config.py
|   +-- schemas.py
|   +-- services/
|   |   +-- agents.py
|   |   +-- damage.py
|   |   +-- evaluation.py
|   |   +-- exports.py
|   |   +-- georef.py
|   |   +-- inference.py
|   |   +-- missions.py
|   +-- static/
|   +-- templates/
|
+-- data/
|   +-- models/
|   +-- samples/
|
+-- scripts/
+-- tests/
+-- Dockerfile
+-- render.yaml
+-- requirements.txt
+-- pyproject.toml
+-- .env.example
+-- .gitignore
+-- README.md
```

## 7. Installation and Setup

### Requirements

- Python 3.14.3 (tested development environment)
- Git
- Internet connectivity for dependency installation and external services

### Clone the repository

```bash
git clone https://github.com/Reeha270/promptwars-project.git
cd promptwars-project
```

### Create a virtual environment

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Configure environment variables

Create a `.env` file using `.env.example` as a reference.

```env
GEMINI_API_KEY=your_api_key_here
```

Keep actual API keys private. Never commit `.env` to GitHub.

### Start the application

```bash
uvicorn app.main:app --reload
```

Open:

```text
http://127.0.0.1:8000
```

## 8. Testing and Quality Assurance

The project includes automated tests covering API behaviour, damage evaluation, exports, geospatial processing and metadata handling.

Verified development results:

| Check | Result |
|---|---|
| Pytest | 25 passed |
| Ruff | All checks passed |
| Bandit (`bandit -r app`) | 0 issues identified (0 Low, 0 Medium, 0 High) |
| Pip dependency check | No broken requirements |

These results describe the development environment and should not be interpreted as a guarantee of production accuracy.

## 9. Security Considerations

- API credentials are configured through environment variables.
- `.env` is excluded from Git tracking.
- Multipart file uploads are streamed in bounded chunks with size-limit enforcement (`413` on overflow) and cleanup of orphaned invalid uploads.
- HTTP security headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`) are applied across responses.
- CSV exports neutralize formula-injection characters (including leading whitespace), and export headers sanitize filenames.
- Missing geospatial metadata is reported explicitly.
- Security analysis is performed using Bandit.
- External service failures are handled without inventing successful results.

## 10. Data Sources and Attribution

The primary demonstration is localized to **Chennai urban flooding** using archival aerial documentation in `data/samples/` (`chennai-flood-aerial-2015`, `chennai-rain-aerial-dec2015`).

Refer to `data/samples/manifest.json` for exact dataset attribution and licensing information (`CC BY-SA 4.0` and `GODL-India`).

External geospatial services, including ISRO Bhuvan (`bhuvan-vec1.nrsc.gov.in`), are treated as external dependencies probed on demand. Their availability and live raster feeds are not guaranteed.

## 11. Limitations

- Detection quality depends on the imagery and the capabilities of the configured ONNX model (`yolo26s_visdrone_640.onnx` covers VisDrone pedestrian/vehicle classes, not building footprints).
- RGB-based water estimation is a proxy and is not equivalent to scientifically calibrated satellite water indices.
- Before-and-after analysis requires suitable image pairs.
- Accurate georeferencing depends on valid EXIF, NavIC/GNSS sidecar metadata, or operator-supplied coordinates; archival demo images lacking EXIF GPS report `georeference_status: "unavailable"`.
- NavIC positioning accuracy and the 10-meter spatial target are not claimed without independent ground-truth GPS checkpoints.
- Gemini-powered features require a valid API key and network connectivity.
- External mapping and geospatial services may be unavailable.
- The platform is a decision-support prototype, not a replacement for official disaster-response assessments.

## 12. Future Improvements

- Stronger validation using independently labelled disaster datasets.
- Improved satellite and UAV imagery alignment.
- Integration with additional verified Indian geospatial data sources.
- More robust flood extent assessment using appropriate multispectral imagery.
- Expanded accessibility and multilingual support.
- Field validation with disaster-response stakeholders.

## 13. Deployment

ResQOrbit is deployed using Docker on Render.

**Production URL:** https://resqorbit.onrender.com

---

**ResQOrbit | Turning disaster imagery into actionable intelligence.**