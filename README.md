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

- **Object Detection:** ONNX-based inference for identifying supported object classes, including people and vehicles.
- **Geospatial Processing:** Camera metadata extraction, coordinate handling, georeferencing and UTM projection support.
- **Before-and-After Analysis:** OpenCV and NumPy-based comparison of pre-disaster and post-disaster imagery.
- **Flood Change Estimation:** RGB-based water-change proxy for identifying potential changes in water-covered areas.
- **Spatial Impact Assessment:** Grid-based summaries of detected changes and affected regions.
- **AI Intelligence Agents:** Gemini-powered specialized agents for interpreting available mission telemetry.
- **Interactive Dashboard:** Map-based visualization and mission information.
- **Data Export:** CSV and GeoJSON exports for structured results.
- **Operational Transparency:** Explicit unavailable states when required metadata or imagery is missing, rather than fabricating coordinates or measurements.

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
| Pytest | 14 passed |
| Ruff | All checks passed |
| Bandit | No medium or high severity issues identified in the latest run |
| Pip dependency check | No broken requirements |

These results describe the development environment and should not be interpreted as a guarantee of production accuracy.

## 9. Security Considerations

- API credentials are configured through environment variables.
- `.env` is excluded from Git tracking.
- Input files are processed through backend validation.
- Missing geospatial metadata is reported explicitly.
- Security analysis is performed using Bandit.
- External service failures are handled without inventing successful results.

## 10. Data Sources and Attribution

The project includes sample disaster-related imagery in `data/samples/`.

Refer to `data/samples/manifest.json` for the associated dataset attribution and licensing information.

External geospatial services, including ISRO Bhuvan, are treated as external dependencies. Their availability is not guaranteed.

## 11. Limitations

- Detection quality depends on the imagery and the capabilities of the configured ONNX model.
- RGB-based water estimation is a proxy and is not equivalent to scientifically calibrated satellite water indices.
- Before-and-after analysis requires suitable image pairs.
- Accurate georeferencing depends on valid image metadata or supplied coordinates.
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