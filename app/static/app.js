/* ResQOrbit Interactive Dashboard Controller */
(() => {
  "use strict";

  const initialEl = document.getElementById("initial-missions-data");
  let missions = initialEl ? JSON.parse(initialEl.textContent || "[]") : [];
  let activeMission = missions[0] || null;
  let activeMediaMode = "annotated";
  let activeDamageMode = "compare";
  let map = null;
  let osmLayer = null;
  let topoLayer = null;
  let markerGroup = null;
  const markerById = new Map();

  const el = {
    missionSelect: document.getElementById("mission-select"),
    liveBanner: document.getElementById("live-banner"),
    pillGemini: document.getElementById("pill-gemini"),
    btnVerifyGemini: document.getElementById("btn-verify-gemini"),
    btnCheckBhuvan: document.getElementById("btn-check-bhuvan"),
    btnRunBenchmark: document.getElementById("btn-run-benchmark"),
    btnRunAgents: document.getElementById("btn-run-agents"),
    btnExportCsv: document.getElementById("btn-export-csv"),
    btnExportGeojson: document.getElementById("btn-export-geojson"),
    categoryFilter: document.getElementById("category-filter"),
    kpiTotal: document.getElementById("kpi-total-detections"),
    kpiBreakdown: document.getElementById("kpi-category-breakdown"),
    kpiGeorefStatus: document.getElementById("kpi-georef-status"),
    kpiGeorefMeta: document.getElementById("kpi-georef-meta"),
    kpiDamagePct: document.getElementById("kpi-damage-pct"),
    kpiDamageMeta: document.getElementById("kpi-damage-meta"),
    kpiLatency: document.getElementById("kpi-latency"),
    kpiFps: document.getElementById("kpi-fps"),
    warningsPanel: document.getElementById("warnings-panel"),
    warningsList: document.getElementById("warnings-list"),
    missionAttribution: document.getElementById("mission-attribution"),
    mediaImage: document.getElementById("media-image"),
    mediaVideo: document.getElementById("media-video"),
    mediaEmpty: document.getElementById("media-empty"),
    viewAnnotated: document.getElementById("view-annotated"),
    viewOriginal: document.getElementById("view-original"),
    viewVideo: document.getElementById("view-video"),
    cameraMetaStrip: document.getElementById("camera-meta-strip"),
    mapNotice: document.getElementById("map-notice"),
    layerOsm: document.getElementById("layer-osm"),
    layerTopo: document.getElementById("layer-topo"),
    damageAvailable: document.getElementById("damage-available-view"),
    damageUnavailable: document.getElementById("damage-unavailable-msg"),
    damageCompareWrap: document.getElementById("damage-compare-wrap"),
    damageOverlayWrap: document.getElementById("damage-overlay-wrap"),
    dmgModeCompare: document.getElementById("dmg-mode-compare"),
    dmgModeOverlay: document.getElementById("dmg-mode-overlay"),
    dmgPreImg: document.getElementById("dmg-pre-img"),
    dmgPostImg: document.getElementById("dmg-post-img"),
    dmgOverlayImg: document.getElementById("dmg-overlay-img"),
    damageStatsRow: document.getElementById("damage-stats-row"),
    damageCellsBody: document.getElementById("damage-cells-body"),
    agentsGrid: document.getElementById("agents-grid"),
    recommendationsList: document.getElementById("recommendations-list"),
    detectionsBody: document.getElementById("detections-body"),
    accuracyPanel: document.getElementById("accuracy-panel"),
    performancePanel: document.getElementById("performance-panel"),
    benchmarkPanel: document.getElementById("benchmark-panel"),
    uploadForm: document.getElementById("upload-form"),
    btnUploadSubmit: document.getElementById("btn-upload-submit"),
  };

  function announce(msg) {
    if (el.liveBanner) {
      el.liveBanner.textContent = msg;
    }
  }

  function setButtonBusy(button, busy) {
    if (!button) return;
    button.disabled = busy;
    button.setAttribute("aria-busy", String(busy));
  }

  function focusDetectionMarker(detId) {
    const marker = markerById.get(detId);
    if (marker && map) {
      map.setView(marker.getLatLng(), Math.max(map.getZoom(), 18));
      marker.openPopup();
      announce(`Focused map marker for detection ${detId}.`);
    }
  }

  function escapeHtml(value) {
    return String(value ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function initMap() {
    if (typeof window.L === "undefined") {
      el.mapNotice.textContent =
        "Leaflet library unavailable offline; coordinate telemetry remains accessible in the table and GeoJSON export.";
      return;
    }
    // Default initial view over Chennai, India when no coordinates are plotted yet
    map = L.map("map-container", { zoomControl: true }).setView([13.0827, 80.2707], 11);
    osmLayer = L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 20,
      attribution: "&copy; OpenStreetMap contributors",
    });
    topoLayer = L.tileLayer("https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png", {
      maxZoom: 17,
      attribution: "&copy; OpenTopoMap (CC-BY-SA)",
    });
    osmLayer.addTo(map);
    markerGroup = L.layerGroup().addTo(map);
  }

  function populateMissionSelector() {
    el.missionSelect.innerHTML = "";
    if (!missions.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No missions loaded";
      el.missionSelect.appendChild(opt);
      return;
    }
    for (const m of missions) {
      const opt = document.createElement("option");
      opt.value = m.mission_id;
      opt.textContent = `${m.name} (${m.mission_id})`;
      if (activeMission && m.mission_id === activeMission.mission_id) {
        opt.selected = true;
      }
      el.missionSelect.appendChild(opt);
    }
  }

  function renderKpis(m) {
    const counts = m.detection_counts || {};
    const total = (m.detections || []).length;
    el.kpiTotal.textContent = String(total);
    el.kpiBreakdown.textContent = `People: ${counts.person || 0} · Vehicles: ${counts.vehicle || 0} · Buildings: ${counts.building || 0}`;

    const cm = m.camera_metadata || {};
    const statusLabel = (cm.georeference_status || "unavailable").toUpperCase();
    el.kpiGeorefStatus.textContent = statusLabel;
    el.kpiGeorefMeta.textContent = `Source: ${cm.metadata_source || "unavailable"}`;

    const dm = m.damage_metrics || {};
    if (dm.status === "computed") {
      el.kpiDamagePct.textContent = `${dm.changed_area_pct}%`;
      el.kpiDamageMeta.textContent = `Severe: ${dm.severe_change_pct}% · Water proxy: +${dm.water_expansion_pct}%`;
    } else {
      el.kpiDamagePct.textContent = "N/A";
      el.kpiDamageMeta.textContent = dm.reason || "No pre/post pair";
    }

    const im = m.inference_metrics;
    if (im) {
      el.kpiLatency.textContent = `${im.total_ms} ms`;
      el.kpiFps.textContent = `${im.fps_equivalent} FPS equiv · ${im.provider}`;
    } else {
      el.kpiLatency.textContent = "—";
      el.kpiFps.textContent = "Inference metrics unavailable";
    }
  }

  function renderWarnings(m) {
    const warnings = m.warnings || [];
    if (!warnings.length) {
      el.warningsPanel.classList.add("hidden");
      el.warningsList.innerHTML = "";
      return;
    }
    el.warningsPanel.classList.remove("hidden");
    el.warningsList.innerHTML = warnings.map((w) => `<li>${escapeHtml(w)}</li>`).join("");
  }

  function renderMedia(m) {
    el.missionAttribution.textContent = `${m.dataset_attribution} · License: ${m.license_info}`;

    const hasVideo = Boolean(m.annotated_video_url);
    el.viewVideo.classList.toggle("hidden", !hasVideo);
    if (!hasVideo && activeMediaMode === "video") {
      activeMediaMode = "annotated";
    }

    el.viewAnnotated.classList.toggle("active", activeMediaMode === "annotated");
    el.viewOriginal.classList.toggle("active", activeMediaMode === "original");
    el.viewVideo.classList.toggle("active", activeMediaMode === "video");
    el.viewAnnotated.setAttribute("aria-pressed", String(activeMediaMode === "annotated"));
    el.viewOriginal.setAttribute("aria-pressed", String(activeMediaMode === "original"));
    el.viewVideo.setAttribute("aria-pressed", String(activeMediaMode === "video"));

    if (activeMediaMode === "video" && hasVideo) {
      el.mediaImage.classList.add("hidden");
      el.mediaEmpty.classList.add("hidden");
      el.mediaVideo.classList.remove("hidden");
      if (el.mediaVideo.getAttribute("src") !== m.annotated_video_url) {
        el.mediaVideo.src = m.annotated_video_url;
      }
    } else {
      el.mediaVideo.classList.add("hidden");
      const url = activeMediaMode === "original" ? m.original_media_url : (m.annotated_media_url || m.original_media_url);
      if (url && m.media_type === "video" && activeMediaMode === "original") {
        el.mediaImage.classList.add("hidden");
        el.mediaVideo.classList.remove("hidden");
        el.mediaVideo.src = url;
      } else if (url) {
        el.mediaEmpty.classList.add("hidden");
        el.mediaImage.classList.remove("hidden");
        el.mediaImage.src = url;
      } else {
        el.mediaImage.classList.add("hidden");
        el.mediaEmpty.classList.remove("hidden");
      }
    }

    const cm = m.camera_metadata || {};
    const chips = [
      `GPS: ${cm.latitude != null && cm.longitude != null ? `${cm.latitude}, ${cm.longitude}` : "missing"}`,
      `Alt: ${cm.altitude_m != null ? `${cm.altitude_m} m` : "missing"}`,
      `Heading: ${cm.heading_deg != null ? `${cm.heading_deg}°` : "missing"}`,
      `FOV: ${cm.fov_horizontal_deg != null ? `${cm.fov_horizontal_deg}°` : "missing"}`,
      `GSD: ${cm.gsd_m_per_px != null ? `${cm.gsd_m_per_px} m/px` : "derived/missing"}`,
      `GNSS: ${cm.gnss_constellation || "unavailable"}`,
      `Datum: ${cm.positioning_datum || "WGS84"} (${cm.epsg_code || "EPSG:4326"})`,
    ];
    if (cm.navic_hdop != null) chips.push(`NavIC HDOP: ${cm.navic_hdop}`);
    if (cm.navic_satellites_used != null) chips.push(`NavIC Sats: ${cm.navic_satellites_used}`);
    el.cameraMetaStrip.innerHTML = chips.map((c) => `<span class="meta-chip">${escapeHtml(c)}</span>`).join("");
  }

  function renderMap(m) {
    if (!map || !markerGroup) return;
    markerGroup.clearLayers();
    markerById.clear();

    const cm = m.camera_metadata || {};
    const boundsPoints = [];

    if (cm.latitude != null && cm.longitude != null) {
      boundsPoints.push([cm.latitude, cm.longitude]);
      L.circleMarker([cm.latitude, cm.longitude], {
        radius: 8,
        color: "#ffffff",
        fillColor: "#38bdf8",
        fillOpacity: 0.9,
        weight: 2,
      })
        .bindPopup(
          `<strong>Sensor Footprint Center</strong><br>Mission: ${escapeHtml(m.name)}<br>Lat/Lon: ${cm.latitude}, ${cm.longitude}<br>Altitude: ${cm.altitude_m ?? "—"} m`
        )
        .addTo(markerGroup);
    }

    const categoryColor = {
      person: "#f59e0b",
      vehicle: "#38bdf8",
      building: "#22c55e",
      other: "#cbd5e1",
    };

    let georefCount = 0;
    for (const det of m.detections || []) {
      if (det.latitude == null || det.longitude == null) continue;
      georefCount += 1;
      boundsPoints.push([det.latitude, det.longitude]);
      const marker = L.circleMarker([det.latitude, det.longitude], {
        radius: 6,
        color: "#070e1b",
        fillColor: categoryColor[det.category] || "#cbd5e1",
        fillOpacity: 0.92,
        weight: 1.5,
      }).bindPopup(
        `<strong>${escapeHtml(det.detection_id)} · ${escapeHtml(det.label)}</strong><br>` +
          `Category: ${escapeHtml(det.category)} (${(det.confidence * 100).toFixed(1)}%)<br>` +
          `WGS84: ${det.latitude}, ${det.longitude}<br>` +
          `UTM: ${det.utm_easting ?? "—"}, ${det.utm_northing ?? "—"} (${escapeHtml(det.utm_crs || "—")})` +
          (det.georef_uncertainty_note ? `<br><em>${escapeHtml(det.georef_uncertainty_note)}</em>` : "")
      );
      marker.addTo(markerGroup);
      markerById.set(det.detection_id, marker);
    }

    if (boundsPoints.length) {
      map.fitBounds(boundsPoints, { padding: [30, 30], maxZoom: 18 });
      el.mapNotice.textContent = `Plotted ${georefCount} georeferenced detection(s) and sensor footprint.`;
    } else {
      map.setView([13.0827, 80.2707], 11);
      el.mapNotice.textContent =
        "No verified GPS/NavIC coordinates available for this mission. Coordinates are never fabricated.";
    }
  }

  function renderDamage(m) {
    const dm = m.damage_metrics || {};
    if (dm.status !== "computed") {
      el.damageAvailable.classList.add("hidden");
      el.damageUnavailable.classList.remove("hidden");
      el.damageUnavailable.textContent = dm.reason || "Before/after comparison unavailable.";
      return;
    }

    el.damageUnavailable.classList.add("hidden");
    el.damageAvailable.classList.remove("hidden");
    el.dmgPreImg.src = dm.pre_image_path || m.pre_media_url || "";
    el.dmgPostImg.src = dm.post_image_path || m.post_media_url || "";
    el.dmgOverlayImg.src = dm.overlay_image_url || "";

    el.dmgModeCompare.classList.toggle("active", activeDamageMode === "compare");
    el.dmgModeOverlay.classList.toggle("active", activeDamageMode === "overlay");
    el.dmgModeCompare.setAttribute("aria-pressed", String(activeDamageMode === "compare"));
    el.dmgModeOverlay.setAttribute("aria-pressed", String(activeDamageMode === "overlay"));
    el.damageCompareWrap.classList.toggle("hidden", activeDamageMode !== "compare");
    el.damageOverlayWrap.classList.toggle("hidden", activeDamageMode !== "overlay");

    el.damageStatsRow.innerHTML = [
      `SSIM-like Similarity: <strong>${dm.ssim_like_score}</strong>`,
      `Mean Abs Diff: <strong>${dm.mean_abs_diff}</strong>`,
      `Changed Area: <strong>${dm.changed_area_pct}%</strong>`,
      `Severe Change: <strong>${dm.severe_change_pct}%</strong>`,
      `Water Proxy Expansion: <strong>${dm.water_expansion_pct}%</strong>`,
    ]
      .map((item) => `<div class="stat-box">${item}</div>`)
      .join("");

    el.damageCellsBody.innerHTML = (dm.affected_cells || [])
      .map(
        (cell) => `
        <tr>
          <td><code>${escapeHtml(cell.cell_id)}</code></td>
          <td>${cell.changed_pct}%</td>
          <td>${cell.severe_pct}%</td>
          <td>${cell.water_expansion_pct}%</td>
          <td><span class="badge badge-${escapeHtml(cell.severity)}">${escapeHtml(cell.severity)}</span></td>
        </tr>`
      )
      .join("");
  }

  function renderAgents(m) {
    const agents = m.agent_outputs || [];
    if (!agents.length) {
      el.agentsGrid.innerHTML =
        '<p class="empty-state">Specialized Gemini agents have not been run for this mission yet. Click "Run Specialized AI Agents".</p>';
    } else {
      el.agentsGrid.innerHTML = agents
        .map((agent) => {
          const findingsHtml = (agent.findings || []).length
            ? `<ul class="agent-list">${agent.findings.map((f) => `<li>${escapeHtml(f)}</li>`).join("")}</ul>`
            : "";
          const refsHtml = (agent.evidence_refs || []).length
            ? `<div class="evidence-row">${agent.evidence_refs.map((r) => `<span class="evidence-chip">${escapeHtml(r)}</span>`).join("")}</div>`
            : "";
          const errHtml = agent.error_detail
            ? `<p class="panel-note">Detail: ${escapeHtml(agent.error_detail)}</p>`
            : "";
          return `
            <article class="agent-card">
              <div class="agent-header">
                <div>
                  <h3 class="agent-name">${escapeHtml(agent.agent_name)}</h3>
                  <p class="agent-role">${escapeHtml(agent.role)}${agent.latency_ms != null ? ` · ${agent.latency_ms} ms` : ""}</p>
                </div>
                <span class="badge badge-${escapeHtml(agent.status)}">${escapeHtml(agent.status)}</span>
              </div>
              <p class="agent-summary">${escapeHtml(agent.summary)}</p>
              ${findingsHtml}
              ${refsHtml}
              ${errHtml}
            </article>`;
        })
        .join("");
    }

    const recs = m.recommendations || [];
    if (!recs.length) {
      el.recommendationsList.innerHTML =
        '<p class="empty-state">No AI recommendations generated yet. Run specialized agents when Gemini API key is configured.</p>';
      return;
    }

    el.recommendationsList.innerHTML = recs
      .map((rec) => {
        const statusCls =
          rec.review_status === "approved"
            ? "approved"
            : rec.review_status === "rejected"
              ? "rejected"
              : "pending";
        const coordText = rec.coordinates
          ? `Coordinates: ${rec.coordinates[0]}, ${rec.coordinates[1]}`
          : "Coordinates: not georeferenced";
        const noteText = rec.reviewer_note ? ` · Reviewer note: ${rec.reviewer_note}` : "";
        return `
          <article class="rec-card">
            <div class="rec-main">
              <div class="rec-title-row">
                <span class="badge badge-${escapeHtml(rec.priority)}">${escapeHtml(rec.priority)}</span>
                <strong>${escapeHtml(rec.title)}</strong>
                <span class="badge badge-${statusCls}">${escapeHtml(rec.review_status.replaceAll("_", " "))}</span>
              </div>
              <p class="agent-summary">${escapeHtml(rec.rationale)}</p>
              <p class="panel-note">${escapeHtml(coordText)} · Evidence: ${(rec.evidence_ids || []).map((id) => `<code>${escapeHtml(id)}</code>`).join(" ") || "none"}${escapeHtml(noteText)}</p>
            </div>
            <div class="rec-actions">
              <label for="note-${escapeHtml(rec.recommendation_id)}" class="sr-only">Reviewer note for ${escapeHtml(rec.recommendation_id)}</label>
              <input id="note-${escapeHtml(rec.recommendation_id)}" type="text" class="rec-note-input" maxlength="500" placeholder="Optional reviewer note" value="${escapeHtml(rec.reviewer_note || "")}">
              <button type="button" class="btn btn-primary btn-sm" data-rec-action="approved" data-rec-id="${escapeHtml(rec.recommendation_id)}">Approve</button>
              <button type="button" class="btn btn-secondary btn-sm" data-rec-action="rejected" data-rec-id="${escapeHtml(rec.recommendation_id)}">Reject</button>
              <button type="button" class="btn btn-secondary btn-sm" data-rec-action="pending_human_review" data-rec-id="${escapeHtml(rec.recommendation_id)}">Reset</button>
            </div>
          </article>`;
      })
      .join("");
  }

  function renderDetectionsTable(m) {
    const filter = el.categoryFilter.value;
    const rows = (m.detections || []).filter((d) => filter === "all" || d.category === filter);
    if (!rows.length) {
      el.detectionsBody.innerHTML =
        '<tr><td colspan="6" class="empty-state">No detections match the current filter.</td></tr>';
      return;
    }
    el.detectionsBody.innerHTML = rows
      .map((d) => {
        const coords =
          d.latitude != null && d.longitude != null
            ? `${d.latitude.toFixed(6)}, ${d.longitude.toFixed(6)}`
            : "Unavail.";
        const utm =
          d.utm_easting != null && d.utm_northing != null
            ? `${d.utm_easting}, ${d.utm_northing} (${escapeHtml(d.utm_crs || "")})`
            : "—";
        const clickable = d.latitude != null && d.longitude != null ? "clickable-row" : "";
        const rowA11y = clickable
          ? `role="button" aria-label="Focus map marker for ${escapeHtml(d.detection_id)} (${escapeHtml(d.label)})"`
          : "";
        return `
          <tr class="${clickable}" data-det-id="${escapeHtml(d.detection_id)}" tabindex="${clickable ? "0" : "-1"}" ${rowA11y}>
            <td><code>${escapeHtml(d.detection_id)}</code></td>
            <td>${escapeHtml(d.label)}</td>
            <td>${escapeHtml(d.category)}</td>
            <td>${(d.confidence * 100).toFixed(1)}%</td>
            <td>${coords}</td>
            <td>${utm}</td>
          </tr>`;
      })
      .join("");
  }

  function renderValidationAndPerformance(m) {
    const acc = m.accuracy_evaluation || {};
    if (acc.status === "evaluated") {
      el.accuracyPanel.innerHTML = `
        <h3>Independent Ground-Truth Evaluation</h3>
        <p><strong>Source:</strong> ${escapeHtml(acc.ground_truth_source || "—")}</p>
        <p><strong>Precision:</strong> ${acc.precision} · <strong>Recall:</strong> ${acc.recall} · <strong>F1:</strong> ${acc.f1_score} (IoU &ge; ${acc.iou_threshold})</p>
        <p><strong>Counts:</strong> TP=${acc.true_positives}, FP=${acc.false_positives}, FN=${acc.false_negatives}</p>
        <p><strong>10m Spatial Target Verified:</strong> ${acc.ten_meter_target_verified ? "YES" : "NO (Unverified)"}</p>
        <p class="panel-note">${escapeHtml(acc.notes || "")}</p>`;
    } else {
      el.accuracyPanel.innerHTML = `
        <h3>Independent Ground-Truth Evaluation</h3>
        <p><strong>Status:</strong> Unavailable</p>
        <p><strong>10m Spatial Target Verified:</strong> NO (Unverified)</p>
        <p class="panel-note">${escapeHtml(acc.notes || "No ground-truth annotations provided.")}</p>`;
    }

    const im = m.inference_metrics;
    if (im) {
      el.performancePanel.innerHTML = `
        <h3>Measured ONNX CPU Inference Performance</h3>
        <p><strong>Model:</strong> ${escapeHtml(im.model_name)} (${escapeHtml(im.provider)})</p>
        <p><strong>Resolution:</strong> ${im.image_width} × ${im.image_height} px · <strong>Frames:</strong> ${im.frames_processed}</p>
        <p><strong>Timing:</strong> Preprocess ${im.preprocess_ms} ms · Inference ${im.inference_ms} ms · Postprocess ${im.postprocess_ms} ms</p>
        <p><strong>Total:</strong> ${im.total_ms} ms (${im.fps_equivalent} FPS equivalent)</p>`;
    } else {
      el.performancePanel.innerHTML = `
        <h3>Measured ONNX CPU Inference Performance</h3>
        <p>Unavailable — ONNX detector weights not loaded.</p>`;
    }
  }

  function renderActiveMission() {
    if (!activeMission) return;
    renderKpis(activeMission);
    renderWarnings(activeMission);
    renderMedia(activeMission);
    renderMap(activeMission);
    renderDamage(activeMission);
    renderAgents(activeMission);
    renderDetectionsTable(activeMission);
    renderValidationAndPerformance(activeMission);
  }

  function upsertMission(updated) {
    const idx = missions.findIndex((m) => m.mission_id === updated.mission_id);
    if (idx >= 0) {
      missions[idx] = updated;
    } else {
      missions.unshift(updated);
    }
    activeMission = updated;
    populateMissionSelector();
    renderActiveMission();
  }

  // Event listeners
  el.missionSelect.addEventListener("change", () => {
    const id = el.missionSelect.value;
    activeMission = missions.find((m) => m.mission_id === id) || null;
    activeMediaMode = "annotated";
    renderActiveMission();
    if (activeMission) {
      announce(`Switched to mission ${activeMission.name}.`);
    }
  });

  el.viewAnnotated.addEventListener("click", () => {
    activeMediaMode = "annotated";
    if (activeMission) renderMedia(activeMission);
  });
  el.viewOriginal.addEventListener("click", () => {
    activeMediaMode = "original";
    if (activeMission) renderMedia(activeMission);
  });
  el.viewVideo.addEventListener("click", () => {
    activeMediaMode = "video";
    if (activeMission) renderMedia(activeMission);
  });

  el.layerOsm.addEventListener("click", () => {
    if (!map) return;
    if (map.hasLayer(topoLayer)) map.removeLayer(topoLayer);
    if (!map.hasLayer(osmLayer)) map.addLayer(osmLayer);
    el.layerOsm.classList.add("active");
    el.layerTopo.classList.remove("active");
    el.layerOsm.setAttribute("aria-pressed", "true");
    el.layerTopo.setAttribute("aria-pressed", "false");
  });
  el.layerTopo.addEventListener("click", () => {
    if (!map) return;
    if (map.hasLayer(osmLayer)) map.removeLayer(osmLayer);
    if (!map.hasLayer(topoLayer)) map.addLayer(topoLayer);
    el.layerTopo.classList.add("active");
    el.layerOsm.classList.remove("active");
    el.layerTopo.setAttribute("aria-pressed", "true");
    el.layerOsm.setAttribute("aria-pressed", "false");
  });

  el.dmgModeCompare.addEventListener("click", () => {
    activeDamageMode = "compare";
    if (activeMission) renderDamage(activeMission);
  });
  el.dmgModeOverlay.addEventListener("click", () => {
    activeDamageMode = "overlay";
    if (activeMission) renderDamage(activeMission);
  });

  el.categoryFilter.addEventListener("change", () => {
    if (activeMission) renderDetectionsTable(activeMission);
  });

  el.detectionsBody.addEventListener("click", (evt) => {
    const row = evt.target.closest("tr.clickable-row[data-det-id]");
    if (!row) return;
    focusDetectionMarker(row.dataset.detId);
  });

  el.detectionsBody.addEventListener("keydown", (evt) => {
    if (evt.key !== "Enter" && evt.key !== " ") return;
    const row = evt.target.closest("tr.clickable-row[data-det-id]");
    if (!row) return;
    evt.preventDefault();
    focusDetectionMarker(row.dataset.detId);
  });

  el.btnExportCsv.addEventListener("click", () => {
    if (!activeMission) return;
    window.location.href = `/api/missions/${encodeURIComponent(activeMission.mission_id)}/export.csv`;
    announce(`Exporting CSV for ${activeMission.name}.`);
  });

  el.btnExportGeojson.addEventListener("click", () => {
    if (!activeMission) return;
    window.location.href = `/api/missions/${encodeURIComponent(activeMission.mission_id)}/export.geojson`;
    announce(`Exporting GeoJSON for ${activeMission.name}.`);
  });

  el.btnVerifyGemini.addEventListener("click", async () => {
    setButtonBusy(el.btnVerifyGemini, true);
    announce("Checking Gemini API connectivity...");
    try {
      const res = await fetch("/api/system/gemini-status");
      const data = await res.json();
      if (data.connected) {
        el.pillGemini.className = "status-pill pill-ok";
        el.pillGemini.textContent = `Gemini: ${data.configured_model}`;
        announce(`Gemini connected (${data.configured_model}). Available models: ${(data.available_models || []).slice(0, 4).join(", ")}`);
      } else {
        el.pillGemini.className = "status-pill pill-warn";
        el.pillGemini.textContent = "Gemini: Unavailable";
        announce(data.reason || "Gemini connectivity unavailable.");
      }
    } catch (err) {
      announce(`Gemini check failed: ${err.message}`);
    } finally {
      setButtonBusy(el.btnVerifyGemini, false);
    }
  });

  if (el.btnCheckBhuvan) {
    el.btnCheckBhuvan.addEventListener("click", async () => {
      setButtonBusy(el.btnCheckBhuvan, true);
      announce("Probing ISRO Bhuvan OGC WMS endpoint...");
      try {
        const res = await fetch("/api/system/bhuvan-status");
        const data = await res.json();
        if (data.reachable) {
          announce(`ISRO Bhuvan WMS reachable (${data.sample_layers.length} sample layers discovered).`);
        } else {
          announce(data.reason || "ISRO Bhuvan WMS endpoint unreachable.");
        }
      } catch (err) {
        announce(`ISRO Bhuvan probe failed: ${err.message}`);
      } finally {
        setButtonBusy(el.btnCheckBhuvan, false);
      }
    });
  }

  el.btnRunBenchmark.addEventListener("click", async () => {
    setButtonBusy(el.btnRunBenchmark, true);
    announce("Running 5-pass ONNX CPU inference benchmark...");
    try {
      const res = await fetch("/api/benchmark?runs=5", { method: "POST" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Benchmark failed");
      el.benchmarkPanel.classList.remove("hidden");
      el.benchmarkPanel.innerHTML = `
        <h3>Live CPU Benchmark (${escapeHtml(data.runs)} runs on ${escapeHtml(data.sample_image)})</h3>
        <p><strong>Provider:</strong> ${escapeHtml(data.provider)} · <strong>Model:</strong> ${escapeHtml(data.model_name)}</p>
        <p><strong>Inference Latency:</strong> min ${data.inference_ms_min} ms · mean ${data.inference_ms_mean} ms · max ${data.inference_ms_max} ms</p>
        <p><strong>End-to-End Mean:</strong> ${data.end_to_end_ms_mean} ms · <strong>Inference FPS:</strong> ${data.fps_inference_only}</p>`;
      announce(`Benchmark completed: ${data.inference_ms_mean} ms mean inference (${data.fps_inference_only} FPS).`);
    } catch (err) {
      announce(`Benchmark failed: ${err.message}`);
    } finally {
      setButtonBusy(el.btnRunBenchmark, false);
    }
  });

  el.btnRunAgents.addEventListener("click", async () => {
    if (!activeMission) return;
    setButtonBusy(el.btnRunAgents, true);
    announce(`Running 5 specialized Gemini agents for ${activeMission.name}...`);
    try {
      const res = await fetch(`/api/missions/${encodeURIComponent(activeMission.mission_id)}/agents/run`, {
        method: "POST",
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Agent execution failed");
      upsertMission(data);
      announce(`Agents finished for ${activeMission.name}. Review recommendations before dispatch.`);
    } catch (err) {
      announce(`Agent run failed: ${err.message}`);
    } finally {
      setButtonBusy(el.btnRunAgents, false);
    }
  });

  el.recommendationsList.addEventListener("click", async (evt) => {
    const btn = evt.target.closest("button[data-rec-action]");
    if (!btn || !activeMission) return;
    const recId = btn.dataset.recId;
    const reviewStatus = btn.dataset.recAction;
    const noteInput = document.getElementById(`note-${recId}`);
    const reviewerNote = noteInput ? noteInput.value.trim() || null : null;
    setButtonBusy(btn, true);
    try {
      const res = await fetch(
        `/api/missions/${encodeURIComponent(activeMission.mission_id)}/recommendations/${encodeURIComponent(recId)}/review`,
        {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ review_status: reviewStatus, reviewer_note: reviewerNote }),
        }
      );
      const updated = await res.json();
      if (!res.ok) throw new Error(updated.detail || "Review update failed");
      const rec = (activeMission.recommendations || []).find((r) => r.recommendation_id === recId);
      if (rec) {
        rec.review_status = updated.review_status;
        rec.reviewer_note = updated.reviewer_note ?? null;
      }
      renderAgents(activeMission);
      announce(`Recommendation ${recId} marked ${updated.review_status.replaceAll("_", " ")}.`);
    } catch (err) {
      announce(`Review update failed: ${err.message}`);
    } finally {
      setButtonBusy(btn, false);
    }
  });

  el.uploadForm.addEventListener("submit", async (evt) => {
    evt.preventDefault();
    const primaryInput = document.getElementById("input-primary-file");
    const nameInput = document.getElementById("input-mission-name");
    if (nameInput) nameInput.removeAttribute("aria-invalid");
    if (primaryInput) primaryInput.removeAttribute("aria-invalid");

    if (!primaryInput || !primaryInput.files || primaryInput.files.length === 0) {
      if (primaryInput) {
        primaryInput.setAttribute("aria-invalid", "true");
        primaryInput.focus();
      }
      announce("Validation error: select a primary UAV or satellite image or video before submitting.");
      return;
    }

    const formData = new FormData(el.uploadForm);
    // Strip empty optional numeric fields so FastAPI Form(float | None) parses cleanly
    for (const key of ["latitude", "longitude", "altitude_m", "heading_deg", "fov_horizontal_deg", "gsd_m_per_px", "gnss_constellation", "navic_hdop"]) {
      if (!formData.get(key)) formData.delete(key);
    }
    formData.set("run_agents", document.getElementById("input-run-agents").checked ? "true" : "false");

    setButtonBusy(el.btnUploadSubmit, true);
    announce("Uploading and processing imagery with ONNX CPU runtime...");
    try {
      const res = await fetch("/api/missions/upload", {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Upload failed");
      upsertMission(data);
      el.uploadForm.reset();
      announce(`Ingested ${data.name} (${(data.detections || []).length} detections).`);
    } catch (err) {
      announce(`Ingestion failed: ${err.message}`);
    } finally {
      setButtonBusy(el.btnUploadSubmit, false);
    }
  });

  initMap();
  populateMissionSelector();
  renderActiveMission();
})();
