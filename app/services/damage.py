"""Before/after disaster change and flood/structural damage analysis using OpenCV and NumPy."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.schemas import DamageMetrics


def _compute_local_ssim_map(gray_a: np.ndarray, gray_b: np.ndarray) -> np.ndarray:
    """Compute a fast windowed structural similarity map in [0, 1] using OpenCV."""
    a = gray_a.astype(np.float32)
    b = gray_b.astype(np.float32)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    mu_a = cv2.GaussianBlur(a, (11, 11), 1.5)
    mu_b = cv2.GaussianBlur(b, (11, 11), 1.5)

    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b

    sigma_a2 = np.maximum(cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu_a2, 0.0)
    sigma_b2 = np.maximum(cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu_b2, 0.0)
    sigma_ab = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu_ab

    numerator = (2.0 * mu_ab + c1) * (2.0 * sigma_ab + c2)
    denominator = (mu_a2 + mu_b2 + c1) * (sigma_a2 + sigma_b2 + c2)
    ssim_map = numerator / np.maximum(denominator, 1e-6)
    return np.clip(ssim_map, 0.0, 1.0)


def _rgb_water_index(bgr: np.ndarray) -> np.ndarray:
    """Heuristic blue-green water proxy for RGB imagery (clearly distinct from SWIR/SAR NDWI)."""
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    denom = b + g + r + 1e-5
    # Water/flooded turbid areas in RGB tend to show higher blue+green relative to red or darker reflectance
    return (b + 0.5 * g - 1.2 * r) / denom


def compute_before_after_damage(
    pre_image_path: Path,
    post_image_path: Path,
    overlay_output_path: Path,
    pre_media_url: str | None = None,
    post_media_url: str | None = None,
    overlay_media_url: str | None = None,
    grid_rows: int = 4,
    grid_cols: int = 4,
) -> DamageMetrics:
    """Compare pre-disaster and post-disaster imagery and produce quantitative change metrics."""
    if not pre_image_path.exists() or not post_image_path.exists():
        return DamageMetrics(
            status="unavailable",
            reason="Both pre-disaster and post-disaster images are required for change analysis.",
        )

    pre_bgr = cv2.imread(str(pre_image_path), cv2.IMREAD_COLOR)
    post_bgr = cv2.imread(str(post_image_path), cv2.IMREAD_COLOR)
    if pre_bgr is None or post_bgr is None:
        return DamageMetrics(
            status="unavailable",
            reason="Failed to decode one or both pre/post image files.",
        )

    # Align dimensions cleanly to post image size
    target_h, target_w = post_bgr.shape[:2]
    if pre_bgr.shape[:2] != (target_h, target_w):
        pre_bgr = cv2.resize(pre_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)

    pre_gray = cv2.cvtColor(pre_bgr, cv2.COLOR_BGR2GRAY)
    post_gray = cv2.cvtColor(post_bgr, cv2.COLOR_BGR2GRAY)

    # Compute pixel intensity difference and structural similarity
    abs_diff = cv2.absdiff(pre_gray, post_gray)
    mean_abs_diff = float(np.mean(abs_diff))
    ssim_map = _compute_local_ssim_map(pre_gray, post_gray)
    ssim_score = float(np.mean(ssim_map))

    # Change score combines structural dissimilarity and intensity delta
    change_score = np.clip((1.0 - ssim_map) * 0.65 + (abs_diff.astype(np.float32) / 255.0) * 0.35, 0.0, 1.0)
    color_diff = cv2.absdiff(pre_bgr, post_bgr)
    color_score = np.max(color_diff, axis=2).astype(np.float32) / 255.0
    change_score = np.maximum(change_score, color_score)
    changed_mask = change_score >= 0.28
    severe_mask = change_score >= 0.48

    # Clean isolated single-pixel sensor noise
    kernel = np.ones((3, 3), dtype=np.uint8)
    changed_clean = cv2.morphologyEx(changed_mask.astype(np.uint8), cv2.MORPH_OPEN, kernel) > 0
    severe_clean = cv2.morphologyEx(severe_mask.astype(np.uint8), cv2.MORPH_OPEN, kernel) > 0

    changed_area_pct = float(np.mean(changed_clean) * 100.0)
    severe_change_pct = float(np.mean(severe_clean) * 100.0)

    # RGB water-proxy expansion between pre and post imagery
    
    pre_water = _rgb_water_index(pre_bgr) > 0.20
    post_water = _rgb_water_index(post_bgr) > 0.20
    water_expansion = np.logical_and(post_water, np.logical_not(pre_water))
    water_expansion_pct = float(np.mean(water_expansion) * 100.0)

    # Build grid-cell summary for spatial reasoning agents
    affected_cells: list[dict[str, Any]] = []
    cell_h = max(1, target_h // grid_rows)
    cell_w = max(1, target_w // grid_cols)
    for r in range(grid_rows):
        y1 = r * cell_h
        y2 = target_h if r == grid_rows - 1 else (r + 1) * cell_h
        for c in range(grid_cols):
            x1 = c * cell_w
            x2 = target_w if c == grid_cols - 1 else (c + 1) * cell_w
            cell_changed = float(np.mean(changed_clean[y1:y2, x1:x2]) * 100.0)
            cell_severe = float(np.mean(severe_clean[y1:y2, x1:x2]) * 100.0)
            cell_water = float(np.mean(water_expansion[y1:y2, x1:x2]) * 100.0)
            severity = "low"
            if cell_severe >= 15.0 or cell_changed >= 35.0:
                severity = "high"
            elif cell_severe >= 5.0 or cell_changed >= 15.0:
                severity = "moderate"
            affected_cells.append(
                {
                    "cell_id": f"R{r + 1}C{c + 1}",
                    "row": r + 1,
                    "col": c + 1,
                    "changed_pct": round(cell_changed, 2),
                    "severe_pct": round(cell_severe, 2),
                    "water_expansion_pct": round(cell_water, 2),
                    "severity": severity,
                }
            )

    # Create visual overlay heatmap on post image
    heatmap_u8 = np.clip(change_score * 255.0, 0, 255).astype(np.uint8)
    heatmap_color = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_INFERNO)
    overlay = cv2.addWeighted(post_bgr, 0.58, heatmap_color, 0.42, 0)
    # Highlight severe boundaries in amber-red
    contours, _ = cv2.findContours(severe_clean.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 180, 255), 2)

    overlay_output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(overlay_output_path), overlay)

    return DamageMetrics(
        status="computed",
        pre_image_path=pre_media_url,
        post_image_path=post_media_url,
        overlay_image_url=overlay_media_url,
        mean_abs_diff=round(mean_abs_diff, 3),
        ssim_like_score=round(ssim_score, 4),
        changed_area_pct=round(changed_area_pct, 2),
        severe_change_pct=round(severe_change_pct, 2),
        water_expansion_pct=round(water_expansion_pct, 2),
        affected_cells=affected_cells,
    )
