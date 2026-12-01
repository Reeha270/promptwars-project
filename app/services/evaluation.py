"""Genuine accuracy and spatial validation against independent ground-truth annotations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.schemas import AccuracyEvaluation, BoundingBox, Detection
from app.services.georef import geodesic_distance_m


def compute_iou(box_a: BoundingBox, box_b: BoundingBox) -> float:
    """Compute Intersection-over-Union between two pixel bounding boxes."""
    inter_x1 = max(box_a.x1, box_b.x1)
    inter_y1 = max(box_a.y1, box_b.y1)
    inter_x2 = min(box_a.x2, box_b.x2)
    inter_y2 = min(box_a.y2, box_b.y2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, box_a.x2 - box_a.x1) * max(0.0, box_a.y2 - box_a.y1)
    area_b = max(0.0, box_b.x2 - box_b.x1) * max(0.0, box_b.y2 - box_b.y1)
    union_area = area_a + area_b - inter_area
    if union_area <= 0.0:
        return 0.0
    return inter_area / union_area


def evaluate_against_ground_truth(
    detections: list[Detection],
    ground_truth_path: Path | None,
    iou_threshold: float = 0.5,
) -> AccuracyEvaluation:
    """Evaluate predictions against independent ground truth JSON if available."""
    if ground_truth_path is None or not ground_truth_path.exists():
        return AccuracyEvaluation(
            status="unavailable",
            notes="No independent ground-truth annotation file available for this mission.",
            ten_meter_target_verified=False,
        )

    payload: dict[str, Any] = json.loads(ground_truth_path.read_text(encoding="utf-8"))
    gt_boxes = payload.get("boxes", [])
    source_name = str(payload.get("source", ground_truth_path.name))
    gt_geo_points = payload.get("geo_checkpoints", [])

    if not gt_boxes and not gt_geo_points:
        return AccuracyEvaluation(
            status="unavailable",
            ground_truth_source=source_name,
            notes="Ground-truth file contained no bounding boxes or geospatial checkpoints.",
            ten_meter_target_verified=False,
        )

    matched_gt: set[int] = set()
    tp = 0
    fp = 0

    # Greedy matching sorted by confidence descending
    sorted_preds = sorted(detections, key=lambda d: d.confidence, reverse=True)
    for pred in sorted_preds:
        best_iou = 0.0
        best_idx = -1
        for idx, gt in enumerate(gt_boxes):
            if idx in matched_gt:
                continue
            gt_cat = str(gt.get("category", "")).lower()
            if gt_cat and gt_cat != pred.category:
                continue
            gt_bbox = BoundingBox(
                x1=float(gt["x1"]),
                y1=float(gt["y1"]),
                x2=float(gt["x2"]),
                y2=float(gt["y2"]),
            )
            iou = compute_iou(pred.bbox, gt_bbox)
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_idx = idx
        if best_idx >= 0:
            matched_gt.add(best_idx)
            tp += 1
        else:
            fp += 1

    fn = len(gt_boxes) - len(matched_gt)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # Evaluate spatial error only if genuine ground-truth GPS checkpoints are provided
    spatial_errors: list[float] = []
    for cp in gt_geo_points:
        cp_lat = cp.get("latitude")
        cp_lon = cp.get("longitude")
        if cp_lat is None or cp_lon is None:
            continue
        georef_preds = [d for d in detections if d.latitude is not None and d.longitude is not None]
        if not georef_preds:
            continue
        nearest_m = min(
            geodesic_distance_m(float(cp_lat), float(cp_lon), float(d.latitude), float(d.longitude))
            for d in georef_preds
            if d.latitude is not None and d.longitude is not None
        )
        spatial_errors.append(nearest_m)

    mean_spatial_error = (
        round(sum(spatial_errors) / len(spatial_errors), 2) if spatial_errors else None
    )
    ten_meter_verified = mean_spatial_error is not None and mean_spatial_error <= 10.0

    notes = (
        f"Evaluated {len(detections)} predictions against {len(gt_boxes)} independent ground-truth "
        f"annotations (IoU >= {iou_threshold:.2f})."
    )
    if mean_spatial_error is None:
        notes += " No independent ground-truth GPS checkpoints available; 10m spatial target unverified."
    else:
        notes += f" Mean geodesic checkpoint error: {mean_spatial_error:.2f} m."

    return AccuracyEvaluation(
        status="evaluated",
        ground_truth_source=source_name,
        notes=notes,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1_score=round(f1, 4),
        iou_threshold=iou_threshold,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        spatial_error_m_mean=mean_spatial_error,
        ten_meter_target_verified=ten_meter_verified,
    )
