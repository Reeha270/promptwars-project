"""Unit tests for before/after damage assessment and independent ground-truth evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from app.schemas import BoundingBox, Detection
from app.services.damage import compute_before_after_damage
from app.services.evaluation import compute_iou, evaluate_against_ground_truth


def test_before_after_damage_detects_real_pixel_and_water_changes(tmp_path: Path) -> None:
    pre = np.full((240, 320, 3), (80, 110, 90), dtype=np.uint8)
    post = pre.copy()
    # Add flood-like blue-green region and structural change block in quadrant R1C1
    post[0:100, 0:140] = (170, 120, 40)

    pre_path = tmp_path / "pre.png"
    post_path = tmp_path / "post.png"
    overlay_path = tmp_path / "overlay.png"
    cv2.imwrite(str(pre_path), pre)
    cv2.imwrite(str(post_path), post)

    metrics = compute_before_after_damage(
        pre_image_path=pre_path,
        post_image_path=post_path,
        overlay_output_path=overlay_path,
    )
    assert metrics.status == "computed"
    assert metrics.changed_area_pct is not None and metrics.changed_area_pct > 10.0
    assert metrics.water_expansion_pct is not None and metrics.water_expansion_pct > 10.0
    assert overlay_path.exists()
    assert len(metrics.affected_cells) == 16
    assert metrics.affected_cells[0]["severity"] in ("moderate", "high")


def test_accuracy_evaluation_against_ground_truth(tmp_path: Path) -> None:
    gt_path = tmp_path / "gt.json"
    gt_path.write_text(
        json.dumps(
            {
                "source": "Independent Test GT",
                "boxes": [
                    {"category": "vehicle", "x1": 10, "y1": 10, "x2": 50, "y2": 50},
                    {"category": "person", "x1": 100, "y1": 100, "x2": 120, "y2": 140},
                ],
                "geo_checkpoints": [],
            }
        ),
        encoding="utf-8",
    )

    preds = [
        Detection(
            detection_id="D001",
            label="car",
            category="vehicle",
            confidence=0.9,
            bbox=BoundingBox(x1=12, y1=12, x2=52, y2=52),
            center_px=(32.0, 32.0),
        ),
        Detection(
            detection_id="D002",
            label="car",
            category="vehicle",
            confidence=0.6,
            bbox=BoundingBox(x1=200, y1=200, x2=240, y2=240),
            center_px=(220.0, 220.0),
        ),
    ]

    assert compute_iou(preds[0].bbox, BoundingBox(x1=10, y1=10, x2=50, y2=50)) > 0.8
    eval_res = evaluate_against_ground_truth(preds, gt_path, iou_threshold=0.5)
    assert eval_res.status == "evaluated"
    assert eval_res.true_positives == 1
    assert eval_res.false_positives == 1
    assert eval_res.false_negatives == 1
    assert eval_res.precision == 0.5
    assert eval_res.recall == 0.5
    assert eval_res.ten_meter_target_verified is False
