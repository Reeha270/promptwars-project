"""ONNX Runtime CPU object detection and OpenCV image/video annotation service."""

from __future__ import annotations

import ast
import json
import logging
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from app.schemas import BoundingBox, Detection, InferenceMetrics

logger = logging.getLogger(__name__)

# VisDrone-DET 10 classes (used by steven0226/uav-traffic-vision)
VISDRONE_CLASSES: dict[int, str] = {
    0: "pedestrian",
    1: "people",
    2: "bicycle",
    3: "car",
    4: "van",
    5: "truck",
    6: "tricycle",
    7: "awning-tricycle",
    8: "bus",
    9: "motor",
}

COCO_CLASSES: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    4: "airplane",
    5: "bus",
    6: "train",
    7: "truck",
    8: "boat",
}

PERSON_LABELS = {"person", "pedestrian", "people", "human"}
VEHICLE_LABELS = {
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
    "motorcycle",
    "boat",
    "train",
    "vehicle",
    "airplane",
}
BUILDING_LABELS = {"building", "house", "structure", "roof", "damaged-building"}

CATEGORY_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "person": (60, 175, 255),     # Amber-gold in BGR
    "vehicle": (255, 175, 56),    # Sky-blue in BGR
    "building": (110, 220, 120),  # Emerald in BGR
    "other": (190, 190, 200),
}


def map_label_to_category(label: str) -> str:
    """Normalize detector class label into ResQOrbit domain category."""
    norm = label.strip().lower()
    if norm in PERSON_LABELS:
        return "person"
    if norm in VEHICLE_LABELS:
        return "vehicle"
    if norm in BUILDING_LABELS:
        return "building"
    return "other"


class OnnxDetectorService:
    """Thread-safe singleton cache around ONNX Runtime CPU InferenceSession."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, tuple[ort.InferenceSession, dict[int, str], str]] = {}

    def _load_session(
        self, model_path: Path
    ) -> tuple[ort.InferenceSession, dict[int, str], str]:
        key = str(model_path.resolve())
        with self._lock:
            if key in self._sessions:
                return self._sessions[key]
            if not model_path.exists():
                raise FileNotFoundError(
                    f"ONNX model weights not found at {model_path}. "
                    "Run scripts/fetch_assets.py to download verified pretrained ONNX weights."
                )

            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            session = ort.InferenceSession(
                str(model_path),
                sess_options=sess_options,
                providers=["CPUExecutionProvider"],
            )
            labels, source_desc = self._resolve_labels(session, model_path)
            self._sessions[key] = (session, labels, source_desc)
            return session, labels, source_desc

    @staticmethod
    def _resolve_labels(
        session: ort.InferenceSession, model_path: Path
    ) -> tuple[dict[int, str], str]:
        meta = session.get_modelmeta()
        custom = meta.custom_metadata_map or {}
        source_desc = custom.get("description", model_path.name)

        sidecar = model_path.with_suffix(".labels.json")
        if sidecar.exists():
            raw = json.loads(sidecar.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return {int(k): str(v) for k, v in raw.items()}, source_desc

        if "names" in custom:
            try:
                parsed = ast.literal_eval(custom["names"])
                if isinstance(parsed, dict):
                    return {int(k): str(v) for k, v in parsed.items()}, source_desc
            except (SyntaxError, ValueError) as exc:
                logger.debug("Could not parse ONNX class names metadata: %s", exc)

        # Infer label table from output tensor dimension
        out_shape = session.get_outputs()[0].shape
        if len(out_shape) == 3 and out_shape[1] == 14:
            return VISDRONE_CLASSES, source_desc
        if "visdrone" in model_path.name.lower():
            return VISDRONE_CLASSES, source_desc
        return COCO_CLASSES, source_desc

    @staticmethod
    def _letterbox(
        image: np.ndarray, target_size: tuple[int, int] = (640, 640)
    ) -> tuple[np.ndarray, float, tuple[float, float]]:
        """Resize image preserving aspect ratio with padding for YOLO ONNX input."""
        h, w = image.shape[:2]
        target_w, target_h = target_size
        scale = min(target_w / w, target_h / h)
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))

        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        pad_w = (target_w - new_w) / 2.0
        pad_h = (target_h - new_h) / 2.0

        top = int(round(pad_h - 0.1))
        bottom = int(round(pad_h + 0.1))
        left = int(round(pad_w - 0.1))
        right = int(round(pad_w + 0.1))

        padded = cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        if padded.shape[:2] != (target_h, target_w):
            padded = cv2.resize(padded, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        return padded, scale, (left, top)

    def _decode_outputs(
        self,
        raw_output: np.ndarray,
        labels: dict[int, str],
        orig_w: int,
        orig_h: int,
        scale: float,
        pad: tuple[float, float],
        conf_threshold: float,
        iou_threshold: float,
        frame_index: int | None = None,
    ) -> list[Detection]:
        """Decode either NMS-free (1, N, 6) or raw YOLOv8 (1, C, A) ONNX output tensors."""
        pad_x, pad_y = pad
        arr = np.squeeze(raw_output, axis=0)
        boxes_xywh: list[list[float]] = []
        scores: list[float] = []
        class_ids: list[int] = []
        already_nms = False

        if arr.ndim == 2 and arr.shape[1] == 6:
            # End-to-end NMS-free format: [x1, y1, x2, y2, conf, class_id]
            already_nms = True
            for row in arr:
                conf = float(row[4])
                if conf < conf_threshold:
                    continue
                x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                boxes_xywh.append([x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)])
                scores.append(conf)
                class_ids.append(int(round(float(row[5]))))
        else:
            # Standard YOLOv8 raw output: (4 + num_classes, num_anchors) or (num_anchors, 4 + num_classes)
            expected_channels = 4 + len(labels)
            if arr.shape[0] == expected_channels and arr.shape[1] != expected_channels:
                preds = arr.T
            elif arr.shape[0] < arr.shape[1] and arr.shape[1] != expected_channels:
                preds = arr.T
            else:
                preds = arr

            if preds.shape[1] < 5:
                return []

            box_coords = preds[:, :4]  # cx, cy, w, h
            class_scores = preds[:, 4:]
            max_scores = np.max(class_scores, axis=1)
            best_classes = np.argmax(class_scores, axis=1)

            keep = max_scores >= conf_threshold
            for (cx, cy, bw, bh), conf, cls_id in zip(
                box_coords[keep], max_scores[keep], best_classes[keep], strict=False
            ):
                x1 = float(cx - bw / 2.0)
                y1 = float(cy - bh / 2.0)
                boxes_xywh.append([x1, y1, float(bw), float(bh)])
                scores.append(float(conf))
                class_ids.append(int(cls_id))

        if not boxes_xywh:
            return []

        if already_nms:
            indices = list(range(len(boxes_xywh)))
        else:
            nms_idx = cv2.dnn.NMSBoxes(boxes_xywh, scores, conf_threshold, iou_threshold)
            indices = nms_idx.flatten().tolist() if len(nms_idx) > 0 else []

        detections: list[Detection] = []
        for det_num, idx in enumerate(indices, start=1):
            bx, by, bw, bh = boxes_xywh[idx]
            x1 = max(0.0, min(float(orig_w), (bx - pad_x) / scale))
            y1 = max(0.0, min(float(orig_h), (by - pad_y) / scale))
            x2 = max(0.0, min(float(orig_w), (bx + bw - pad_x) / scale))
            y2 = max(0.0, min(float(orig_h), (by + bh - pad_y) / scale))
            if x2 <= x1 or y2 <= y1:
                continue

            cls_id = class_ids[idx]
            label = labels.get(cls_id, f"class_{cls_id}")
            category = map_label_to_category(label)
            prefix = f"F{frame_index}-" if frame_index is not None else ""
            detections.append(
                Detection(
                    detection_id=f"{prefix}D{det_num:03d}",
                    label=label,
                    category=category,  # type: ignore[arg-type]
                    confidence=round(scores[idx], 4),
                    bbox=BoundingBox(
                        x1=round(x1, 2), y1=round(y1, 2), x2=round(x2, 2), y2=round(y2, 2)
                    ),
                    center_px=(round((x1 + x2) / 2.0, 2), round((y1 + y2) / 2.0, 2)),
                    frame_index=frame_index,
                )
            )
        return detections

    @staticmethod
    def draw_detections(frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
        """Render clean, readable bounding boxes and labels onto a BGR image."""
        annotated = frame.copy()
        for det in detections:
            color = CATEGORY_COLORS_BGR.get(det.category, (200, 200, 200))
            pt1 = (int(round(det.bbox.x1)), int(round(det.bbox.y1)))
            pt2 = (int(round(det.bbox.x2)), int(round(det.bbox.y2)))
            cv2.rectangle(annotated, pt1, pt2, color, 2)

            text = f"{det.detection_id} {det.label} {det.confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            label_y = max(pt1[1] - 4, th + 6)
            cv2.rectangle(
                annotated,
                (pt1[0], label_y - th - 6),
                (pt1[0] + tw + 6, label_y + 2),
                color,
                -1,
            )
            cv2.putText(
                annotated,
                text,
                (pt1[0] + 3, label_y - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (15, 23, 42),
                1,
                cv2.LINE_AA,
            )
        return annotated

    @staticmethod
    def _resolve_input_size(session: ort.InferenceSession) -> tuple[str, int, int]:
        """Return (input_name, target_width, target_height) from the ONNX input tensor."""
        input_meta = session.get_inputs()[0]
        input_shape = input_meta.shape
        target_h = int(input_shape[2]) if isinstance(input_shape[2], int) else 640
        target_w = int(input_shape[3]) if isinstance(input_shape[3], int) else 640
        return input_meta.name, target_w, target_h

    def _infer_frame(
        self,
        session: ort.InferenceSession,
        labels: dict[int, str],
        frame: np.ndarray,
        input_name: str,
        target_size: tuple[int, int],
        conf_threshold: float,
        iou_threshold: float,
        frame_index: int | None = None,
    ) -> tuple[list[Detection], np.ndarray, tuple[float, float, float]]:
        """Run shared preprocessing, ONNX CPU inference, decoding, and box rendering for one frame."""
        orig_h, orig_w = frame.shape[:2]

        t0 = time.perf_counter()
        letterboxed, scale, pad = self._letterbox(frame, target_size)
        rgb = cv2.cvtColor(letterboxed, cv2.COLOR_BGR2RGB)
        tensor = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[np.newaxis, ...]
        t1 = time.perf_counter()

        outputs = session.run(None, {input_name: tensor})
        t2 = time.perf_counter()

        detections = self._decode_outputs(
            outputs[0],
            labels=labels,
            orig_w=orig_w,
            orig_h=orig_h,
            scale=scale,
            pad=pad,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            frame_index=frame_index,
        )
        t3 = time.perf_counter()

        annotated = self.draw_detections(frame, detections)
        timings_ms = (
            (t1 - t0) * 1000.0,
            (t2 - t1) * 1000.0,
            (t3 - t2) * 1000.0,
        )
        return detections, annotated, timings_ms

    @staticmethod
    def _build_metrics(
        model_path: Path,
        model_source: str,
        session: ort.InferenceSession,
        orig_w: int,
        orig_h: int,
        preprocess_ms: float,
        inference_ms: float,
        postprocess_ms: float,
        frames_processed: int,
    ) -> InferenceMetrics:
        """Build rounded InferenceMetrics from accumulated or single-frame timings."""
        avg_pre = preprocess_ms / frames_processed
        avg_inf = inference_ms / frames_processed
        avg_post = postprocess_ms / frames_processed
        avg_total = avg_pre + avg_inf + avg_post
        fps_eq = 1000.0 / avg_total if avg_total > 0 else 0.0
        return InferenceMetrics(
            model_name=model_path.name,
            model_source=model_source,
            provider=session.get_providers()[0],
            image_width=orig_w,
            image_height=orig_h,
            preprocess_ms=round(avg_pre, 2),
            inference_ms=round(avg_inf, 2),
            postprocess_ms=round(avg_post, 2),
            total_ms=round(avg_total, 2),
            fps_equivalent=round(fps_eq, 2),
            frames_processed=frames_processed,
        )

    def run_image_inference(
        self,
        image_path: Path,
        output_path: Path,
        model_path: Path,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
    ) -> tuple[list[Detection], InferenceMetrics, tuple[int, int], set[str]]:
        """Run ONNX CPU detection on a single image and save the annotated output."""
        session, labels, model_source = self._load_session(model_path)
        bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Unable to read image file: {image_path}")

        orig_h, orig_w = bgr.shape[:2]
        input_name, target_w, target_h = self._resolve_input_size(session)
        detections, annotated, (pre_ms, inf_ms, post_ms) = self._infer_frame(
            session=session,
            labels=labels,
            frame=bgr,
            input_name=input_name,
            target_size=(target_w, target_h),
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), annotated)

        metrics = self._build_metrics(
            model_path=model_path,
            model_source=model_source,
            session=session,
            orig_w=orig_w,
            orig_h=orig_h,
            preprocess_ms=pre_ms,
            inference_ms=inf_ms,
            postprocess_ms=post_ms,
            frames_processed=1,
        )
        supported_categories = {map_label_to_category(v) for v in labels.values()}
        return detections, metrics, (orig_w, orig_h), supported_categories

    def run_video_inference(
        self,
        video_path: Path,
        output_video_path: Path,
        keyframe_output_path: Path,
        model_path: Path,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        max_frames: int = 30,
        sample_stride: int = 2,
    ) -> tuple[list[Detection], InferenceMetrics, tuple[int, int], set[str]]:
        """Run ONNX CPU detection over sampled UAV video frames and render annotated video + keyframe."""
        session, labels, model_source = self._load_session(model_path)
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Unable to open video file: {video_path}")

        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 15.0

        input_name, target_w, target_h = self._resolve_input_size(session)

        output_video_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out_fps = max(1.0, fps_in / max(1, sample_stride))
        writer = cv2.VideoWriter(str(output_video_path), fourcc, out_fps, (orig_w, orig_h))

        all_detections: list[Detection] = []
        best_keyframe: np.ndarray | None = None
        best_count = -1

        total_pre = 0.0
        total_inf = 0.0
        total_post = 0.0
        frames_processed = 0
        frame_idx = 0

        try:
            while frames_processed < max_frames:
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_idx % sample_stride != 0:
                    frame_idx += 1
                    continue

                frame_dets, annotated, (pre_ms, inf_ms, post_ms) = self._infer_frame(
                    session=session,
                    labels=labels,
                    frame=frame,
                    input_name=input_name,
                    target_size=(target_w, target_h),
                    conf_threshold=conf_threshold,
                    iou_threshold=iou_threshold,
                    frame_index=frame_idx,
                )

                total_pre += pre_ms
                total_inf += inf_ms
                total_post += post_ms

                writer.write(annotated)
                if len(frame_dets) > best_count:
                    best_count = len(frame_dets)
                    best_keyframe = annotated

                all_detections.extend(frame_dets)
                frames_processed += 1
                frame_idx += 1
        finally:
            cap.release()
            writer.release()

        if frames_processed == 0:
            raise ValueError("Video contained zero decodable frames.")

        if best_keyframe is not None:
            cv2.imwrite(str(keyframe_output_path), best_keyframe)

        metrics = self._build_metrics(
            model_path=model_path,
            model_source=model_source,
            session=session,
            orig_w=orig_w,
            orig_h=orig_h,
            preprocess_ms=total_pre,
            inference_ms=total_inf,
            postprocess_ms=total_post,
            frames_processed=frames_processed,
        )
        supported_categories = {map_label_to_category(v) for v in labels.values()}
        return all_detections, metrics, (orig_w, orig_h), supported_categories


detector_service = OnnxDetectorService()
