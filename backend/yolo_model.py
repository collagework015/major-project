"""
YOLO Vision Model — wraps Ultralytics YOLO for aerial human detection.

Provides:
  - load(): load trained or pretrained weights
  - detect(image): single-frame detection → {human_detected, confidence, bounding_boxes}
  - detect_multi_frame(frames): multi-frame majority voting validation
"""
from __future__ import annotations

import os
import logging
from typing import Dict, List, Optional, Any
from collections import deque

import numpy as np

import config as C

logger = logging.getLogger(__name__)


class YOLOVisionModel:
    """YOLO-based human detection model for Drone 2 (Verifier).

    Falls back to pretrained COCO model if custom weights unavailable.
    """

    def __init__(self, weights_path: str = C.YOLO_WEIGHTS_PATH) -> None:
        self.model = None
        self._ready: bool = False
        self.weights_path = weights_path
        self._multi_frame_buffer: deque = deque(maxlen=C.MULTI_FRAME_WINDOW)

        self._load(weights_path)

    # ── Loading ───────────────────────────────────────────────────────────

    def _load(self, path: str) -> None:
        """Load YOLO model — custom weights first, fallback to pretrained."""
        try:
            from ultralytics import YOLO

            if os.path.exists(path):
                logger.info("Loading custom YOLO weights: %s", path)
                self.model = YOLO(path)
                self._ready = True
            else:
                # Use pretrained model (YOLOv5n, good at detecting people)
                logger.info("Custom weights not found. Loading pretrained %s", C.YOLO_PRETRAINED)
                self.model = YOLO(C.YOLO_PRETRAINED)
                self._ready = True

        except ImportError:
            logger.warning("ultralytics not installed — YOLO vision disabled")
            self._ready = False
        except Exception as e:
            logger.warning("YOLO model load failed: %s", e)
            self._ready = False

    @property
    def is_ready(self) -> bool:
        return self._ready

    # ── Single-Frame Detection ────────────────────────────────────────────

    def detect(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Run YOLO inference on a single image.

        Parameters
        ----------
        image : (H, W, 3) uint8 RGB or BGR numpy array

        Returns
        -------
        dict with:
            human_detected : bool
            confidence     : float ∈ [0, 1]
            bounding_boxes : list of [x1, y1, x2, y2, conf]
            n_persons      : int
        """
        if not self._ready or self.model is None:
            return {
                "human_detected": False,
                "confidence": 0.0,
                "bounding_boxes": [],
                "n_persons": 0,
            }

        try:
            results = self.model(
                image,
                conf=C.YOLO_CONFIDENCE_THRESHOLD,
                imgsz=C.YOLO_IMG_SIZE,
                verbose=False,
                classes=[0],  # class 0 = person in COCO
            )

            boxes = []
            max_conf = 0.0
            n_persons = 0

            for result in results:
                for box in result.boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    if cls_id == 0:  # person class
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        boxes.append([x1, y1, x2, y2, conf])
                        max_conf = max(max_conf, conf)
                        n_persons += 1

            detected = n_persons > 0

            return {
                "human_detected": detected,
                "confidence": round(max_conf, 4),
                "bounding_boxes": boxes,
                "n_persons": n_persons,
            }

        except Exception as e:
            logger.debug("YOLO detection error: %s", e)
            return {
                "human_detected": False,
                "confidence": 0.0,
                "bounding_boxes": [],
                "n_persons": 0,
            }

    # ── Multi-Frame Validation ────────────────────────────────────────────

    def detect_multi_frame(self, frames: List[np.ndarray]) -> Dict[str, Any]:
        """
        Multi-frame validation: run detection on multiple frames and require
        majority (MULTI_FRAME_THRESHOLD out of MULTI_FRAME_WINDOW) positive
        detections to confirm.

        Returns
        -------
        dict with:
            confirmed      : bool (True if multi-frame validated)
            confidence     : float (average confidence across positive frames)
            n_positive     : int (number of frames with detection)
            n_total        : int (total frames evaluated)
            detections     : list of per-frame results
        """
        if not frames:
            return {
                "confirmed": False,
                "confidence": 0.0,
                "n_positive": 0,
                "n_total": 0,
                "detections": [],
            }

        detections = []
        for frame in frames:
            det = self.detect(frame)
            detections.append(det)

        n_positive = sum(1 for d in detections if d["human_detected"])
        avg_conf = 0.0
        if n_positive > 0:
            avg_conf = sum(d["confidence"] for d in detections if d["human_detected"]) / n_positive

        confirmed = n_positive >= C.MULTI_FRAME_THRESHOLD

        return {
            "confirmed": confirmed,
            "confidence": round(avg_conf, 4),
            "n_positive": n_positive,
            "n_total": len(frames),
            "detections": detections,
        }

    # ── Buffer-based Validation ───────────────────────────────────────────

    def push_frame_result(self, detection: Dict[str, Any]) -> bool:
        """
        Push a single detection result into the rolling multi-frame buffer.
        Returns True if the buffer currently shows a confirmed detection.
        """
        self._multi_frame_buffer.append(detection)
        n_positive = sum(1 for d in self._multi_frame_buffer if d.get("human_detected", False))
        return n_positive >= C.MULTI_FRAME_THRESHOLD

    def buffer_confidence(self) -> float:
        """Average confidence of positive detections in buffer."""
        positives = [d["confidence"] for d in self._multi_frame_buffer if d.get("human_detected", False)]
        return sum(positives) / len(positives) if positives else 0.0

    def reset_buffer(self) -> None:
        """Clear the multi-frame buffer."""
        self._multi_frame_buffer.clear()
