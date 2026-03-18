"""
models/detector.py

YOLOv8 inference wrapper.
Produces detections in a unified format for the scene graph builder.
Supports both:
  - Running on raw images (no labels) for inference mode
  - Running on KITTI images to compare with GT labels
"""

import cv2
import numpy as np
import torch
from dataclasses import dataclass
from typing import List, Optional, Tuple
from pathlib import Path


# Map YOLO COCO classes → KITTI-style names we care about
YOLO_TO_KITTI = {
    0:  "Pedestrian",   # person
    1:  "Cyclist",      # bicycle
    2:  "Car",          # car
    3:  "Cyclist",      # motorcycle
    5:  "Bus",          # bus
    7:  "Truck",        # truck
    9:  "Tram",         # traffic light (reuse slot)
    11: "Pedestrian",   # stop sign area
}

HAZARD_CLASSES = {"Pedestrian", "Cyclist", "Car", "Truck", "Bus", "Tram"}


@dataclass
class Detection:
    class_name: str
    confidence: float
    bbox: Tuple[float, float, float, float]   # x1, y1, x2, y2 (pixels)
    bbox_norm: Tuple[float, float, float, float]  # normalized [0,1]

    @property
    def center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    @property
    def center_norm(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_norm
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    @property
    def area_norm(self) -> float:
        x1, y1, x2, y2 = self.bbox_norm
        return (x2 - x1) * (y2 - y1)

    @property
    def depth_estimate(self) -> float:
        """Larger bbox height → closer to camera."""
        x1, y1, x2, y2 = self.bbox_norm
        h = y2 - y1
        return 1.0 / (h + 1e-6)

    @property
    def occlusion_proxy(self) -> float:
        """Use confidence as a soft occlusion proxy — lower conf = more occluded."""
        return 1.0 - self.confidence


class YOLODetector:
    def __init__(self, model_name: str = "yolov8m.pt", conf_threshold: float = 0.35, device: str = "auto"):
        from ultralytics import YOLO

        self.conf_threshold = conf_threshold
        self.device = device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")

        print(f"Loading YOLOv8 ({model_name}) on {self.device}...")
        self.model = YOLO(model_name)
        self.model.to(self.device)
        print("YOLOv8 loaded.")

    def detect(self, image: np.ndarray) -> List[Detection]:
        """
        Run inference on a single image (H, W, 3) RGB numpy array.
        Returns list of Detection objects for hazard-relevant classes only.
        """
        h, w = image.shape[:2]
        results = self.model(image, conf=self.conf_threshold, verbose=False)
        detections = []

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for box in boxes:
                cls_id = int(box.cls[0].item())
                if cls_id not in YOLO_TO_KITTI:
                    continue

                class_name = YOLO_TO_KITTI[cls_id]
                if class_name not in HAZARD_CLASSES:
                    continue

                conf = float(box.conf[0].item())
                x1, y1, x2, y2 = box.xyxy[0].tolist()

                det = Detection(
                    class_name=class_name,
                    confidence=conf,
                    bbox=(x1, y1, x2, y2),
                    bbox_norm=(x1/w, y1/h, x2/w, y2/h)
                )
                detections.append(det)

        return detections

    def detect_batch(self, images: List[np.ndarray]) -> List[List[Detection]]:
        """Batch inference for efficiency."""
        return [self.detect(img) for img in images]

    def annotate(self, image: np.ndarray, detections: List[Detection]) -> np.ndarray:
        """Draw bounding boxes on image, return annotated copy."""
        COLOR_MAP = {
            "Car": (0, 100, 255),
            "Truck": (0, 50, 200),
            "Bus": (0, 0, 200),
            "Pedestrian": (255, 50, 50),
            "Cyclist": (255, 165, 0),
            "Tram": (148, 0, 211),
        }
        img = image.copy()
        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det.bbox]
            color = COLOR_MAP.get(det.class_name, (0, 255, 0))
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            label = f"{det.class_name} {det.confidence:.2f}"
            cv2.putText(img, label, (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        return img
