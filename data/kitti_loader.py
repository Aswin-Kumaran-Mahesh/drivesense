"""
data/kitti_loader.py

Handles loading KITTI object detection dataset.
KITTI structure expected:
    data/kitti/
        images/        ← .png frames
        labels/        ← .txt files (KITTI format)
        calib/         ← calibration files (optional, for 3D)

Download: http://www.cvlibs.net/datasets/kitti/eval_object.php
Or use the 2D subset which is smaller (~12GB images + labels)
"""

import os
import cv2
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple, Optional


# KITTI class names
KITTI_CLASSES = [
    "Car", "Van", "Truck", "Pedestrian",
    "Person_sitting", "Cyclist", "Tram", "Misc", "DontCare"
]

# Simplified class groupings for hazard reasoning
HAZARD_RELEVANT = {"Pedestrian", "Cyclist", "Car", "Van", "Truck", "Tram"}


@dataclass
class KITTIObject:
    class_name: str
    truncated: float      # 0=non-truncated, 1=truncated
    occluded: int         # 0=visible, 1=partly, 2=fully, 3=unknown
    alpha: float          # observation angle
    bbox: Tuple[float, float, float, float]   # x1, y1, x2, y2
    dimensions: Tuple[float, float, float]    # h, w, l (3D)
    location: Tuple[float, float, float]      # x, y, z in camera coords
    rotation_y: float

    @property
    def center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return (x2 - x1) * (y2 - y1)

    @property
    def depth_estimate(self) -> float:
        """Rough depth from bbox height — larger = closer."""
        x1, y1, x2, y2 = self.bbox
        h = y2 - y1
        return 1.0 / (h + 1e-6) * 1000  # inverse height heuristic


def parse_kitti_label(label_path: str) -> List[KITTIObject]:
    """Parse a single KITTI label file into a list of KITTIObjects."""
    objects = []
    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 15:
                continue
            class_name = parts[0]
            if class_name == "DontCare":
                continue
            obj = KITTIObject(
                class_name=class_name,
                truncated=float(parts[1]),
                occluded=int(parts[2]),
                alpha=float(parts[3]),
                bbox=(float(parts[4]), float(parts[5]),
                      float(parts[6]), float(parts[7])),
                dimensions=(float(parts[8]), float(parts[9]), float(parts[10])),
                location=(float(parts[11]), float(parts[12]), float(parts[13])),
                rotation_y=float(parts[14])
            )
            objects.append(obj)
    return objects


class KITTIDataset:
    def __init__(self, root: str, split: str = "train", max_samples: Optional[int] = None):
        """
        Args:
            root: path to kitti/ directory
            split: 'train' or 'val'
            max_samples: limit dataset size (useful for dev)
        """
        self.root = Path(root)
        self.image_dir = self.root / "images"
        self.label_dir = self.root / "labels"

        # Get all sample IDs
        label_files = sorted(self.label_dir.glob("*.txt"))
        self.sample_ids = [f.stem for f in label_files]

        if max_samples:
            self.sample_ids = self.sample_ids[:max_samples]

        # Train/val split (80/20)
        split_idx = int(len(self.sample_ids) * 0.8)
        if split == "train":
            self.sample_ids = self.sample_ids[:split_idx]
        else:
            self.sample_ids = self.sample_ids[split_idx:]

        print(f"KITTIDataset [{split}]: {len(self.sample_ids)} samples")

    def __len__(self):
        return len(self.sample_ids)

    def get_sample(self, idx: int):
        sample_id = self.sample_ids[idx]
        img_path = self.image_dir / f"{sample_id}.png"

        # Try jpg if png not found
        if not img_path.exists():
            img_path = self.image_dir / f"{sample_id}.jpg"

        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        label_path = self.label_dir / f"{sample_id}.txt"
        objects = parse_kitti_label(str(label_path))

        return image, objects, sample_id

    def __iter__(self):
        for i in range(len(self)):
            yield self.get_sample(i)


def visualize_sample(image: np.ndarray, objects: List[KITTIObject], save_path: Optional[str] = None):
    """Draw bounding boxes on image for debugging."""
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    COLOR_MAP = {
        "Car": "blue", "Van": "cyan", "Truck": "navy",
        "Pedestrian": "red", "Cyclist": "orange",
        "Person_sitting": "pink", "Tram": "purple"
    }

    fig, ax = plt.subplots(1, figsize=(14, 5))
    ax.imshow(image)

    for obj in objects:
        x1, y1, x2, y2 = obj.bbox
        color = COLOR_MAP.get(obj.class_name, "green")
        rect = patches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1,
            linewidth=2, edgecolor=color, facecolor="none"
        )
        ax.add_patch(rect)
        ax.text(x1, y1 - 5, f"{obj.class_name} (occ:{obj.occluded})",
                color=color, fontsize=8, fontweight="bold")

    ax.axis("off")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved to {save_path}")
    else:
        plt.show()
    plt.close()
