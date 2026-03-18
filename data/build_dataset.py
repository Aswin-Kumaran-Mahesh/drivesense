"""
data/build_dataset.py

Run this ONCE to:
  1. Load KITTI images
  2. Run YOLOv8 inference on each frame
  3. Build scene graphs
  4. Save as .pt files for GNN training

Usage:
    python data/build_dataset.py --kitti_root ./data/kitti --output ./data/graphs --max_samples 500
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import torch
from pathlib import Path
from tqdm import tqdm

from data.kitti_loader import KITTIDataset
from models.detector import YOLODetector
from graphs.scene_graph import build_scene_graph, graph_summary


def build_dataset(kitti_root: str, output_dir: str, max_samples: int = None, split: str = "train"):
    output_path = Path(output_dir) / split
    output_path.mkdir(parents=True, exist_ok=True)

    dataset = KITTIDataset(kitti_root, split=split, max_samples=max_samples)
    detector = YOLODetector(model_name="yolov8m.pt", conf_threshold=0.35)

    label_counts = {0: 0, 1: 0, 2: 0}
    skipped = 0

    print(f"\nBuilding {split} scene graphs...")
    for idx in tqdm(range(len(dataset))):
        try:
            image, gt_objects, sample_id = dataset.get_sample(idx)

            # Run YOLO (not GT labels — we want real inference)
            detections = detector.detect(image)

            if len(detections) == 0:
                skipped += 1
                continue

            # Build graph (label auto-assigned from detection positions)
            graph = build_scene_graph(detections, frame_id=sample_id)
            label_counts[graph.y.item()] += 1

            # Save
            save_path = output_path / f"{sample_id}.pt"
            torch.save(graph, str(save_path))

        except Exception as e:
            print(f"Error on sample {idx}: {e}")
            skipped += 1
            continue

    print(f"\nDone. Saved to {output_path}")
    print(f"Label distribution: SAFE={label_counts[0]} | CAUTION={label_counts[1]} | DANGER={label_counts[2]}")
    print(f"Skipped: {skipped} frames (no detections)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--kitti_root",   type=str, default="./data/kitti")
    parser.add_argument("--output",       type=str, default="./data/graphs")
    parser.add_argument("--max_samples",  type=int, default=None)
    parser.add_argument("--split",        type=str, default="train", choices=["train", "val"])
    args = parser.parse_args()

    build_dataset(
        kitti_root=args.kitti_root,
        output_dir=args.output,
        max_samples=args.max_samples,
        split=args.split
    )
