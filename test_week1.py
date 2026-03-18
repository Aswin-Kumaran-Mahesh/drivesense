"""
test_week1.py

Sanity check for Week 1 pipeline.
Run this WITHOUT KITTI — uses a synthetic frame to verify
the full pipeline (YOLO → scene graph → PyG Data) works end to end.

Usage:
    python test_week1.py
"""

import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
import torch

def test_pipeline():
    print("=" * 55)
    print("DriveSense - Week 1 Pipeline Test")
    print("=" * 55)

    # ── 1. Synthetic frame ─────────────────────────────────
    print("\n[1/4] Creating synthetic test frame...")
    frame = np.zeros((375, 1242, 3), dtype=np.uint8)
    frame[:] = (70, 70, 70)  # grey road

    # Fake sky
    frame[:100] = (135, 206, 235)

    # Add some colored rectangles to simulate cars
    cv2.rectangle(frame, (300, 150), (500, 280), (0, 0, 200), -1)    # blue car
    cv2.rectangle(frame, (700, 160), (850, 270), (200, 0, 0), -1)    # red car
    cv2.rectangle(frame, (580, 200), (620, 310), (255, 50, 50), -1)  # pedestrian
    print("  Synthetic frame: (375, 1242, 3)")

    # ── 2. YOLO Detection ──────────────────────────────────
    print("\n[2/4] Running YOLOv8 on synthetic frame...")
    from models.detector import YOLODetector, Detection
    detector = YOLODetector(model_name="yolov8n.pt", conf_threshold=0.25)
    detections = detector.detect(frame)
    print(f"  Detected {len(detections)} objects")
    for d in detections:
        print(f"    {d.class_name} conf={d.confidence:.2f} center={d.center_norm}")

    # ── 3. Inject mock detections if YOLO finds nothing ────
    # (synthetic frame won't fool YOLO, but the pipeline should work)
    if len(detections) == 0:
        print("  No real detections on synthetic frame (expected).")
        print("  Injecting mock detections to test graph builder...")
        detections = [
            Detection("Car",        0.91, (300,150,500,280), (0.24,0.40,0.40,0.75)),
            Detection("Car",        0.85, (700,160,850,270), (0.56,0.43,0.68,0.72)),
            Detection("Pedestrian", 0.78, (580,200,620,310), (0.47,0.53,0.50,0.83)),
        ]

    # ── 4. Build Scene Graph ───────────────────────────────
    print("\n[3/4] Building scene graph...")
    from graphs.scene_graph import build_scene_graph, graph_summary, NODE_FEATURE_DIM, EDGE_FEATURE_DIM
    graph = build_scene_graph(detections, frame_id="test_frame_001")

    print(f"  {graph_summary(graph)}")
    print(f"  x.shape:          {graph.x.shape}           (expected: [N, {NODE_FEATURE_DIM}])")
    print(f"  edge_index.shape: {graph.edge_index.shape}  (expected: [2, N*(N-1)])")
    print(f"  edge_attr.shape:  {graph.edge_attr.shape}   (expected: [N*(N-1), {EDGE_FEATURE_DIM}])")
    print(f"  y:                {graph.y}                 (hazard label)")

    # ── 5. Assertions ──────────────────────────────────────
    n = len(detections)
    assert graph.x.shape      == (n, NODE_FEATURE_DIM),        f"Node feature shape mismatch"
    assert graph.edge_index.shape[0] == 2,                      f"Edge index shape mismatch"
    assert graph.edge_attr.shape[1]  == EDGE_FEATURE_DIM,      f"Edge feature dim mismatch"
    assert graph.edge_index.shape[1] == n * (n - 1),           f"Expected {n*(n-1)} directed edges"
    assert graph.y.item() in [0, 1, 2],                        f"Invalid label"

    print("\n[4/4] All assertions passed.")
    print("\n" + "=" * 55)
    print("Week 1 pipeline is working correctly.")
    print("Next step: download KITTI and run data/build_dataset.py")
    print("=" * 55)


if __name__ == "__main__":
    test_pipeline()
