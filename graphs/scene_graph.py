"""
graphs/scene_graph.py

Builds a PyTorch Geometric scene graph from detections.

Nodes  = detected objects
Edges  = spatial relationships between every pair of objects

Node features (per object):
  [0]   class_id          (one-hot encoded, 6 classes)
  [6]   confidence
  [7]   center_x (norm)
  [8]   center_y (norm)
  [9]   area (norm)
  [10]  depth_estimate
  [11]  occlusion_proxy
  → total: 12 features

Edge features (per pair):
  [0]   delta_x            (cx_j - cx_i)
  [1]   delta_y            (cy_j - cy_i)
  [2]   euclidean_distance
  [3]   rel_depth_diff     (depth_i - depth_j)
  [4]   area_ratio         (area_j / area_i)
  [5]   is_left_of         (binary)
  [6]   is_right_of        (binary)
  [7]   is_above           (binary)
  [8]   is_below           (binary)
  [9]   is_close           (binary, dist < 0.25)
  [10]  is_very_close      (binary, dist < 0.12)
  → total: 11 features

Graph label (for training):
  0 = safe
  1 = caution
  2 = danger
"""

import torch
import numpy as np
from torch_geometric.data import Data
from typing import List, Tuple, Optional
from models.detector import Detection


# ── Class encoding ─────────────────────────────────────────────
CLASS_LIST = ["Car", "Truck", "Bus", "Pedestrian", "Cyclist", "Tram"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_LIST)}
NUM_CLASSES = len(CLASS_LIST)

NODE_FEATURE_DIM = NUM_CLASSES + 6   # 12
EDGE_FEATURE_DIM = 11


def encode_class(class_name: str) -> List[float]:
    """One-hot encode object class."""
    vec = [0.0] * NUM_CLASSES
    idx = CLASS_TO_IDX.get(class_name, 0)
    vec[idx] = 1.0
    return vec


def build_node_features(detections: List[Detection]) -> torch.Tensor:
    """
    Build node feature matrix [N, 12].
    """
    features = []
    for det in detections:
        cx, cy = det.center_norm
        one_hot = encode_class(det.class_name)
        node_feat = one_hot + [
            det.confidence,
            cx,
            cy,
            det.area_norm,
            min(det.depth_estimate, 10.0) / 10.0,   # clip + normalize
            det.occlusion_proxy,
        ]
        features.append(node_feat)

    if not features:
        return torch.zeros((0, NODE_FEATURE_DIM), dtype=torch.float)

    return torch.tensor(features, dtype=torch.float)


def build_edges(detections: List[Detection]) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build fully-connected directed edges between all node pairs.
    Returns edge_index [2, E] and edge_attr [E, 11].
    """
    n = len(detections)
    if n < 2:
        return (
            torch.zeros((2, 0), dtype=torch.long),
            torch.zeros((0, EDGE_FEATURE_DIM), dtype=torch.float)
        )

    edge_index = []
    edge_attr = []

    for i in range(n):
        for j in range(n):
            if i == j:
                continue

            di = detections[i]
            dj = detections[j]

            cxi, cyi = di.center_norm
            cxj, cyj = dj.center_norm

            dx = cxj - cxi
            dy = cyj - cyi
            dist = np.sqrt(dx**2 + dy**2)

            depth_diff = di.depth_estimate - dj.depth_estimate
            area_ratio = (dj.area_norm + 1e-6) / (di.area_norm + 1e-6)

            # Spatial relation flags
            is_left  = 1.0 if dx < -0.05 else 0.0
            is_right = 1.0 if dx >  0.05 else 0.0
            is_above = 1.0 if dy < -0.05 else 0.0
            is_below = 1.0 if dy >  0.05 else 0.0
            is_close      = 1.0 if dist < 0.25 else 0.0
            is_very_close = 1.0 if dist < 0.12 else 0.0

            edge_feat = [
                dx, dy,
                float(dist),
                float(np.clip(depth_diff / 10.0, -1, 1)),
                float(np.clip(area_ratio, 0, 5) / 5.0),
                is_left, is_right, is_above, is_below,
                is_close, is_very_close
            ]

            edge_index.append([i, j])
            edge_attr.append(edge_feat)

    edge_index_t = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    edge_attr_t  = torch.tensor(edge_attr,  dtype=torch.float)

    return edge_index_t, edge_attr_t


def assign_hazard_label(detections: List[Detection]) -> int:
    """
    Rule-based label assignment for training data generation.
    In real deployment, GNN output replaces this.

    Rules:
      danger  (2): pedestrian/cyclist very close, or 3+ objects very close
      caution (1): pedestrian/cyclist present, or 2+ objects close
      safe    (0): only distant vehicles
    """
    if not detections:
        return 0  # safe — empty scene

    vulnerable = {"Pedestrian", "Cyclist"}
    close_threshold = 0.20
    very_close_threshold = 0.10

    # Estimate "ego vehicle" position (bottom-center of image)
    ego = (0.5, 1.0)

    very_close_count = 0
    close_vuln_count = 0
    close_any_count  = 0

    for det in detections:
        cx, cy = det.center_norm
        dist_to_ego = np.sqrt((cx - ego[0])**2 + (cy - ego[1])**2)

        if dist_to_ego < very_close_threshold:
            very_close_count += 1

        if dist_to_ego < close_threshold:
            close_any_count += 1
            if det.class_name in vulnerable:
                close_vuln_count += 1

def assign_hazard_label(detections: List[Detection]) -> int:
    if not detections:
        return 0

    vulnerable = {"Pedestrian", "Cyclist"}
    danger_count = 0
    caution_count = 0

    for det in detections:
        x1, y1, x2, y2 = det.bbox_norm
        area = det.area_norm
        bottom_y = y2
        is_large      = area > 0.05
        is_very_large = area > 0.12
        is_low        = bottom_y > 0.6

        if det.class_name in vulnerable and (is_large or is_low):
            danger_count += 1
        elif is_very_large:
            danger_count += 1
        elif is_large or is_low:
            caution_count += 1

    if danger_count >= 1:
        return 2
    elif caution_count >= 1 or len(detections) >= 3:
        return 1
    else:
        return 0


def build_scene_graph(
    detections: List[Detection],
    label: Optional[int] = None,
    frame_id: Optional[str] = None
) -> Data:
    """
    Main function: convert detections → PyG Data object.

    Args:
        detections: list of Detection objects from YOLODetector
        label: ground truth hazard label (0/1/2). If None, auto-assigned.
        frame_id: optional string identifier for the frame

    Returns:
        torch_geometric.data.Data with:
            x           [N, 12]    node features
            edge_index  [2, E]     edge connectivity
            edge_attr   [E, 11]    edge features
            y           [1]        hazard label
            num_nodes   int
    """
    if not detections:
        # Return empty graph with safe label
        return Data(
            x=torch.zeros((1, NODE_FEATURE_DIM), dtype=torch.float),
            edge_index=torch.zeros((2, 0), dtype=torch.long),
            edge_attr=torch.zeros((0, EDGE_FEATURE_DIM), dtype=torch.float),
            y=torch.tensor([0], dtype=torch.long),
            num_nodes=1
        )

    x = build_node_features(detections)
    edge_index, edge_attr = build_edges(detections)

    if label is None:
        label = assign_hazard_label(detections)

    graph = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=torch.tensor([label], dtype=torch.long),
        num_nodes=len(detections)
    )

    if frame_id is not None:
        graph.frame_id = frame_id

    return graph


def graph_summary(graph: Data) -> str:
    label_names = {0: "SAFE", 1: "CAUTION", 2: "DANGER"}
    label = graph.y.item()
    return (
        f"Nodes: {graph.num_nodes} | "
        f"Edges: {graph.edge_index.shape[1]} | "
        f"Label: {label_names[label]} ({label})"
    )
