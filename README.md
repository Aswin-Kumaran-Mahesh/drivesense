# DriveSense — Real-time Scene Graph Hazard Reasoning

> Autonomous driving safety system that builds scene graphs from camera frames and uses a Graph Attention Network (GAT) to reason about hazard levels in real time.

---

## Architecture

```
Camera Frame
     ↓
YOLOv8 (object detection)
     ↓
Scene Graph Builder
(objects = nodes, spatial relations = edges)
     ↓
GAT / GraphSAGE
(graph-level hazard classification)
     ↓
LangGraph Agent
(natural language explanation)
     ↓
FastAPI + Docker
(production inference API)
```

---

## Hazard Labels

| Label | Class | Meaning |
|-------|-------|---------|
| 0 | SAFE | No nearby objects, clear path |
| 1 | CAUTION | Multiple objects nearby or moderate density |
| 2 | DANGER | Pedestrian/cyclist in path or objects very close |

---

## Setup

```bash
pip install -r requirements.txt
```

## Week 1 — Test the pipeline

```bash
python test_week1.py
```

## Build dataset (requires KITTI)

Download KITTI 2D Object Detection dataset from:
http://www.cvlibs.net/datasets/kitti/eval_object.php

Place files as:
```
data/kitti/
    images/   ← .png frames
    labels/   ← .txt label files
```

Then run:
```bash
python data/build_dataset.py --kitti_root ./data/kitti --output ./data/graphs
```

---

## Project Structure

```
drivesense/
├── data/
│   ├── kitti_loader.py     ← KITTI dataset reader
│   └── build_dataset.py    ← YOLO → scene graph pipeline
├── models/
│   ├── detector.py         ← YOLOv8 wrapper
│   └── gnn.py              ← GAT model (Week 2)
├── graphs/
│   └── scene_graph.py      ← PyG scene graph builder
├── api/
│   └── main.py             ← FastAPI app (Week 4)
├── utils/
├── test_week1.py
└── requirements.txt
```

---

## Roadmap

- [x] Week 1 — YOLOv8 inference + scene graph construction
- [ ] Week 2 — GAT training on KITTI scene graphs
- [ ] Week 3 — LangGraph explanation agent
- [ ] Week 4 — FastAPI + Docker + HuggingFace Spaces demo
