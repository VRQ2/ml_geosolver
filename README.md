# Visual Geolocalization (GeoGuessr Solver)

A deep learning system for street-view visual geolocalization built on **OpenStreetView-5M (OSV-5M)**, **Adaptive Uber H3 Geocells**, and **Vision Transformers (CLIP / DINOv2)**.

## Architecture Overview

Instead of direct `(lat, lon)` regression, the task is formulated as **discrete classification over balanced H3 geocells**:
1. **Adaptive H3 Partitioning:** Coarse-to-fine top-down subdivision of H3 hexagons (`min_res -> max_res`) keeps sample density balanced across urban and rural regions.
2. **Leakage-Free Splitting:** Official OSV-5M `test` split is preserved, and `train`/`val` splits are strictly grouped by `sequence` ID so no camera trajectory spans splits.
3. **Models (Roadmap):**
   - *Baseline:* Frozen CLIP / DINOv2 backbone + Linear Probe or FAISS k-NN.
   - *Main:* Fine-tuned ViT (CLIP / StreetCLIP / DINOv2) with H3 classification head, optional LoRA, and top-k weighted centroid inference.
4. **Evaluation Metrics:** Median Haversine Error (km), Threshold Accuracy (`1 km`, `25 km`, `200 km`, `750 km`), and GeoGuessr Score (`5000 * exp(-d / 2000)`).

## Project Structure

```text
geoguessr-solver/
├── configs/
│   ├── data/
│   │   ├── europe.yaml
│   │   └── central_europe.yaml
│   └── model/
│       ├── baseline_clip.yaml
│       └── vit_h3.yaml
├── src/
│   └── geosolver/
│       ├── config.py
│       ├── data/
│       │   ├── h3_cells.py        # Adaptive H3 partitioning & cell_id -> (lat, lon)
│       │   └── osv5m_pipeline.py  # OSV-5M download, filtering, sequence-grouped split
│       ├── evaluation/
│       │   └── metrics.py         # Haversine, Threshold Acc, GeoGuessr Score
│       ├── models/                # Backbone & classification heads
│       └── scripts/
│           └── prepare_data.py    # CLI entrypoint for data preparation
├── tests/
├── pyproject.toml
└── requirements.txt
```

## Quickstart

```bash
# 1. Create virtual environment & install editable package
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"

# 2. Download OSV-5M metadata, filter Europe, and build balanced H3 geocells
geosolver-prepare-data --config configs/data/europe.yaml

# 3. Run unit tests
pytest
```
