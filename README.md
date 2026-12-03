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

