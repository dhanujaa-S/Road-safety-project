# AI-Based Adaptive Traffic Management System (Indian Urban Intersection)

A software-only AI/ML traffic signal control simulation built with **Python**, **YOLOv8**, **OpenCV**, and **Streamlit**, tailored for heterogeneous Indian city traffic using IRC-inspired **Passenger Car Unit (PCU)** density weighting.

## Architecture

- `src/config.py`: Road approaches (`North`, `South`, `East`, `West`), COCO-to-Indian vehicle class mappings, PCU weights, normalized ROI polygons, and timing configs.
- `src/video_manager.py`: Downloads publicly available sample traffic videos and streams synchronized, looping 4-road OpenCV feeds.
- `src/detector.py`: Batched YOLOv8 (`yolov8n.pt`) inference and OpenCV HUD/bounding-box rendering.
- `src/counter.py`: ROI polygon filtering using each vehicle's road-contact anchor point (`bottom-center`).
- `src/density.py`: PCU-weighted road load, EMA smoothing, and congestion classification (`LOW`, `MODERATE`, `HIGH`, `CRITICAL`).
- `src/signal_controller.py`: `GREEN → YELLOW → ALL_RED` adaptive state machine with density-proportional green timing, anti-starvation aging, and a parallel fixed-timer baseline.
- `src/simulation.py`: Orchestration engine combining all modules.
- `src/pedestrian.py`: Crosswalk occupancy, normalized walking speed, and arrival surge detection (COCO class 0).
- `src/conflict.py`: Two-wheeler filtering detection, image-plane PET/TTC approximations, per-road risk score, and near-miss log.
- `src/explainer.py`: Plain-English explanations for VRU safety actions.
- `app.py`: Interactive Streamlit dashboard including the VRU Safety panel.

## VRU Safety Layer (`SAFETY_LAYER_ENABLED`)

When `SAFETY_LAYER_ENABLED = True` in `src/config.py`, the adaptive controller adds:
- **Filtering flush**: short staggered start before phase changes when two-wheelers weave near the stop line.
- **Pedestrian clearance extension**: holds `ALL_RED` while the crosswalk is occupied or surging, up to `max_clearance_extension_sec`.
- **Lead Pedestrian Interval (LPI)**: gives pedestrians a head start when crosswalk density exceeds `pedestrian_lpi_density_threshold`, restoring automatically once clear.
- **Near-miss feedback**: reduces phase-switch aggressiveness using `reward = flow - lambda * near_miss_risk`.

## Setup & Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

Run the deterministic VRU safety demo (writes `outputs/safety_report.md`):

```bash
python scripts/safety_demo.py
```

## Run Tests

```bash
python -m pytest -v
```

## Demo Clip Sources

See [`clips/SOURCES.md`](clips/SOURCES.md) for full details:
- `north.mp4` (`clips/a.mp4`): *Busy Indian intersection Video* — Pixabay Content License
- `south.mp4` (`clips/b.mp4`): *Busy Urban Intersection with Traffic and Pedestrians* — Pexels License
- `east.mp4` (`clips/c.mp4`): *Busy Urban Intersection with Diverse Traffic* — Pexels License
- `west.mp4` (`clips/d.mp4`): *Aerial View of Ho Chi Minh City Intersection* — Pexels License

## Latest Synthetic Safety Report (`outputs/safety_report.md`)

Across 5 fixed seeds (`[0, 1, 2, 3, 4]`, 120 steps/seed, `dt=1.0s`):
- **Near-miss count (de-duplicated)**: `4.0 ± 0.0` (Adaptive) vs `4.0 ± 0.0` (Fixed)
- **Pedestrian clearance violations**: `5.4 ± 5.39` (Adaptive) vs `11.0 ± 0.0` (Fixed)
- **Mean pedestrian wait (s)**: `0.7 ± 0.25` (Adaptive) vs `0.0 ± 0.0` (Fixed) — adaptive adds about 0.7 s mean pedestrian wait in the synthetic scenario.
- **Safety interventions triggered**: `7.8 ± 0.98` (Adaptive) vs `0.0 ± 0.0` (Fixed)

## Limitations

- **Image-plane approximation**: PET, TTC, and lateral-offset velocities are computed in normalized image-plane coordinates without camera-to-ground homography calibration.
- **Synthetic scenario results**: The comparison metrics in `outputs/safety_report.md` come from a synthetic track scenario, not field measurements.
- **Non-reactive injected tracks**: Near-miss counts are identical (`4.0 ± 0.0`) for both controllers because the injected synthetic tracks do not react to signal state changes; therefore, no near-miss reduction is claimed.
- **Software-only simulation**: No real traffic signal controller hardware is connected.
- **Stock footage**: The 4 demo clips are free-licence stock videos rather than live intersection camera feeds.
