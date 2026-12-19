# pytest cache directory #

This directory contains data from the pytest's cache plugin,
which provides the `--lf` and `--ff` options, as well as the `cache` fixture.

**Do not** commit this to version control.

See [the docs](https://docs.pytest.org/en/stable/how-to/cache.html) for more information.
# Conflict-Aware Adaptive Traffic Signals

Computer vision that protects two-wheeler riders and pedestrians, not just traffic flow.

## Problem Statement

Urban intersections are unsafe for two-wheeler riders and pedestrians. Fixed-time signals cannot react to real traffic, so people are left waiting too long, stranded mid-crossing, or caught by an abrupt red-to-green change. Existing adaptive systems optimise throughput only, and safety for vulnerable road users is not part of their objective.

## Project Description

This project is a software-only prototype of an adaptive signal controller for a four-approach intersection (North, South, East, West). It watches each approach with computer vision, scores how crowded each road is, and gives green time to the busiest approach. On top of that it adds a **Vulnerable Road User (VRU) safety layer** that looks for conflicts between two-wheelers, vehicles and pedestrians and adjusts the signal before they happen.

### How it works

1. **Perception:** YOLOv8n detects cars, buses, trucks, motorcycles and people on each approach, running on CPU.
2. **Density:** detections inside each road's region of interest are weighted by PCU (passenger car units), so a motorcycle counts 0.5 and a bus counts 3. This suits mixed Indian traffic.
3. **Adaptive control:** the controller gives green to the busiest approach and shows a plain-English reason for each decision. A fixed-timer baseline runs alongside it for comparison.
4. **VRU safety layer** (can be switched off with the `SAFETY_LAYER_ENABLED` flag in `src/config.py`):
   - **Crosswalk monitoring:** counts people inside each road's zebra-crossing zone.
   - **Conflict scoring:** estimates Post-Encroachment Time (PET) and time-to-collision between road users and the crosswalk, and combines them into a 0 to 1 risk score per road. It also logs de-duplicated near-miss events.
   - **Filtering flush:** a staggered start when many two-wheelers weave toward the stop line before a phase change.
   - **Pedestrian clearance extension:** holds clearance while people are still crossing, up to a configurable maximum.
   - **Lead Pedestrian Interval:** triggered only when pedestrian density crosses a threshold, and released automatically when the crosswalk clears.
   - **Near-miss feedback:** a near-miss spike makes the controller less aggressive (reward = flow - lambda x near-miss risk). The controller is rule-based; reinforcement learning is future work.
5. **Dashboard:** a Streamlit app shows the four live feeds, the signal table, density charts, class mix and a Safety panel (crosswalk occupancy, risk score, near-miss count and the safety action taken) for adaptive versus fixed.

### Results (simulated scenario)

`python scripts/safety_demo.py` runs a deterministic synthetic scenario (120 steps, 5 seeds) on both controllers and writes `outputs/safety_report.md`.

| Metric | Adaptive | Fixed timer |
|---|---|---|
| Pedestrian clearance violations | 5.4 ± 5.39 | 11.0 ± 0.0 |
| Near-miss count (de-duplicated) | 4.0 ± 0.0 | 4.0 ± 0.0 |
| Mean pedestrian wait (s) | 0.7 ± 0.25 | 0.0 ± 0.0 |
| Safety interventions triggered | 7.8 ± 0.98 | 0.0 ± 0.0 |

The adaptive controller records about half as many clearance violations in this scenario. Near-misses are detected equally for both controllers because the injected tracks do not react to the signal, so **no near-miss reduction is claimed**. Mean pedestrian wait is slightly higher for the adaptive controller in this scenario.

## How to Run

Python 3.10 or newer is required.

```bash
# 1. Clone the repository and open the folder
git clone <your-repo-url>
cd <your-repo-folder>

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 3. Install dependencies
python -m pip install -r requirements.txt

# 4. Run the dashboard
streamlit run app.py
```

Open the address Streamlit prints (usually `http://localhost:8501`), press **Start**, and scroll down to the **VRU Safety (Adaptive vs. Fixed)** panel.

**Demo videos:** the four clips are too large for GitHub, so they are not in this repository. They are in the project zip shared in our submission. To use your own footage, put four clips in `data/videos/` named `north.mp4`, `south.mp4`, `east.mp4` and `west.mp4`, then check them with `python scripts/check_clips.py`. YOLOv8n weights are in `models/yolov8n.pt` (Ultralytics downloads them on first run if missing).

### Other commands

```bash
python -m pytest -q              # run the automated tests
python scripts/safety_demo.py    # run the safety scenario and write outputs/safety_report.md
python scripts/check_clips.py    # count detections in each clip
```

## Project Structure

```
app.py                 Streamlit dashboard
src/config.py          Settings: roads, ROI and crosswalk polygons, PCU weights, timings, safety flag
src/detector.py        YOLOv8n detection
src/counter.py         ROI-filtered counts
src/density.py         PCU load and density
src/pedestrian.py      Crosswalk occupancy, walking speed, surge detection
src/conflict.py        Lateral-offset velocity, filtering flag, PET/TTC, risk score, near-miss log
src/signal_controller.py   Adaptive controller (with safety actions) and fixed-timer baseline
src/explainer.py       Plain-English decision and safety-action reasons
src/simulation.py      Per-step pipeline
src/video_manager.py   Four synchronized, looping video inputs
scripts/               safety_demo.py, check_clips.py
tests/                 Automated tests
outputs/               Safety report and ROI preview
```

## Limitations

- Conflict measures (PET, time-to-collision) use image-plane geometry without a camera homography, so they are approximations rather than real-world distances.
- Results come from a synthetic scenario and recorded stock footage, not field measurements.
- The four clips show different intersections, not four approaches of one intersection.
- No real signal hardware is used.
- Near-miss reduction is not claimed; demonstrating it needs a closed-loop simulation in which vehicles react to the signal.

## Credits

Demo footage is stock video from Pexels and Pixabay under their free licences. See `clips/SOURCES.md` in the project zip for each clip's page and licence.

## Team

Dhanujaa S, Lavanya S, Lavanya S
