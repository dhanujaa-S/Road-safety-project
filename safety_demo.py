"""Deterministic synthetic VRU safety demo comparing Adaptive vs. Fixed controllers."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import BASE_DIR, DEFAULT_FRAME_SIZE, ROADS, SafetyConfig, SignalConfig
from src.conflict import ConflictAnalyzer, TrackState
from src.density import RoadDensityReport
from src.detector import Detection
from src.pedestrian import PedestrianAnalyzer
from src.signal_controller import AdaptiveSignalController


def _make_density_reports(step_idx: int, rng: np.random.Generator) -> Dict[str, RoadDensityReport]:
    """Create synthetic PCU density reports."""
    reports: Dict[str, RoadDensityReport] = {}
    for i, road in enumerate(ROADS):
        pcu = float(6.0 + 3.0 * ((step_idx + i) % 3) + rng.uniform(0.0, 2.0))
        norm = min(1.0, pcu / 18.0)
        reports[road] = RoadDensityReport(
            road_name=road,
            raw_vehicle_count=int(pcu),
            raw_pcu=pcu,
            smoothed_pcu=pcu,
            normalized_density=norm,
            density_percent=round(norm * 100.0, 1),
            congestion_level="MODERATE" if norm < 0.6 else "HIGH",
            class_counts={"car": int(pcu // 2), "motorcycle": int(pcu - pcu // 2)},
        )
    return reports


def _make_synthetic_persons(step_idx: int, rng: np.random.Generator) -> Dict[str, List[Detection]]:
    """Inject pedestrian detections in crosswalks."""
    w, h = DEFAULT_FRAME_SIZE
    persons: Dict[str, List[Detection]] = {r: [] for r in ROADS}
    if 8 <= (step_idx % 30) <= 18:
        count = int(rng.integers(3, 6))
        for p in range(count):
            cx = int((0.25 + 0.12 * p) * w)
            cy = int(0.80 * h)
            persons["North"].append(
                Detection(
                    bbox=(cx - 10, cy - 30, cx + 10, cy),
                    class_id=0,
                    class_name="person",
                    confidence=0.9,
                    anchor_point=(cx, cy),
                )
            )
    if 15 <= (step_idx % 30) <= 22:
        count = int(rng.integers(2, 5))
        for p in range(count):
            cx = int((0.30 + 0.15 * p) * w)
            cy = int(0.82 * h)
            persons["East"].append(
                Detection(
                    bbox=(cx - 10, cy - 30, cx + 10, cy),
                    class_id=0,
                    class_name="person",
                    confidence=0.88,
                    anchor_point=(cx, cy),
                )
            )
    return persons


def _make_synthetic_tracks(step_idx: int, rng: np.random.Generator) -> Dict[str, List[TrackState]]:
    """Inject two-wheeler filtering and approach tracks."""
    w, h = DEFAULT_FRAME_SIZE
    tracks: Dict[str, List[TrackState]] = {r: [] for r in ROADS}
    lat_shift = (0.12 if step_idx % 2 == 0 else -0.12) + float(rng.uniform(-0.02, 0.02))
    for tid in (101, 102):
        x = int((0.40 + 0.10 * (tid - 101) + lat_shift) * w)
        y = int((0.62 + 0.04 * (step_idx % 5)) * h)
        tracks["North"].append(
            TrackState(track_id=tid, class_name="motorcycle", anchor_point=(x, y))
        )
    return tracks


def run_demo(seed: int = 0, num_steps: int = 120, dt_sec: float = 1.0) -> Dict[str, float]:
    """Run synthetic comparison for a given random seed and return summary metrics."""
    rng = np.random.default_rng(seed)
    safety_cfg = SafetyConfig(enabled=True)
    signal_cfg = SignalConfig()

    ped_analyzer = PedestrianAnalyzer(safety_cfg)
    adaptive_conflict = ConflictAnalyzer(safety_cfg)
    fixed_conflict = ConflictAnalyzer(safety_cfg)
    controller = AdaptiveSignalController(signal_cfg, safety_cfg)

    adaptive_violations = 0
    fixed_violations = 0
    adaptive_arrival_t: Dict[str, float | None] = {r: None for r in ROADS}
    fixed_arrival_t: Dict[str, float | None] = {r: None for r in ROADS}
    adaptive_ped_waits: List[float] = []
    fixed_ped_waits: List[float] = []
    safety_interventions = 0

    for step_idx in range(num_steps):
        t_sec = step_idx * dt_sec
        density_reports = _make_density_reports(step_idx, rng)
        persons = _make_synthetic_persons(step_idx, rng)
        tracks = _make_synthetic_tracks(step_idx, rng)

        ped_metrics = ped_analyzer.update(persons, dt_sec=dt_sec)
        ped_occ = {r: m.occupancy for r, m in ped_metrics.items()}

        # Both controllers evaluated with the exact same conflict function & tracks
        conf_adaptive = adaptive_conflict.update(
            tracks, ped_occ, timestamp_sec=t_sec, dt_sec=dt_sec
        )
        fixed_conflict.update(
            tracks, ped_occ, timestamp_sec=t_sec, dt_sec=dt_sec
        )

        snap = controller.step(dt_sec, density_reports, ped_metrics, conf_adaptive)
        if snap.safety_action not in ("None", "Normal"):
            safety_interventions += 1

        if snap.fixed_phase_state == "GREEN" and ped_occ.get(snap.fixed_active_road, 0) > 0:
            fixed_violations += 1
        if snap.phase_state == "GREEN" and ped_occ.get(snap.active_road, 0) > 0:
            adaptive_violations += 1

        # Measure pedestrian wait from arrival to start of walk (safe crossing phase)
        for road in ROADS:
            if ped_occ[road] > 0:
                if adaptive_arrival_t[road] is None:
                    adaptive_arrival_t[road] = t_sec
                if fixed_arrival_t[road] is None:
                    fixed_arrival_t[road] = t_sec

                adaptive_walk = (
                    (snap.phase_state == "LPI" and snap.active_road == road)
                    or snap.phase_state == "ALL_RED"
                    or (snap.active_road != road and snap.phase_state != "GREEN")
                )
                if adaptive_walk and adaptive_arrival_t[road] is not None:
                    adaptive_ped_waits.append(t_sec - adaptive_arrival_t[road])
                    adaptive_arrival_t[road] = None

                fixed_walk = (
                    snap.fixed_phase_state == "ALL_RED"
                    or (snap.fixed_active_road != road and snap.fixed_phase_state != "GREEN")
                )
                if fixed_walk and fixed_arrival_t[road] is not None:
                    fixed_ped_waits.append(t_sec - fixed_arrival_t[road])
                    fixed_arrival_t[road] = None
            else:
                adaptive_arrival_t[road] = None
                fixed_arrival_t[road] = None

    return {
        "adaptive_near_misses": float(len(adaptive_conflict.near_miss_log)),
        "fixed_near_misses": float(len(fixed_conflict.near_miss_log)),
        "adaptive_clearance_violations": float(adaptive_violations),
        "fixed_clearance_violations": float(fixed_violations),
        "adaptive_mean_ped_wait_sec": float(np.mean(adaptive_ped_waits)) if adaptive_ped_waits else 0.0,
        "fixed_mean_ped_wait_sec": float(np.mean(fixed_ped_waits)) if fixed_ped_waits else 0.0,
        "safety_interventions": float(safety_interventions),
    }


def main() -> None:
    seeds = [0, 1, 2, 3, 4]
    all_runs = [run_demo(seed=s) for s in seeds]

    keys = list(all_runs[0].keys())
    summary: Dict[str, tuple[float, float]] = {}
    for k in keys:
        vals = [r[k] for r in all_runs]
        summary[k] = (round(float(np.mean(vals)), 2), round(float(np.std(vals)), 2))

    print(f"=== VRU Safety Demo (seeds={seeds}) ===")
    for k, (m, s) in summary.items():
        print(f"{k}: {m} +/- {s}")

    out_dir = BASE_DIR / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "safety_report.md"
    report_md = (
        "# VRU Safety Layer Demo Report\n\n"
        f"Synthetic scenario across {len(seeds)} fixed seeds ({seeds}), 120 steps/seed, dt=1.0s.\n\n"
        "| Metric | Adaptive (mean ± std) | Fixed Baseline (mean ± std) |\n"
        "|---|---:|---:|\n"
        f"| Near-miss count (de-duplicated) | {summary['adaptive_near_misses'][0]} ± {summary['adaptive_near_misses'][1]} | {summary['fixed_near_misses'][0]} ± {summary['fixed_near_misses'][1]} |\n"
        f"| Pedestrian clearance violations | {summary['adaptive_clearance_violations'][0]} ± {summary['adaptive_clearance_violations'][1]} | {summary['fixed_clearance_violations'][0]} ± {summary['fixed_clearance_violations'][1]} |\n"
        f"| Mean pedestrian wait (s) | {summary['adaptive_mean_ped_wait_sec'][0]} ± {summary['adaptive_mean_ped_wait_sec'][1]} | {summary['fixed_mean_ped_wait_sec'][0]} ± {summary['fixed_mean_ped_wait_sec'][1]} |\n"
        f"| Safety interventions triggered | {summary['safety_interventions'][0]} ± {summary['safety_interventions'][1]} | 0.0 ± 0.0 |\n"
    )
    report_path.write_text(report_md, encoding="utf-8")
    print(f"Report written to {report_path}")


if __name__ == "__main__":
    main()
