"""VRU conflict detection: two-wheeler filtering, image-plane PET/TTC, and risk scoring.

Note: All spatial and kinematic quantities (PET, TTC, lateral velocity) are
computed in normalized image-plane coordinates as an approximation, because no
camera-to-ground homography calibration is available.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.config import DEFAULT_FRAME_SIZE, ROADS, SafetyConfig

TWO_WHEELER_CLASSES = {"motorcycle", "bicycle"}


@dataclass(frozen=True)
class TrackState:
    """Minimal tracked object state (e.g., from ByteTrack or synthetic tracks)."""

    track_id: int
    class_name: str
    anchor_point: Tuple[int, int]  # (x, y) in pixel coordinates


@dataclass(frozen=True)
class NearMissEvent:
    """Recorded near-miss interaction between a vehicle/two-wheeler and crosswalk."""

    timestamp_sec: float
    road: str
    track_id: int
    class_name: str
    pet_sec: Optional[float]
    ttc_sec: Optional[float]
    risk_score: float


@dataclass(frozen=True)
class RoadConflictMetrics:
    """Per-road conflict and filtering summary."""

    road: str
    lateral_velocity: float  # mean |vx| of two-wheelers near stop line (norm/sec)
    filtering: bool
    min_pet_sec: Optional[float]
    min_ttc_sec: Optional[float]
    risk_score: float  # [0.0, 1.0]


class ConflictAnalyzer:
    """Computes two-wheeler filtering, image-plane PET/TTC, and per-road risk."""

    def __init__(self, config: Optional[SafetyConfig] = None) -> None:
        self.config = config or SafetyConfig()
        # (road, track_id) -> (x_norm, y_norm, timestamp_sec)
        self._prev_tracks: Dict[Tuple[str, int], Tuple[float, float, float]] = {}
        # road -> last timestamp when a pedestrian was inside the crosswalk
        self._last_ped_exit_time: Dict[str, float] = {}
        # road -> last timestamp when a vehicle entered/crossed the crosswalk
        self._last_veh_entry_time: Dict[str, float] = {}
        # (road, track_id) -> active near-miss flag for de-duplication
        self._active_near_misses: Dict[Tuple[str, int], bool] = {}
        self.near_miss_log: List[NearMissEvent] = []

    @staticmethod
    def _point_in_polygon(
        point_norm: Tuple[float, float],
        polygon_norm: Sequence[Tuple[float, float]],
    ) -> bool:
        if len(polygon_norm) < 3:
            return False
        poly = np.array(polygon_norm, dtype=np.float32)
        return cv2.pointPolygonTest(poly, point_norm, False) >= 0

    @staticmethod
    def _crosswalk_top_y(polygon_norm: Sequence[Tuple[float, float]]) -> float:
        if not polygon_norm:
            return 0.72
        return min(pt[1] for pt in polygon_norm)

    def update(
        self,
        tracks_by_road: Dict[str, Sequence[TrackState]],
        pedestrian_occupancy: Dict[str, int],
        timestamp_sec: float,
        dt_sec: float,
        frame_size: Tuple[int, int] = DEFAULT_FRAME_SIZE,
    ) -> Dict[str, RoadConflictMetrics]:
        """Update conflict metrics and near-miss log for all roads."""
        if not self.config.enabled:
            return {
                road: RoadConflictMetrics(
                    road=road,
                    lateral_velocity=0.0,
                    filtering=False,
                    min_pet_sec=None,
                    min_ttc_sec=None,
                    risk_score=0.0,
                )
                for road in ROADS
            }

        dt = max(dt_sec, 1e-3)
        width, height = max(frame_size[0], 1), max(frame_size[1], 1)
        results: Dict[str, RoadConflictMetrics] = {}

        for road in ROADS:
            tracks = tracks_by_road.get(road, ())
            poly = self.config.crosswalk_rois.get(road, ())
            crosswalk_y = self._crosswalk_top_y(poly)
            ped_present = pedestrian_occupancy.get(road, 0) > 0

            if ped_present:
                self._last_ped_exit_time[road] = timestamp_sec

            two_wheeler_lat_vels: List[float] = []
            filtering_count = 0
            pets: List[float] = []
            ttcs: List[float] = []

            for trk in tracks:
                x_norm = trk.anchor_point[0] / width
                y_norm = trk.anchor_point[1] / height
                key = (road, trk.track_id)

                vx, vy = 0.0, 0.0
                if key in self._prev_tracks:
                    px, py, pt = self._prev_tracks[key]
                    step_dt = max(timestamp_sec - pt, dt)
                    vx = (x_norm - px) / step_dt
                    vy = (y_norm - py) / step_dt

                self._prev_tracks[key] = (x_norm, y_norm, timestamp_sec)

                # Two-wheeler filtering near stop line (lower half / approaching crosswalk)
                if trk.class_name in TWO_WHEELER_CLASSES and y_norm >= 0.50:
                    abs_vx = abs(vx)
                    two_wheeler_lat_vels.append(abs_vx)
                    if abs_vx >= self.config.filtering_lateral_vel_threshold:
                        filtering_count += 1

                # Image-plane TTC approximation toward crosswalk top edge
                if vy > 0.01 and y_norm < crosswalk_y and ped_present:
                    ttc = (crosswalk_y - y_norm) / vy
                    ttcs.append(ttc)

                # Image-plane PET approximation: time gap between pedestrian & vehicle in crosswalk
                in_crosswalk = self._point_in_polygon((x_norm, y_norm), poly)
                if in_crosswalk:
                    self._last_veh_entry_time[road] = timestamp_sec
                    if ped_present:
                        pets.append(0.0)
                    elif road in self._last_ped_exit_time:
                        pet = max(0.0, timestamp_sec - self._last_ped_exit_time[road])
                        pets.append(pet)

            mean_lat_vel = (
                float(np.mean(two_wheeler_lat_vels)) if two_wheeler_lat_vels else 0.0
            )
            filtering = filtering_count >= self.config.filtering_min_two_wheelers
            min_pet = min(pets) if pets else None
            min_ttc = min(ttcs) if ttcs else None

            # Compute normalized risk score in [0.0, 1.0]
            risk = 0.0
            if min_pet is not None and min_pet <= self.config.pet_near_miss_threshold_sec:
                risk = max(
                    risk,
                    1.0 - (min_pet / max(self.config.pet_near_miss_threshold_sec, 1e-3)),
                )
            if min_ttc is not None and min_ttc <= self.config.ttc_near_miss_threshold_sec:
                risk = max(
                    risk,
                    1.0 - (min_ttc / max(self.config.ttc_near_miss_threshold_sec, 1e-3)),
                )
            if filtering and ped_present:
                risk = max(risk, 0.55)
            risk = float(np.clip(risk, 0.0, 1.0))

            if risk >= self.config.near_miss_risk_spike_threshold:
                rep_track = tracks[0] if tracks else None
                rep_id = rep_track.track_id if rep_track else -1
                pair_key = (road, rep_id)
                if not self._active_near_misses.get(pair_key, False):
                    self._active_near_misses[pair_key] = True
                    self.near_miss_log.append(
                        NearMissEvent(
                            timestamp_sec=round(timestamp_sec, 2),
                            road=road,
                            track_id=rep_id,
                            class_name=rep_track.class_name if rep_track else "unknown",
                            pet_sec=round(min_pet, 3) if min_pet is not None else None,
                            ttc_sec=round(min_ttc, 3) if min_ttc is not None else None,
                            risk_score=round(risk, 3),
                        )
                    )
            else:
                # Reset active near-miss state when risk drops below threshold
                for trk in tracks:
                    self._active_near_misses.pop((road, trk.track_id), None)

            results[road] = RoadConflictMetrics(
                road=road,
                lateral_velocity=round(mean_lat_vel, 4),
                filtering=filtering,
                min_pet_sec=round(min_pet, 3) if min_pet is not None else None,
                min_ttc_sec=round(min_ttc, 3) if min_ttc is not None else None,
                risk_score=round(risk, 3),
            )

        return results
