"""Pedestrian crosswalk occupancy, walking speed, and surge detection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.config import DEFAULT_FRAME_SIZE, ROADS, SafetyConfig
from src.detector import Detection


@dataclass(frozen=True)
class PedestrianMetrics:
    """Per-road pedestrian crosswalk metrics."""

    road: str
    occupancy: int
    avg_walking_speed: float  # normalized units per second
    arrival_rate: float  # people per second
    surge: bool


class PedestrianAnalyzer:
    """Tracks crosswalk occupancy, walking speed, and arrival surges per road."""

    def __init__(self, config: Optional[SafetyConfig] = None) -> None:
        self.config = config or SafetyConfig()
        self._prev_centers: Dict[str, List[Tuple[float, float]]] = {
            road: [] for road in ROADS
        }
        self._prev_occupancy: Dict[str, int] = {road: 0 for road in ROADS}
        self._ema_arrival_rate: Dict[str, float] = {road: 0.0 for road in ROADS}

    @staticmethod
    def _point_in_polygon(
        point_norm: Tuple[float, float],
        polygon_norm: Sequence[Tuple[float, float]],
    ) -> bool:
        """Check whether a normalized (x, y) point lies inside a normalized polygon."""
        if len(polygon_norm) < 3:
            return False
        poly = np.array(polygon_norm, dtype=np.float32)
        return cv2.pointPolygonTest(poly, point_norm, False) >= 0

    def update(
        self,
        persons_by_road: Dict[str, Sequence[Detection]],
        dt_sec: float,
        frame_size: Tuple[int, int] = DEFAULT_FRAME_SIZE,
    ) -> Dict[str, PedestrianMetrics]:
        """Compute pedestrian metrics for each road from person detections."""
        if not self.config.enabled:
            return {
                road: PedestrianMetrics(
                    road=road,
                    occupancy=0,
                    avg_walking_speed=0.0,
                    arrival_rate=0.0,
                    surge=False,
                )
                for road in ROADS
            }

        dt = max(dt_sec, 1e-3)
        width, height = frame_size
        width = max(width, 1)
        height = max(height, 1)

        metrics: Dict[str, PedestrianMetrics] = {}
        for road in ROADS:
            dets = persons_by_road.get(road, ())
            poly = self.config.crosswalk_rois.get(road, ())

            in_zone_centers: List[Tuple[float, float]] = []
            for det in dets:
                ax, ay = det.anchor_point
                norm_pt = (ax / width, ay / height)
                if self._point_in_polygon(norm_pt, poly):
                    in_zone_centers.append(norm_pt)

            occupancy = len(in_zone_centers)

            # Nearest-neighbor displacement for average walking speed (normalized/sec)
            prev_pts = self._prev_centers.get(road, [])
            speeds: List[float] = []
            if in_zone_centers and prev_pts:
                for pt in in_zone_centers:
                    dists = [
                        float(np.hypot(pt[0] - p[0], pt[1] - p[1]))
                        for p in prev_pts
                    ]
                    min_dist = min(dists)
                    # Ignore unrealistic jumps (> 0.25 normalized units in one step)
                    if min_dist <= 0.25:
                        speeds.append(min_dist / dt)
            avg_speed = float(np.mean(speeds)) if speeds else 0.0

            # Arrival rate (positive occupancy delta per second, EMA smoothed)
            delta_occ = max(0, occupancy - self._prev_occupancy.get(road, 0))
            inst_rate = delta_occ / dt
            ema_rate = 0.4 * inst_rate + 0.6 * self._ema_arrival_rate.get(road, 0.0)

            self._prev_centers[road] = in_zone_centers
            self._prev_occupancy[road] = occupancy
            self._ema_arrival_rate[road] = ema_rate

            surge = ema_rate >= self.config.pedestrian_surge_rate_threshold
            metrics[road] = PedestrianMetrics(
                road=road,
                occupancy=occupancy,
                avg_walking_speed=round(avg_speed, 4),
                arrival_rate=round(ema_rate, 3),
                surge=surge,
            )

        return metrics
