"""Adaptive traffic signal controller with starvation prevention and fixed-timer baseline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from src.config import ROADS, SafetyConfig, SignalConfig
from src.conflict import RoadConflictMetrics
from src.density import RoadDensityReport
from src.pedestrian import PedestrianMetrics


@dataclass(frozen=True)
class SignalSnapshot:
    """Immutable state snapshot of the 4-way intersection signal controller."""

    road_states: Dict[str, str]  # road -> GREEN | YELLOW | RED
    active_road: str
    phase_state: str  # GREEN | YELLOW | ALL_RED | LPI
    remaining_sec: float
    allocated_green_sec: float
    wait_times_sec: Dict[str, float]
    cycle_count: int
    adaptive_delay_pcu_sec: float
    fixed_delay_pcu_sec: float
    delay_reduction_percent: float
    decision_reason: str
    fixed_active_road: str
    fixed_phase_state: str
    safety_action: str = "None"
    lpi_active: bool = False
    safety_hold: str = "None"
    safety_hold_remaining_sec: float = 0.0
    clearance_extension_budget_sec: float = 0.0


class FixedTimerBaseline:
    """Round-robin fixed-duration traffic controller for benchmark comparison."""

    def __init__(self, config: SignalConfig) -> None:
        self.config = config
        self.road_index = 0
        self.phase_state = "GREEN"
        self.remaining_sec = float(config.fixed_green_sec)
        self.cumulative_delay_pcu_sec = 0.0

    @property
    def active_road(self) -> str:
        return ROADS[self.road_index]

    def step(self, dt_sec: float, density_reports: Dict[str, RoadDensityReport]) -> None:
        """Advance fixed timer by dt_sec and accumulate delayed PCU-seconds on red roads."""
        if dt_sec <= 0:
            return

        for road in ROADS:
            is_green = self.phase_state == "GREEN" and road == self.active_road
            if not is_green and road in density_reports:
                self.cumulative_delay_pcu_sec += density_reports[road].smoothed_pcu * dt_sec

        remaining_dt = dt_sec
        while remaining_dt > 1e-9:
            if remaining_dt < self.remaining_sec:
                self.remaining_sec -= remaining_dt
                remaining_dt = 0.0
            else:
                remaining_dt -= self.remaining_sec
                if self.phase_state == "GREEN":
                    self.phase_state = "YELLOW"
                    self.remaining_sec = float(self.config.yellow_sec)
                elif self.phase_state == "YELLOW":
                    if self.config.all_red_sec > 0:
                        self.phase_state = "ALL_RED"
                        self.remaining_sec = float(self.config.all_red_sec)
                    else:
                        self._advance_road()
                else:  # ALL_RED
                    self._advance_road()

    def _advance_road(self) -> None:
        self.road_index = (self.road_index + 1) % len(ROADS)
        self.phase_state = "GREEN"
        self.remaining_sec = float(self.config.fixed_green_sec)


class AdaptiveSignalController:
    """Density-proportional 4-way signal FSM with anti-starvation aging."""

    def __init__(
        self,
        config: Optional[SignalConfig] = None,
        safety_config: Optional[SafetyConfig] = None,
    ) -> None:
        self.config = config or SignalConfig()
        self.safety_config = safety_config or SafetyConfig()
        self.active_road: str = ROADS[0]
        self.phase_state: str = "GREEN"
        self.allocated_green_sec: float = float(self.config.min_green_sec)
        self.remaining_sec: float = self.allocated_green_sec
        self.wait_times_sec: Dict[str, float] = {road: 0.0 for road in ROADS}
        self.cycle_count: int = 1
        self.cumulative_delay_pcu_sec: float = 0.0
        self.decision_reason: str = "Initial phase: North"
        self.safety_action: str = "None"
        self._clearance_extended_sec: float = 0.0
        self._pending_green_road: Optional[str] = None
        self._pending_green_reason: str = ""
        self.baseline = FixedTimerBaseline(self.config)

    def compute_green_duration(
        self,
        target_road: str,
        density_reports: Dict[str, RoadDensityReport],
        conflict_metrics: Optional[Dict[str, RoadConflictMetrics]] = None,
    ) -> float:
        """Calculate adaptive green duration bounded by [min_green_sec, max_green_sec]."""
        target_report = density_reports.get(target_road)
        if target_report is None:
            return float(self.config.min_green_sec)

        target_density = target_report.normalized_density
        total_density = sum(r.normalized_density for r in density_reports.values())

        if total_density <= 1e-6:
            return float(self.config.min_green_sec)

        density_share = target_density / total_density
        demand_factor = 0.65 * target_density + 0.35 * density_share
        span = self.config.max_green_sec - self.config.min_green_sec
        duration = self.config.min_green_sec + span * demand_factor

        # Near-miss feedback: when risk spikes, avoid aggressive green shortening
        if self.safety_config.enabled and conflict_metrics and target_road in conflict_metrics:
            risk = conflict_metrics[target_road].risk_score
            if risk >= self.safety_config.near_miss_risk_spike_threshold:
                min_safe_green = self.config.min_green_sec + 0.4 * span
                duration = max(duration, min_safe_green)

        clamped = max(self.config.min_green_sec, min(self.config.max_green_sec, duration))
        return round(clamped, 1)

    def select_next_road(
        self,
        density_reports: Dict[str, RoadDensityReport],
        conflict_metrics: Optional[Dict[str, RoadConflictMetrics]] = None,
    ) -> tuple[str, str]:
        """Choose the next road to receive GREEN and return (road_name, reason)."""
        candidates = [road for road in ROADS if road != self.active_road]

        # 1. Hard anti-starvation guard: serve any road exceeding max_wait_sec
        starved = [
            road for road in candidates if self.wait_times_sec[road] >= self.config.max_wait_sec
        ]
        if starved:
            chosen = max(starved, key=lambda r: self.wait_times_sec[r])
            waited = self.wait_times_sec[chosen]
            return chosen, f"Starvation guard: {chosen} waited {waited:.0f}s"

        # 2. If active road has traffic and all other roads are completely empty, hold active
        other_pcu = sum(
            density_reports[r].smoothed_pcu for r in candidates if r in density_reports
        )
        active_pcu = (
            density_reports[self.active_road].smoothed_pcu
            if self.active_road in density_reports
            else 0.0
        )
        if other_pcu <= 1e-6 and active_pcu > 1e-6:
            return (
                self.active_road,
                f"Hold {self.active_road}: only active approach with traffic",
            )

        # 3. Priority = flow - lambda * near_miss_risk + aging_weight * wait_time
        def priority_score(road: str) -> float:
            density = (
                density_reports[road].normalized_density
                if road in density_reports
                else 0.0
            )
            risk_penalty = 0.0
            if self.safety_config.enabled and conflict_metrics and road in conflict_metrics:
                risk_penalty = (
                    self.safety_config.safety_lambda * conflict_metrics[road].risk_score
                )
            return density - risk_penalty + self.config.aging_weight * self.wait_times_sec[road]

        chosen = max(candidates, key=priority_score)
        chosen_density = (
            density_reports[chosen].density_percent if chosen in density_reports else 0.0
        )
        waited = self.wait_times_sec[chosen]
        return (
            chosen,
            f"Highest priority: {chosen} ({chosen_density:.0f}% density, waited {waited:.0f}s)",
        )

    def _transition_phase(
        self,
        density_reports: Dict[str, RoadDensityReport],
        pedestrian_metrics: Optional[Dict[str, PedestrianMetrics]] = None,
        conflict_metrics: Optional[Dict[str, RoadConflictMetrics]] = None,
    ) -> None:
        safety_on = self.safety_config.enabled
        active_ped = (
            pedestrian_metrics.get(self.active_road)
            if (safety_on and pedestrian_metrics)
            else None
        )
        active_conf = (
            conflict_metrics.get(self.active_road)
            if (safety_on and conflict_metrics)
            else None
        )

        if self.phase_state == "LPI":
            # LPI finished -> release GREEN for the pending road
            next_road = self._pending_green_road or self.active_road
            self.active_road = next_road
            self.wait_times_sec[next_road] = 0.0
            self.phase_state = "GREEN"
            self.allocated_green_sec = self.compute_green_duration(
                next_road, density_reports, conflict_metrics
            )
            self.remaining_sec = self.allocated_green_sec
            self.cycle_count += 1
            self.decision_reason = self._pending_green_reason or self.decision_reason
            self._pending_green_road = None
            self.safety_action = "None"
            self._clearance_extended_sec = 0.0
            return

        if self.phase_state == "GREEN":
            self.safety_action = "None"
            self.phase_state = "YELLOW"
            self.remaining_sec = float(self.config.yellow_sec)
            self._clearance_extended_sec = 0.0
        elif self.phase_state == "YELLOW":
            # Pedestrian clearance extension before releasing conflicting phase
            if (
                active_ped is not None
                and (active_ped.occupancy > 0 or active_ped.surge)
                and self._clearance_extended_sec < self.safety_config.max_clearance_extension_sec
            ):
                ext = min(
                    self.safety_config.clearance_extension_step_sec,
                    self.safety_config.max_clearance_extension_sec - self._clearance_extended_sec,
                )
                self._clearance_extended_sec += ext
                self.phase_state = "ALL_RED"
                self.remaining_sec = float(self.config.all_red_sec) + ext
                self.safety_action = (
                    f"Extended pedestrian clearance by {ext:.0f}s: "
                    f"{active_ped.occupancy} people on {self.active_road} crosswalk"
                )
                return

            # Filtering flush: staggered start when two-wheelers are weaving near stop line
            if active_conf is not None and active_conf.filtering:
                flush = float(self.safety_config.filtering_flush_sec)
                self.phase_state = "ALL_RED"
                self.remaining_sec = float(self.config.all_red_sec) + flush
                self.safety_action = (
                    f"Filtering flush (+{flush:.0f}s staggered start) on {self.active_road}"
                )
                return

            if self.config.all_red_sec > 0:
                self.phase_state = "ALL_RED"
                self.remaining_sec = float(self.config.all_red_sec)
            else:
                self._start_next_green(density_reports, pedestrian_metrics, conflict_metrics)
        else:  # ALL_RED
            # Continue extending clearance if crosswalk still occupied/surging
            if (
                active_ped is not None
                and (active_ped.occupancy > 0 or active_ped.surge)
                and self._clearance_extended_sec < self.safety_config.max_clearance_extension_sec
            ):
                ext = min(
                    self.safety_config.clearance_extension_step_sec,
                    self.safety_config.max_clearance_extension_sec - self._clearance_extended_sec,
                )
                self._clearance_extended_sec += ext
                self.remaining_sec = ext
                self.safety_action = (
                    f"Extended pedestrian clearance by {ext:.0f}s: "
                    f"{active_ped.occupancy} people on {self.active_road} crosswalk"
                )
                return
            self._start_next_green(density_reports, pedestrian_metrics, conflict_metrics)

    def _start_next_green(
        self,
        density_reports: Dict[str, RoadDensityReport],
        pedestrian_metrics: Optional[Dict[str, PedestrianMetrics]] = None,
        conflict_metrics: Optional[Dict[str, RoadConflictMetrics]] = None,
    ) -> None:
        next_road, reason = self.select_next_road(density_reports, conflict_metrics)
        self._clearance_extended_sec = 0.0

        # Lead Pedestrian Interval (LPI) when pedestrian density exceeds threshold
        if self.safety_config.enabled and pedestrian_metrics and next_road in pedestrian_metrics:
            ped = pedestrian_metrics[next_road]
            if ped.occupancy >= self.safety_config.pedestrian_lpi_density_threshold:
                self.active_road = next_road
                self.phase_state = "LPI"
                self.remaining_sec = float(self.safety_config.lpi_duration_sec)
                self._pending_green_road = next_road
                self._pending_green_reason = reason
                self.decision_reason = reason
                self.safety_action = (
                    f"Lead Pedestrian Interval ({self.safety_config.lpi_duration_sec:.0f}s) "
                    f"on {next_road}: {ped.occupancy} pedestrians waiting"
                )
                return

        self.active_road = next_road
        self.wait_times_sec[next_road] = 0.0
        self.phase_state = "GREEN"
        self.allocated_green_sec = self.compute_green_duration(
            next_road, density_reports, conflict_metrics
        )
        self.remaining_sec = self.allocated_green_sec
        self.cycle_count += 1
        self.decision_reason = reason
        if self.safety_config.enabled and conflict_metrics and next_road in conflict_metrics:
            if conflict_metrics[next_road].risk_score >= self.safety_config.near_miss_risk_spike_threshold:
                self.safety_action = (
                    f"Near-miss risk damping on {next_road} "
                    f"(risk={conflict_metrics[next_road].risk_score:.2f})"
                )
            else:
                self.safety_action = "Normal"
        else:
            self.safety_action = "None"

    def step(
        self,
        dt_sec: float,
        density_reports: Dict[str, RoadDensityReport],
        pedestrian_metrics: Optional[Dict[str, PedestrianMetrics]] = None,
        conflict_metrics: Optional[Dict[str, RoadConflictMetrics]] = None,
    ) -> SignalSnapshot:
        """Advance both adaptive controller and fixed baseline by dt_sec."""
        if dt_sec > 0:
            # Update wait times and delayed PCU-seconds
            for road in ROADS:
                is_green = self.phase_state == "GREEN" and road == self.active_road
                if is_green:
                    self.wait_times_sec[road] = 0.0
                else:
                    self.wait_times_sec[road] += dt_sec
                    if road in density_reports:
                        self.cumulative_delay_pcu_sec += (
                            density_reports[road].smoothed_pcu * dt_sec
                        )

            self.baseline.step(dt_sec, density_reports)

            remaining_dt = dt_sec
            while remaining_dt > 1e-9:
                if remaining_dt < self.remaining_sec:
                    self.remaining_sec -= remaining_dt
                    remaining_dt = 0.0
                else:
                    remaining_dt -= self.remaining_sec
                    self._transition_phase(
                        density_reports, pedestrian_metrics, conflict_metrics
                    )

        return self.snapshot()

    def snapshot(self) -> SignalSnapshot:
        """Return current immutable state snapshot."""
        road_states: Dict[str, str] = {}
        for road in ROADS:
            if road == self.active_road and self.phase_state in ("GREEN", "YELLOW"):
                road_states[road] = self.phase_state
            else:
                road_states[road] = "RED"

        fixed_delay = self.baseline.cumulative_delay_pcu_sec
        adaptive_delay = self.cumulative_delay_pcu_sec
        if fixed_delay > 1e-6:
            reduction = ((fixed_delay - adaptive_delay) / fixed_delay) * 100.0
        else:
            reduction = 0.0

        hold = "None"
        if self.phase_state == "LPI":
            hold = "Lead pedestrian interval"
        elif self.phase_state == "ALL_RED":
            if self.safety_action.startswith("Extended pedestrian clearance"):
                hold = "Pedestrian clearance"
            elif self.safety_action.startswith("Filtering flush"):
                hold = "Filtering flush"
        hold_remaining = self.remaining_sec if hold != "None" else 0.0
        budget = 0.0
        if self.safety_config.enabled and self.phase_state == "ALL_RED":
            budget = max(
                0.0, self.safety_config.max_clearance_extension_sec - self._clearance_extended_sec
            )

        return SignalSnapshot(
            road_states=road_states,
            active_road=self.active_road,
            phase_state=self.phase_state,
            remaining_sec=round(self.remaining_sec, 1),
            allocated_green_sec=round(self.allocated_green_sec, 1),
            wait_times_sec={r: round(v, 1) for r, v in self.wait_times_sec.items()},
            cycle_count=self.cycle_count,
            adaptive_delay_pcu_sec=round(adaptive_delay, 2),
            fixed_delay_pcu_sec=round(fixed_delay, 2),
            delay_reduction_percent=round(reduction, 1),
            decision_reason=self.decision_reason,
            fixed_active_road=self.baseline.active_road,
            fixed_phase_state=self.baseline.phase_state,
            safety_action=self.safety_action,
            lpi_active=(self.phase_state == "LPI"),
            safety_hold=hold,
            safety_hold_remaining_sec=round(hold_remaining, 1),
            clearance_extension_budget_sec=round(budget, 1),
        )

    def reset(self) -> None:
        """Reset signal state and baseline comparison counters."""
        self.__init__(self.config, self.safety_config)
