"""Unit tests for the VRU conflict-aware safety layer."""

from __future__ import annotations

from src.config import DEFAULT_FRAME_SIZE, ROADS, SafetyConfig, SignalConfig
from src.conflict import ConflictAnalyzer, TrackState
from src.density import RoadDensityReport
from src.detector import Detection
from src.pedestrian import PedestrianAnalyzer, PedestrianMetrics
from src.signal_controller import AdaptiveSignalController


def _make_reports(dense_road: str = "North") -> dict[str, RoadDensityReport]:
    reports = {}
    for road in ROADS:
        norm = 0.8 if road == dense_road else 0.2
        reports[road] = RoadDensityReport(
            road_name=road,
            raw_vehicle_count=10 if road == dense_road else 2,
            raw_pcu=10.0 if road == dense_road else 2.0,
            smoothed_pcu=10.0 if road == dense_road else 2.0,
            normalized_density=norm,
            density_percent=norm * 100.0,
            congestion_level="HIGH" if road == dense_road else "LOW",
        )
    return reports


def test_pet_calculation() -> None:
    cfg = SafetyConfig(enabled=True)
    analyzer = ConflictAnalyzer(cfg)
    w, h = DEFAULT_FRAME_SIZE

    # Step 1: pedestrian in North crosswalk
    analyzer.update(
        tracks_by_road={r: [] for r in ROADS},
        pedestrian_occupancy={"North": 2, "South": 0, "East": 0, "West": 0},
        timestamp_sec=1.0,
        dt_sec=1.0,
    )
    # Step 2: vehicle enters North crosswalk 0.8s later
    veh_in_crosswalk = TrackState(
        track_id=1,
        class_name="motorcycle",
        anchor_point=(int(0.5 * w), int(0.80 * h)),
    )
    metrics = analyzer.update(
        tracks_by_road={"North": [veh_in_crosswalk], "South": [], "East": [], "West": []},
        pedestrian_occupancy={"North": 0, "South": 0, "East": 0, "West": 0},
        timestamp_sec=1.8,
        dt_sec=0.8,
    )
    assert metrics["North"].min_pet_sec is not None
    assert abs(metrics["North"].min_pet_sec - 0.8) < 1e-3
    assert metrics["North"].risk_score > 0.0


def test_filtering_detection() -> None:
    cfg = SafetyConfig(
        enabled=True,
        filtering_lateral_vel_threshold=0.05,
        filtering_min_two_wheelers=2,
    )
    analyzer = ConflictAnalyzer(cfg)
    w, h = DEFAULT_FRAME_SIZE

    t1 = [
        TrackState(track_id=10, class_name="motorcycle", anchor_point=(int(0.3 * w), int(0.65 * h))),
        TrackState(track_id=11, class_name="bicycle", anchor_point=(int(0.5 * w), int(0.68 * h))),
    ]
    analyzer.update({"North": t1}, {r: 0 for r in ROADS}, timestamp_sec=0.0, dt_sec=1.0)

    # Significant lateral shift in 1.0s
    t2 = [
        TrackState(track_id=10, class_name="motorcycle", anchor_point=(int(0.45 * w), int(0.66 * h))),
        TrackState(track_id=11, class_name="bicycle", anchor_point=(int(0.35 * w), int(0.69 * h))),
    ]
    metrics = analyzer.update({"North": t2}, {r: 0 for r in ROADS}, timestamp_sec=1.0, dt_sec=1.0)
    assert metrics["North"].filtering is True
    assert metrics["North"].lateral_velocity >= 0.05


def test_pedestrian_clearance_extension() -> None:
    sig_cfg = SignalConfig(min_green_sec=5.0, yellow_sec=2.0, all_red_sec=1.0)
    saf_cfg = SafetyConfig(
        enabled=True,
        clearance_extension_step_sec=2.0,
        max_clearance_extension_sec=4.0,
    )
    ctrl = AdaptiveSignalController(sig_cfg, saf_cfg)
    reports = _make_reports("South")
    ped_occupied = {
        r: PedestrianMetrics(road=r, occupancy=3 if r == "North" else 0, avg_walking_speed=0.05, arrival_rate=0.0, surge=False)
        for r in ROADS
    }

    # Advance through GREEN (5s) + YELLOW (2s) -> should enter ALL_RED with extension
    ctrl.step(5.0, reports, ped_occupied)
    assert ctrl.phase_state == "YELLOW"
    ctrl.step(2.0, reports, ped_occupied)
    assert ctrl.phase_state == "ALL_RED"
    assert "Extended pedestrian clearance" in ctrl.safety_action
    assert ctrl.remaining_sec >= 2.0


def test_lpi_trigger_and_restore() -> None:
    sig_cfg = SignalConfig(min_green_sec=5.0, yellow_sec=1.0, all_red_sec=1.0)
    saf_cfg = SafetyConfig(
        enabled=True,
        pedestrian_lpi_density_threshold=3,
        lpi_duration_sec=4.0,
    )
    ctrl = AdaptiveSignalController(sig_cfg, saf_cfg)
    reports = _make_reports("South")
    ped_waiting_south = {
        r: PedestrianMetrics(road=r, occupancy=4 if r == "South" else 0, avg_walking_speed=0.02, arrival_rate=0.0, surge=False)
        for r in ROADS
    }

    # Finish North GREEN + YELLOW + ALL_RED -> South should start with LPI
    ctrl.step(7.0, reports, ped_waiting_south)
    assert ctrl.phase_state == "LPI"
    assert ctrl.active_road == "South"

    # After LPI duration (4s), South transitions to GREEN
    ctrl.step(4.0, reports, ped_waiting_south)
    assert ctrl.phase_state == "GREEN"
    assert ctrl.active_road == "South"

    # When crosswalk clears, next cycle restores to normal (no LPI)
    ped_clear = {
        r: PedestrianMetrics(road=r, occupancy=0, avg_walking_speed=0.0, arrival_rate=0.0, surge=False)
        for r in ROADS
    }
    ctrl.step(ctrl.remaining_sec + 2.0, _make_reports("East"), ped_clear)
    assert ctrl.phase_state == "GREEN"


def test_flag_off_parity() -> None:
    sig_cfg = SignalConfig()
    ctrl_default = AdaptiveSignalController(sig_cfg, SafetyConfig(enabled=False))
    ctrl_legacy = AdaptiveSignalController(sig_cfg)
    ctrl_legacy.safety_config.enabled = False

    reports = _make_reports("East")
    for _ in range(20):
        s1 = ctrl_default.step(1.0, reports)
        s2 = ctrl_legacy.step(1.0, reports)
        assert s1.active_road == s2.active_road
        assert s1.phase_state == s2.phase_state
        assert s1.remaining_sec == s2.remaining_sec
        assert s1.adaptive_delay_pcu_sec == s2.adaptive_delay_pcu_sec


def test_near_miss_deduplication() -> None:
    cfg = SafetyConfig(enabled=True)
    analyzer = ConflictAnalyzer(cfg)
    w, h = DEFAULT_FRAME_SIZE
    veh = TrackState(
        track_id=42,
        class_name="motorcycle",
        anchor_point=(int(0.5 * w), int(0.80 * h)),
    )
    # 5 consecutive steps in the same conflict episode should log only 1 near-miss
    for step in range(5):
        analyzer.update(
            tracks_by_road={"North": [veh], "South": [], "East": [], "West": []},
            pedestrian_occupancy={"North": 2, "South": 0, "East": 0, "West": 0},
            timestamp_sec=float(step),
            dt_sec=1.0,
        )
    assert len(analyzer.near_miss_log) == 1


def test_persistent_crosswalk_releases_green_after_bounded_hold() -> None:
    """Continuous occupancy, surge, and filtering cannot prevent the next green."""
    from src.conflict import RoadConflictMetrics

    cfg = SafetyConfig(enabled=True)
    timing = SignalConfig(min_green_sec=5.0, max_green_sec=5.0, yellow_sec=2.0, all_red_sec=1.0)
    ctrl = AdaptiveSignalController(timing, cfg)
    pedestrians = {
        road: PedestrianMetrics(road=road, occupancy=4, avg_walking_speed=0.0,
                                arrival_rate=2.0, surge=True)
        for road in ROADS
    }
    conflicts = {road: RoadConflictMetrics(road=road, lateral_velocity=0.0, filtering=True, min_pet_sec=None, min_ttc_sec=None, risk_score=0.0) for road in ROADS}
    first_next_green = None
    for second in range(1, 61):
        snap = ctrl.step(1.0, _make_reports("South"), pedestrians, conflicts)
        if snap.phase_state == "GREEN" and snap.active_road != "North":
            first_next_green = second
            break
    assert first_next_green is not None
    assert first_next_green <= (
        timing.min_green_sec + timing.yellow_sec + timing.all_red_sec
        + cfg.max_clearance_extension_sec + cfg.filtering_flush_sec + cfg.lpi_duration_sec
    )


def test_nonadvancing_clearance_step_is_rejected() -> None:
    """A zero extension step would leave an occupied ALL_RED timer unchanged."""
    import pytest

    with pytest.raises(ValueError, match="Clearance extension step"):
        SafetyConfig(max_clearance_extension_sec=8.0, clearance_extension_step_sec=0.0)


def test_debug_snapshot_reports_scheduled_hold_and_budget() -> None:
    """Expose the live hold countdown and remaining extension allowance."""
    cfg = SafetyConfig(max_clearance_extension_sec=4.0, clearance_extension_step_sec=2.0)
    ctrl = AdaptiveSignalController(
        SignalConfig(min_green_sec=5.0, max_green_sec=5.0, yellow_sec=2.0, all_red_sec=1.0),
        cfg,
    )
    pedestrians = {
        road: PedestrianMetrics(road=road, occupancy=1, avg_walking_speed=0.0,
                               arrival_rate=0.0, surge=False)
        for road in ROADS
    }
    held = ctrl.step(7.0, _make_reports("South"), pedestrians)
    assert held.phase_state == "ALL_RED"
    assert held.safety_hold == "Pedestrian clearance"
    assert held.safety_hold_remaining_sec == 3.0
    assert held.clearance_extension_budget_sec == 2.0
    released = ctrl.step(5.0, _make_reports("South"), pedestrians)
    assert released.phase_state == "GREEN"
    assert released.safety_hold == "None"
    assert released.safety_hold_remaining_sec == 0.0
