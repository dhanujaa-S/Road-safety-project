"""Trace video-driven adaptive signals with safety enabled and disabled."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ROADS, SafetyConfig
from src.signal_controller import AdaptiveSignalController
from src.simulation import TrafficSimulationEngine


def main() -> None:
    """Print one row per step and count GREEN seconds over each interval."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=300)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")

    # Both controllers receive the same video-derived density measurements.
    engine = TrafficSimulationEngine(
        safety_config=SafetyConfig(enabled=True),
        auto_download_videos=False,
        detect_every_n=2,
    )
    off = AdaptiveSignalController(safety_config=SafetyConfig(enabled=False))
    counts = [Counter({road: 0 for road in ROADS}) for _ in range(2)]
    try:
        for second in range(1, args.steps + 1):
            for index, snap in enumerate((engine.signal_controller.snapshot(), off.snapshot())):
                for road, state in snap.road_states.items():
                    if state == "GREEN":
                        counts[index][road] += 1
            output = engine.step(1.0)
            disabled = off.step(1.0, output.density_reports)
            for label, snap in (("on", output.signal_snapshot), ("off", disabled)):
                print(
                    f"{second:03d} {label:3} {snap.phase_state:8} {snap.active_road:5} "
                    f"remaining={snap.remaining_sec:4.1f} action={snap.safety_action}",
                    flush=True,
                )
        print(f"GREEN seconds on: {dict(counts[0])}")
        print(f"GREEN seconds off: {dict(counts[1])}")
    finally:
        engine.close()


if __name__ == "__main__":
    main()
