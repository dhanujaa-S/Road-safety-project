"""Exercise the real Streamlit dashboard and summarize its rendered signal table."""

from __future__ import annotations

import argparse
import logging
import os
from collections import Counter
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import streamlit as st
from streamlit.testing.v1 import AppTest

from src.config import ROADS
from src.simulation import TrafficSimulationEngine


def main() -> None:
    """Click Start and stop after the requested simulated seconds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=180)
    parser.add_argument("--debug", action="store_true", help="Enable the dashboard debug expander")
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error("--seconds must be positive")
    logging.disable(logging.WARNING)
    counts = {road: Counter({"GREEN": 0, "YELLOW": 0, "ALL_RED": 0}) for road in ROADS}
    all_red_run = 0.0
    longest_all_red = 0.0
    max_step_wall = 0.0
    started = time.perf_counter()
    original_step = TrafficSimulationEngine.step
    original_dataframe = st.dataframe

    def observe_step(self: TrafficSimulationEngine, dt_sec: float = 1.0):
        """Record post-step states and stop the automatic reruns at the target."""
        nonlocal all_red_run, longest_all_red, max_step_wall
        output = original_step(self, dt_sec)
        snapshot = output.signal_snapshot
        all_red = all(state == "RED" for state in snapshot.road_states.values())
        all_red_run = all_red_run + dt_sec if all_red else 0.0
        longest_all_red = max(longest_all_red, all_red_run)
        max_step_wall = max(max_step_wall, output.step_wall_sec)
        for road, state in snapshot.road_states.items():
            if all_red:
                counts[road]["ALL_RED"] += dt_sec
            elif state in ("GREEN", "YELLOW"):
                counts[road][state] += dt_sec
        if output.elapsed_sim_sec >= args.seconds:
            st.session_state.is_running = False
        return output

    def observe_dataframe(data, *args, **kwargs):
        """Print the actual signal table as rendered by the app."""
        if hasattr(data, "columns") and {"Road", "Signal"}.issubset(data.columns):
            time_sec = st.session_state.last_output.elapsed_sim_sec
            if time_sec % 10 == 0:
                print(f"Sim time {time_sec:.1f}s", flush=True)
                print(data[["Road", "Signal"]].to_string(index=False), flush=True)
                snap = st.session_state.last_output.signal_snapshot
                print(
                    f"phase={snap.phase_state} active={snap.active_road} "
                    f"remaining={snap.remaining_sec} hold={snap.safety_hold} "
                    f"hold_timer={snap.safety_hold_remaining_sec} "
                    f"budget={snap.clearance_extension_budget_sec}",
                    flush=True,
                )
        return original_dataframe(data, *args, **kwargs)

    TrafficSimulationEngine.step = observe_step
    st.dataframe = observe_dataframe
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=900)
    try:
        app.run()
        if app.exception:
            raise RuntimeError(str(app.exception))
        if args.debug:
            next(box for box in app.sidebar.checkbox if box.label == "Show signal debug").check()
            app.run()
            if app.exception:
                raise RuntimeError(str(app.exception))
        if args.seconds > 1:
            next(button for button in app.sidebar.button if "Start" in button.label).click()
            app.run(timeout=900)
        if app.exception:
            raise RuntimeError(str(app.exception))
        print("Post-step sampled seconds (ALL_RED includes LPI):", flush=True)
        for road in ROADS:
            print(f"{road}: {dict(counts[road])}", flush=True)
        print(f"Longest consecutive all-red samples: {longest_all_red:.1f}s")
        print(f"Maximum engine step wall time: {max_step_wall:.3f}s")
        print(f"Total AppTest wall time: {time.perf_counter() - started:.1f}s")
    finally:
        TrafficSimulationEngine.step = original_step
        st.dataframe = original_dataframe
        if "engine" in app.session_state:
            app.session_state.engine.close()


if __name__ == "__main__":
    main()
