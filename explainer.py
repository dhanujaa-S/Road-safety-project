"""Plain-English explanations for VRU safety layer actions."""

from __future__ import annotations

from typing import Optional


def explain_safety_action(
    action_type: str,
    road: str,
    duration_sec: Optional[float] = None,
    pedestrian_count: Optional[int] = None,
    risk_score: Optional[float] = None,
) -> str:
    """Return a concise, human-readable explanation for a safety action."""
    if action_type == "clearance_extension":
        dur = f"{duration_sec:.0f} s" if duration_sec is not None else "2 s"
        count = pedestrian_count if pedestrian_count is not None else 1
        noun = "person" if count == 1 else "people"
        return f"Extended pedestrian clearance by {dur}: {count} {noun} still on {road} crosswalk"

    if action_type == "filtering_flush":
        dur = f"{duration_sec:.0f} s" if duration_sec is not None else "3 s"
        return f"Delayed conflicting phase by {dur}: two-wheeler filtering detected on {road}"

    if action_type == "lpi":
        dur = f"{duration_sec:.0f} s" if duration_sec is not None else "4 s"
        count = pedestrian_count if pedestrian_count is not None else 0
        return f"Activated {dur} Lead Pedestrian Interval on {road}: {count} pedestrians waiting"

    if action_type == "near_miss_damping":
        risk = f"{risk_score:.2f}" if risk_score is not None else "high"
        return f"Reduced phase-switch aggressiveness on {road}: near-miss risk score {risk}"

    return "Normal operation: no safety intervention required"
