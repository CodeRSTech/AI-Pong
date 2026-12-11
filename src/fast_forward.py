"""Versioned shallow-trajectory scheduling policy."""

import math

FAST_FORWARD_POLICY = {
    "version": 1,
    "angle_from_horizontal_degrees": 30,
    "maximum_multiplier": 5,
    "mapping": "linear",
    "scheduler": "fractional_normal_time_per_physical_step",
}


def multiplier(vx: float, vy: float) -> float:
    """Return physical steps per normal-time tick for the current velocity."""
    if not math.isfinite(vx) or not math.isfinite(vy) or (vx == 0 and vy == 0):
        raise ValueError("Ball velocity must be finite and nonzero for fast-forward.")
    angle = math.atan2(abs(vy), abs(vx))
    return 1.0 + 4.0 * max(0.0, 1.0 - angle / (math.pi / 6))
