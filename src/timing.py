"""Shared simulation timing calculations."""

import math


def valid_timing(fps: float, speed: float, steps_per_frame: int) -> bool:
    """Return whether the simulation timing values have a finite positive product."""
    return not (
        not math.isfinite(fps)
        or not math.isfinite(speed)
        or fps <= 0
        or speed <= 0
        or not math.isfinite(fps * speed)
        or steps_per_frame < 1
        or not math.isfinite(fps * speed * steps_per_frame)
    )


def simulation_delta(fps: float, speed: float, steps_per_frame: int) -> float:
    """Return the simulation time advanced by one physical step."""
    return 1.0 / (fps * speed * steps_per_frame)
