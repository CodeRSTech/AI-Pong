"""Movement shaping for the experimental score-priority fitness policy."""

import math
from numbers import Integral


INITIAL_MOVEMENT_WEIGHT = 20.0
FINAL_MOVEMENT_WEIGHT = 2.0


def movement_fraction(moves: int, physical_steps: int) -> float:
    """Return actual movement per physical opportunity, or zero without a step count.

    Raises:
        ValueError: If the counts are invalid or exceed the available steps.
    """
    for name, value in (("moves", moves), ("physical_steps", physical_steps)):
        if isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= value <= 2**31 - 1:
            raise ValueError(f"{name} must be a nonnegative integer no greater than 2**31 - 1.")
    if physical_steps == 0:
        return 0.0
    if moves > physical_steps:
        raise ValueError("Movement count cannot exceed physical steps.")
    return moves / physical_steps


def movement_weight(progress: float) -> float:
    """Interpolate the bounded movement weight from population progress.

    Raises:
        ValueError: If progress is not finite or is outside [0, 1].
    """
    if not math.isfinite(progress) or not 0 <= progress <= 1:
        raise ValueError("Movement progress must be finite and in [0, 1].")
    return INITIAL_MOVEMENT_WEIGHT + (FINAL_MOVEMENT_WEIGHT - INITIAL_MOVEMENT_WEIGHT) * progress


def movement_reward(fraction: float, weight: float) -> float:
    """Apply a normalized, saturating movement curve and a bounded weight.

    Raises:
        ValueError: If fraction or weight is outside its supported range.
    """
    if not math.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("Movement fraction must be finite and in [0, 1].")
    if not math.isfinite(weight) or not FINAL_MOVEMENT_WEIGHT <= weight <= INITIAL_MOVEMENT_WEIGHT:
        raise ValueError("Movement weight is outside its supported range.")
    return weight * 1.5 * fraction / (0.5 + fraction)
