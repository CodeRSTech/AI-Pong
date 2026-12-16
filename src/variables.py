# src/variables.py
"""
Global configuration and activation function lookup.
"""

import math
from numbers import Real

VARIABLES = {
    'WIDTH': 476,
    'HEIGHT': 500,
    'PADDLE_WIDTH': 80,
    'DIFFICULTY': 7.5,
    'FPS': 144,  # Logical updates per second (used to set Arcade update rate)
    'TIME_OUT': 12,  # Seconds per generation; -1 for infinite
    'SPEED': 2.5,  # Multiplier for the update rate
    'STEPS_PER_FRAME': 15,  # Simulation steps executed for each Arcade update
    'PANEL_WIDTH': 640,
}


def validate_difficulty(difficulty: Real) -> None:
    """Require a finite, non-boolean difficulty between 0 and 10 inclusive."""
    if (
        isinstance(difficulty, bool)
        or not isinstance(difficulty, Real)
        or not math.isfinite(difficulty)
        or not 0 <= difficulty <= 10
    ):
        raise ValueError("Difficulty must be a finite real number between 0 and 10.")


def validate_paddle_width(paddle_width: Real, court_width: Real) -> None:
    """Require a finite, positive paddle width that fits inside the court."""
    if (
        isinstance(paddle_width, bool)
        or not isinstance(paddle_width, Real)
        or not math.isfinite(paddle_width)
        or paddle_width <= 0
        or paddle_width > court_width
    ):
        raise ValueError("Paddle width must be finite, positive, and no wider than the court.")