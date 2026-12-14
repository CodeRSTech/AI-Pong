"""Geometry-based serve bounds and ideal paddle interception estimates."""

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@dataclass(frozen=True)
class ServeGeometry:
    width: float
    height: float
    paddle_width: float
    paddle_height: float
    paddle_speed: float
    ball_width: float
    ball_height: float
    ball_speed_magnitude: float
    vx_fraction_min: float = 0.12
    vx_fraction_max: float = 0.32
    target_unsaveable_rate: float = 0.01

    def __post_init__(self):
        values = (
            self.width, self.height, self.paddle_width, self.paddle_height,
            self.paddle_speed, self.ball_width, self.ball_height, self.ball_speed_magnitude,
            self.vx_fraction_min, self.vx_fraction_max, self.target_unsaveable_rate,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Serve geometry values must be finite.")
        if (min(values[:8]) <= 0 or self.paddle_width > self.width
                or self.ball_width >= self.width
                or 2 * self.paddle_height + self.ball_height >= self.height):
            raise ValueError("Serve geometry must fit the ball and paddles within the court.")
        if not 0 <= self.vx_fraction_min <= self.vx_fraction_max < 1:
            raise ValueError("Horizontal speed fractions must be ordered in [0, 1).")
        if not 0 <= self.target_unsaveable_rate <= 1:
            raise ValueError("target_unsaveable_rate must be in [0, 1].")
        vertical_speed = self.ball_speed_magnitude * (1 - self.vx_fraction_max)
        if (vertical_speed == 0 or not math.isfinite(self.height / vertical_speed)
                or not math.isfinite(2 * (self.width - self.ball_width))):
            raise ValueError("Serve geometry and speed must yield finite arrival calculations.")


@dataclass(frozen=True)
class SpawnBounds:
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    estimated_unsaveable_rate: float


def predict_ball_landing_x(geometry: ServeGeometry, x: float, y: float, vx: float, vy: float):
    """Return ideal reflected landing x and continuous arrival steps."""
    if not all(math.isfinite(value) for value in (x, y, vx, vy)) or vy == 0:
        raise ValueError("Ball position and velocity must be finite, with nonzero vy.")
    if not (geometry.ball_width / 2 <= x <= geometry.width - geometry.ball_width / 2
            and geometry.paddle_height + geometry.ball_height / 2 <= y
            <= geometry.height - geometry.paddle_height - geometry.ball_height / 2):
        raise ValueError("Ball center must be within the wall and paddle collision planes.")
    plane = (geometry.height - geometry.paddle_height - geometry.ball_height / 2
             if vy > 0 else geometry.paddle_height + geometry.ball_height / 2)
    steps = (plane - y) / vy
    projected_x = x + vx * steps
    if not math.isfinite(steps) or not math.isfinite(projected_x):
        raise ValueError("Ball velocity must yield finite arrival calculations.")
    left = geometry.ball_width / 2
    span = geometry.width - geometry.ball_width
    phase = (projected_x - left) % (2 * span)
    return left + span - abs(phase - span), steps


def is_serve_reachable(geometry: ServeGeometry, x: float, y: float, vx: float, vy: float,
                       paddle_x: float) -> bool:
    """Test ideal interception at the speed cap, not the CPU's damped tracking."""
    half = geometry.paddle_width / 2
    if not math.isfinite(paddle_x) or not half <= paddle_x <= geometry.width - half:
        raise ValueError("Paddle center must be within its travel bounds.")
    landing, steps = predict_ball_landing_x(geometry, x, y, vx, vy)
    speed = max(2.0, geometry.paddle_speed) if vy > 0 else geometry.paddle_speed
    return abs(landing - paddle_x) <= steps * speed + half + geometry.ball_width / 2


@lru_cache(maxsize=128)
def spawn_bounds(geometry: ServeGeometry, vertical_direction: int) -> SpawnBounds:
    """Calibrate a uniform rectangle for uniformly distributed paddle centers and velocities.

    Midpoint quadrature integrates out the paddle center exactly. The rectangle extends
    from the far collision plane toward the receiver. Calibration is cached per geometry.
    """
    if vertical_direction not in (-1, 1):
        raise ValueError("vertical_direction must be -1 or 1.")
    left = math.nextafter(geometry.ball_width / 2, math.inf)
    right = math.nextafter(geometry.width - geometry.ball_width / 2, -math.inf)
    top = math.nextafter(geometry.paddle_height + geometry.ball_height / 2, math.inf)
    bottom = math.nextafter(geometry.height - geometry.paddle_height - geometry.ball_height / 2, -math.inf)
    if left > right or top > bottom:
        raise ValueError("Court has no valid spawn region.")
    paddle_span = geometry.width - geometry.paddle_width
    if paddle_span == 0:
        return SpawnBounds(left, right, top, bottom, 0.0)

    n = 32
    q = (np.arange(n, dtype=float) + 0.5) / n
    center = geometry.width / 2
    xs = (2 * q - 1)[:, None, None]
    fractions = geometry.vx_fraction_min + (geometry.vx_fraction_max - geometry.vx_fraction_min) * q
    # Equal weight for each horizontal sign.
    vx = np.concatenate((-fractions, fractions))[None, :, None] * geometry.ball_speed_magnitude
    vy = geometry.ball_speed_magnitude * (1 - np.abs(vx) / geometry.ball_speed_magnitude)
    ys = q[None, None, :]
    paddle_min = geometry.paddle_width / 2
    paddle_max = geometry.width - paddle_min
    radius = geometry.paddle_width / 2 + geometry.ball_width / 2
    speed = max(2.0, geometry.paddle_speed) if vertical_direction > 0 else geometry.paddle_speed
    span = geometry.width - geometry.ball_width

    def rate(x_fraction, y_fraction, x_center):
        distance = (bottom - top) * (1 - y_fraction * ys)
        steps = distance / vy
        half_range = min(x_center - left, right - x_center)
        initial_x = x_center + xs * half_range * x_fraction
        phase = np.remainder(initial_x - geometry.ball_width / 2 + vx * steps, 2 * span)
        landing = geometry.ball_width / 2 + span - np.abs(phase - span)
        with np.errstate(over="ignore"):
            reach = np.minimum(speed * steps, geometry.width) + radius
        covered = np.maximum(0, np.minimum(paddle_max, landing + reach)
                             - np.maximum(paddle_min, landing - reach))
        return float(np.mean(1 - covered / paddle_span))

    target = geometry.target_unsaveable_rate
    full_rate = rate(1.0, 1.0, center)
    minimum = rate(0.0, 0.0, center)
    if full_rate > target and minimum > target * 1.25:
        # Some geometries are better served from off-center because the side
        # wall folds both horizontal velocity signs toward the court interior.
        candidates = np.linspace(left, center, 33)
        estimates = [(rate(0.0, 0.0, float(x)), float(x)) for x in candidates]
        feasible = [item for item in estimates if item[0] <= target * 0.95]
        minimum, best_center = (max(feasible, key=lambda item: item[1]) if feasible
                                else min(estimates))
        center = best_center if vertical_direction > 0 else geometry.width - best_center
        center = max(left, min(right, center))
    if full_rate <= target:
        x_fraction, fraction = 1.0, 1.0
    elif minimum > target * 1.25:
        x_fraction, fraction = 0.0, 0.0
    else:
        # A small tolerance permits a useful rectangle when the exact target is
        # just below the best physically attainable rate.
        target = max(target, minimum * 1.15)
        lo, hi = 0.0, 1.0
        for _ in range(24):
            mid = (lo + hi) / 2
            if rate(mid, 0.0, center) < target:
                lo = mid
            else:
                hi = mid
        x_fraction = lo * 0.75
        lo, hi = 0.0, 1.0
        for _ in range(24):
            mid = (lo + hi) / 2
            if rate(x_fraction, mid, center) < target:
                lo = mid
            else:
                hi = mid
        fraction = (lo + hi) / 2

    if vertical_direction > 0:
        y_min, y_max = top, top + fraction * (bottom - top)
    else:
        y_min, y_max = bottom - fraction * (bottom - top), bottom
    half_range = min(center - left, right - center)
    x_min = center - x_fraction * half_range
    x_max = center + x_fraction * half_range
    return SpawnBounds(x_min, x_max, y_min, y_max, rate(x_fraction, fraction, center))
