"""Construct serves with a conservative idealized paddle-reachability margin.

The continuous reflection model does not model discrete collision handling or
the behavior of an actual controller.
"""

import math
import random
from dataclasses import dataclass
from functools import lru_cache

from src.variables import VARIABLES, validate_difficulty


@dataclass(frozen=True)
class ServeGeometry:
    """Court dimensions, movement speeds, and requested serve difficulty.

    Dimensions and speeds must be positive, the ball and paddles must fit the
    court, and horizontal speed fractions must be ordered in ``[0, 1)``.
    Invalid geometry or difficulty raises ``ValueError``.
    """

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
    difficulty: float = VARIABLES["DIFFICULTY"]

    def __post_init__(self):
        values = (
            self.width, self.height, self.paddle_width, self.paddle_height,
            self.paddle_speed, self.ball_width, self.ball_height, self.ball_speed_magnitude,
            self.vx_fraction_min, self.vx_fraction_max,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Serve geometry values must be finite.")
        if (min(values[:8]) <= 0 or self.paddle_width > self.width
                or self.ball_width >= self.width
                or 2 * self.paddle_height + self.ball_height >= self.height):
            raise ValueError("Serve geometry must fit the ball and paddles within the court.")
        if not 0 <= self.vx_fraction_min <= self.vx_fraction_max < 1:
            raise ValueError("Horizontal speed fractions must be ordered in [0, 1).")
        validate_difficulty(self.difficulty)
        vertical_speed = self.ball_speed_magnitude * (1 - self.vx_fraction_max)
        if (vertical_speed == 0 or not math.isfinite(self.height / vertical_speed)
                or not math.isfinite(2 * (self.width - self.ball_width))):
            raise ValueError("Serve geometry and speed must yield finite arrival calculations.")


@dataclass(frozen=True)
class SpawnBounds:
    """Spawn envelopes and achievable margin; x and velocity are correlated."""

    x_min: float
    x_max: float
    y_min: float
    y_max: float
    effective_serve_forgiveness: float


@dataclass(frozen=True)
class Serve:
    """A complete initial ball state in simulation coordinates."""

    x: float
    y: float
    vx: float
    vy: float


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
    """Resolve a far-court band and effective slack or reject impossible geometry.

    ``vertical_direction`` is -1 for the top paddle or 1 for the bottom.
    Raise ``ValueError`` if even zero slack cannot satisfy this conservative
    ideal model. The reported effective fraction can be below the requested one.

    The horizontal bounds are an envelope, not an independent spawn rectangle:
    the sampled x depends on velocity and the reflected landing.
    """
    if vertical_direction not in (-1, 1):
        raise ValueError("vertical_direction must be -1 or 1.")
    left = math.nextafter(geometry.ball_width / 2, math.inf)
    right = math.nextafter(geometry.width - geometry.ball_width / 2, -math.inf)
    top = math.nextafter(geometry.paddle_height + geometry.ball_height / 2, math.inf)
    bottom = math.nextafter(geometry.height - geometry.paddle_height - geometry.ball_height / 2, -math.inf)
    if left > right or top > bottom:
        raise ValueError("Court has no valid spawn region.")

    distance = bottom - top
    vy_max = geometry.ball_speed_magnitude * (1 - geometry.vx_fraction_min)
    speed = min(float(geometry.paddle_speed), max(2.0, float(geometry.paddle_speed)))
    catch_margin = (geometry.paddle_width + geometry.ball_width) / 2
    # A centered landing minimizes the greater distance from either paddle stop.
    required = max(0.0, (geometry.width - geometry.paddle_width) / 2 - catch_margin)
    available = distance / vy_max * speed
    if available < required:
        raise ValueError("Serve geometry cannot provide ideal reachability even at zero forgiveness.")
    maximum = 1.0 if required == 0 else max(0.0, 1.0 - required / available)
    requested = 1.0 - geometry.difficulty / 10.0
    effective = min(requested, maximum)
    if required:
        # Reserve a representable safety margin before constructing a
        # degenerate band at the maximum achievable forgiveness.
        if effective == maximum and maximum > 0:
            effective = math.nextafter(maximum, 0.0)
        minimum_distance = required * vy_max / (speed * (1.0 - effective))
    else:
        minimum_distance = 0.0
    # Retain part of the far half of the court, collapsing only at the limit.
    minimum_distance = min(distance, (distance + minimum_distance) / 2)
    if vertical_direction > 0:
        y_min, y_max = top, max(top, bottom - minimum_distance)
    else:
        y_min, y_max = min(bottom, top + minimum_distance), bottom
    return SpawnBounds(left, right, y_min, y_max, effective)


def sample_serve(geometry: ServeGeometry, vertical_direction: int, rng=random) -> Serve:
    """Sample a velocity and a reachable reflected landing, then invert it to x.

    ``rng`` supplies ``random``, ``uniform`` and ``choice`` like ``random.Random``.
    The result includes position and velocity in y-down coordinates. The
    continuous ideal guarantee applies to both legal paddle endpoints and does
    not predict actual gameplay. Invalid or impossible geometry raises
    ``ValueError``; a failed numerical inversion raises ``RuntimeError``.
    """
    bounds = spawn_bounds(geometry, vertical_direction)
    y = rng.uniform(bounds.y_min, bounds.y_max)
    fraction = rng.uniform(geometry.vx_fraction_min, geometry.vx_fraction_max)
    vx = rng.choice((-1, 1)) * fraction * geometry.ball_speed_magnitude
    vy = vertical_direction * geometry.ball_speed_magnitude * (1 - fraction)
    plane = (geometry.height - geometry.paddle_height - geometry.ball_height / 2
             if vertical_direction > 0 else geometry.paddle_height + geometry.ball_height / 2)
    steps = (plane - y) / vy
    # Use the fastest possible vertical speed, not this serve's actual speed.
    minimum_steps = abs(plane - y) / (geometry.ball_speed_magnitude * (1 - geometry.vx_fraction_min))
    reach = ((1 - bounds.effective_serve_forgiveness) * minimum_steps * geometry.paddle_speed
             + (geometry.paddle_width + geometry.ball_width) / 2)
    half = geometry.paddle_width / 2
    left = geometry.ball_width / 2
    span = geometry.width - geometry.ball_width
    safe_min = max(left, geometry.width - half - reach)
    safe_max = min(geometry.width - left, half + reach)

    # The reflected image of the entire x interval is a continuous interval.
    # Include wall turning points before intersecting it with the safe landings.
    shift = (vx * steps) % (2 * span)

    def fold(value):
        phase = value % (2 * span)
        return span - abs(phase - span)

    images = [fold(shift), fold(shift + span)]
    for wall in (span, 2 * span, 3 * span):
        if shift <= wall <= shift + span:
            images.append(fold(wall))
    landing_min = max(safe_min - left, min(images))
    landing_max = min(safe_max - left, max(images))
    if landing_min > landing_max:
        if landing_min - landing_max > 1e-10 * max(1.0, span):
            raise RuntimeError("Unable to construct an ideal-reachable serve for this geometry.")
        # A mathematically degenerate intersection can invert by a few ULPs.
        landing_min = landing_max = (landing_min + landing_max) / 2
    landing = rng.uniform(landing_min, landing_max)
    candidates = []
    for phase in (landing, -landing):
        for turn in range(3):
            initial = phase + 2 * span * turn - shift
            if -1e-10 * span <= initial <= span * (1 + 1e-10):
                candidates.append(min(span, max(0.0, initial)))
    if not candidates:
        raise RuntimeError("Unable to invert the reflected serve trajectory.")
    x = left + rng.choice(candidates)
    x = min(bounds.x_max, max(bounds.x_min, x))
    return Serve(x, y, vx, vy)
