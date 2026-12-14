import random

import pytest

from src.components.serves import ServeGeometry, is_serve_reachable, predict_ball_landing_x, spawn_bounds
from src.game import Game
from src.ga.player import IndividualPlayer
from src.ga.validation import EliteValidator
from src.variables import VARIABLES


def sample_rate(geometry, direction, count=20000):
    rng = random.Random(971)
    bounds = spawn_bounds(geometry, direction)
    missed = 0
    for _ in range(count):
        x = rng.uniform(bounds.x_min, bounds.x_max)
        y = rng.uniform(bounds.y_min, bounds.y_max)
        vx = rng.uniform(geometry.vx_fraction_min, geometry.vx_fraction_max)
        vx *= geometry.ball_speed_magnitude * rng.choice((-1, 1))
        vy = direction * (geometry.ball_speed_magnitude - abs(vx))
        paddle = rng.uniform(geometry.paddle_width / 2, geometry.width - geometry.paddle_width / 2)
        missed += not is_serve_reachable(geometry, x, y, vx, vy, paddle)
        assert geometry.ball_width / 2 < x < geometry.width - geometry.ball_width / 2
        assert geometry.paddle_height + geometry.ball_height / 2 < y
        assert y < geometry.height - geometry.paddle_height - geometry.ball_height / 2
    return missed / count


@pytest.mark.parametrize("direction", [-1, 1])
def test_default_unsaveable_rate(direction):
    geometry = ServeGeometry(VARIABLES["WIDTH"], VARIABLES["HEIGHT"], VARIABLES["PADDLE_WIDTH"],
                             10, VARIABLES["SPEED"], 12, 12, 5)
    assert 0.002 <= sample_rate(geometry, direction) <= 0.025


@pytest.mark.parametrize("geometry", [
    ServeGeometry(350, 500, 60, 10, 2, 8, 8, 5),
    ServeGeometry(600, 650, 100, 10, 3.5, 16, 16, 5),
    ServeGeometry(476, 500, 180, 10, 4, 18, 18, 5),
    ServeGeometry(400, 500, 120, 10, 8, 8, 8, 5),
])
@pytest.mark.parametrize("direction", [-1, 1])
def test_varied_geometry_stays_in_bounds_and_has_low_rate(geometry, direction):
    assert sample_rate(geometry, direction, 10000) <= 0.025


def test_full_region_when_every_paddle_can_reach():
    geometry = ServeGeometry(100, 100, 100, 10, 10, 10, 10, 5)
    bounds = spawn_bounds(geometry, 1)
    assert bounds.x_min == pytest.approx(5)
    assert bounds.x_max == pytest.approx(95)
    assert bounds.y_min == pytest.approx(15)
    assert bounds.y_max == pytest.approx(85)
    assert sample_rate(geometry, 1, 1000) == 0


def test_extreme_geometry_reports_unattainable_target_without_invalid_bounds():
    geometry = ServeGeometry(700, 500, 80, 10, 3, 12, 12, 5)
    bounds = spawn_bounds(geometry, 1)
    assert bounds.estimated_unsaveable_rate > geometry.target_unsaveable_rate
    assert 0.04 < sample_rate(geometry, 1, 10000) < 0.08


@pytest.mark.parametrize("kwargs", [
    {"width": 12}, {"height": 32}, {"paddle_speed": 0},
    {"ball_speed_magnitude": float("inf")}, {"target_unsaveable_rate": -0.1},
    {"vx_fraction_max": 1}, {"ball_speed_magnitude": 1e-320},
])
def test_invalid_serve_geometry_is_rejected(kwargs):
    values = dict(width=476, height=500, paddle_width=80, paddle_height=10, paddle_speed=2.5,
                  ball_width=12, ball_height=12, ball_speed_magnitude=5)
    values.update(kwargs)
    with pytest.raises(ValueError):
        ServeGeometry(**values)


def test_reflected_landing_and_physical_speed_bound():
    geometry = ServeGeometry(100, 200, 20, 10, 2.5, 10, 10, 5)
    landing, steps = predict_ball_landing_x(geometry, 80, 135, 4, 5)
    assert steps == 10
    assert landing == pytest.approx(70)
    assert is_serve_reachable(geometry, 80, 135, 4, 5, 40)
    assert not is_serve_reachable(geometry, 80, 135, 4, 5, 10)


def test_scenario_bounds_are_shared_and_deterministic():
    validator = EliteValidator(seed=12, games=40)
    scenarios = validator.scenarios_for(3)
    assert scenarios == validator.scenarios_for(3)
    for scenario in scenarios:
        bounds = spawn_bounds(validator.serve_geometry, scenario.ball_vertical_direction)
        assert bounds.x_min <= scenario.ball_x <= bounds.x_max
        assert bounds.y_min <= scenario.ball_y <= bounds.y_max


def test_zone_serve_counters_match_actual_receiving_paddle():
    zone = Game([IndividualPlayer()]).zones[0]
    zone.ai_paddle.pos_x = zone.ai_paddle.width / 2
    zone.cpu_paddle.pos_x = zone.WIDTH - zone.cpu_paddle.width / 2
    ai, cpu = zone.serves_unsaveable_ai, zone.serves_unsaveable_cpu
    initial = zone.serves_total
    for _ in range(100):
        zone.respawn_ball(zone.ball)
        ball = zone.ball
        paddle = zone.ai_paddle if ball.speed.y > 0 else zone.cpu_paddle
        miss = not is_serve_reachable(zone.serve_geometry, ball.pos_x, ball.pos_y,
                                      ball.speed.x, ball.speed.y, paddle.pos_x)
        ai += miss and ball.speed.y > 0
        cpu += miss and ball.speed.y < 0
    # The initial serve happened before the paddles were moved.
    assert zone.serves_total == initial + 100
    assert zone.serves_unsaveable_ai == ai
    assert zone.serves_unsaveable_cpu == cpu
