"""Verify ideal serve geometry, sampling, and shared validation behavior."""

import random

import pytest

from src.components.serves import (
    ServeGeometry, is_serve_reachable, predict_ball_landing_x, sample_serve, spawn_bounds,
)
from src.game import Game
from src.ga.player import IndividualPlayer
from src.ga.validation import EliteValidator
from src.variables import VARIABLES, validate_difficulty


@pytest.mark.parametrize("geometry", [
    ServeGeometry(476, 500, 80, 10, 2.5, 12, 12, 5),
    ServeGeometry(576, 775, 80, 10, 2.5, 12, 12, 5),
    ServeGeometry(350, 500, 60, 10, 2, 8, 8, 5),
    ServeGeometry(600, 650, 100, 10, 3.5, 16, 16, 5),
    ServeGeometry(476, 500, 180, 10, 4, 18, 18, 5),
    ServeGeometry(400, 500, 120, 10, 8, 8, 8, 5),
])
@pytest.mark.parametrize("direction", [-1, 1])
def test_sampled_serves_meet_ideal_margin_from_both_paddle_endpoints(geometry, direction):
    """The farther of the two legal endpoints bounds every possible paddle start."""
    rng = random.Random(971)
    bounds = spawn_bounds(geometry, direction)
    assert bounds.effective_serve_forgiveness == pytest.approx(0.25)
    for _ in range(5000):
        serve = sample_serve(geometry, direction, rng)
        landing, _ = predict_ball_landing_x(geometry, serve.x, serve.y, serve.vx, serve.vy)
        plane = (geometry.height - geometry.paddle_height - geometry.ball_height / 2
                 if direction > 0 else geometry.paddle_height + geometry.ball_height / 2)
        minimum_steps = abs(plane - serve.y) / (geometry.ball_speed_magnitude * (1 - geometry.vx_fraction_min))
        reach = ((1 - bounds.effective_serve_forgiveness) * minimum_steps * geometry.paddle_speed
                 + (geometry.paddle_width + geometry.ball_width) / 2)
        assert bounds.x_min <= serve.x <= bounds.x_max
        assert bounds.y_min <= serve.y <= bounds.y_max
        for paddle in (geometry.paddle_width / 2, geometry.width - geometry.paddle_width / 2):
            assert abs(landing - paddle) <= reach + 1e-9
            assert is_serve_reachable(geometry, serve.x, serve.y, serve.vx, serve.vy, paddle)


@pytest.mark.parametrize("direction", [-1, 1])
def test_increasing_forgiveness_nests_spawn_envelopes(direction):
    bounds = [spawn_bounds(ServeGeometry(576, 775, 80, 10, 2.5, 12, 12, 5, difficulty=d), direction)
              for d in (10, 7.5, 5)]
    for wider, narrower in zip(bounds, bounds[1:]):
        assert wider.x_min <= narrower.x_min <= narrower.x_max <= wider.x_max
        assert wider.y_min <= narrower.y_min <= narrower.y_max <= wider.y_max
        assert wider.effective_serve_forgiveness < narrower.effective_serve_forgiveness


@pytest.mark.parametrize("direction", [-1, 1])
def test_excessive_forgiveness_clamps_to_achievable_margin(direction):
    geometry = ServeGeometry(476, 500, 80, 10, 2.5, 12, 12, 5, difficulty=0)
    bounds = spawn_bounds(geometry, direction)
    assert 0 < bounds.effective_serve_forgiveness < 1
    assert bounds.x_min <= bounds.x_max
    assert bounds.y_min <= bounds.y_max
    for _ in range(100):
        serve = sample_serve(geometry, direction)
        landing, _ = predict_ball_landing_x(geometry, serve.x, serve.y, serve.vx, serve.vy)
        plane = 484 if direction > 0 else 16
        reach = ((1 - bounds.effective_serve_forgiveness) * abs(plane - serve.y) / 4.4 * 2.5 + 46)
        for paddle in (40, 436):
            assert abs(landing - paddle) <= reach + 1e-9
            assert is_serve_reachable(geometry, serve.x, serve.y, serve.vx, serve.vy, paddle)


def test_full_width_paddle_can_support_full_forgiveness():
    geometry = ServeGeometry(100, 100, 100, 10, 10, 10, 10, 5, difficulty=0)
    assert spawn_bounds(geometry, 1).effective_serve_forgiveness == 1
    for _ in range(100):
        serve = sample_serve(geometry, 1)
        assert is_serve_reachable(geometry, serve.x, serve.y, serve.vx, serve.vy, 50)


def test_impossible_geometry_is_rejected():
    geometry = ServeGeometry(576, 775, 80, 10, 0.1, 12, 12, 5)
    with pytest.raises(ValueError, match="zero forgiveness"):
        spawn_bounds(geometry, 1)


@pytest.mark.parametrize("paddle_width", [1, 475, 476])
def test_extreme_paddle_widths_produce_ordered_bounds(paddle_width):
    geometry = ServeGeometry(476, 500, paddle_width, 10, 5, 12, 12, 5, difficulty=0)
    for direction in (-1, 1):
        bounds = spawn_bounds(geometry, direction)
        assert bounds.x_min <= bounds.x_max
        assert bounds.y_min <= bounds.y_max
        sample_serve(geometry, direction)


@pytest.mark.parametrize("fraction", [0.12, 0.32])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("direction", [-1, 1])
def test_velocity_endpoints_obey_forgiven_budget(fraction, sign, direction):
    """Force the endpoints of the permitted velocity interval and both signs."""
    class EndpointRandom(random.Random):
        def uniform(self, low, high):
            if low == 0.12 and high == 0.32:
                return fraction
            return super().uniform(low, high)

        def choice(self, choices):
            if choices == (-1, 1):
                return sign
            return super().choice(choices)

    geometry = ServeGeometry(476, 500, 80, 10, 2.5, 12, 12, 5)
    bounds = spawn_bounds(geometry, direction)
    rng = EndpointRandom(30)
    for _ in range(100):
        serve = sample_serve(geometry, direction, rng)
        landing, _ = predict_ball_landing_x(geometry, serve.x, serve.y, serve.vx, serve.vy)
        plane = (484 if direction > 0 else 16)
        steps = abs(plane - serve.y) / (5 * 0.88)
        reach = (1 - bounds.effective_serve_forgiveness) * steps * 2.5 + 46
        assert abs(landing - 40) <= reach + 1e-9
        assert abs(landing - 436) <= reach + 1e-9


@pytest.mark.parametrize("kwargs", [
    {"width": 12}, {"height": 32}, {"paddle_speed": 0},
    {"ball_speed_magnitude": float("inf")}, {"difficulty": -0.1},
    {"vx_fraction_max": 1}, {"ball_speed_magnitude": 1e-320},
])
def test_invalid_serve_geometry_is_rejected(kwargs):
    values = dict(width=476, height=500, paddle_width=80, paddle_height=10, paddle_speed=2.5,
                  ball_width=12, ball_height=12, ball_speed_magnitude=5)
    values.update(kwargs)
    with pytest.raises(ValueError):
        ServeGeometry(**values)


@pytest.mark.parametrize("value", [-1, 11, float("nan"), float("inf"), True, "7.5", None])
def test_invalid_difficulty_is_rejected(value):
    with pytest.raises(ValueError, match="Difficulty"):
        validate_difficulty(value)


def test_reflected_landing_and_physical_speed_bound():
    geometry = ServeGeometry(100, 200, 20, 10, 2.5, 10, 10, 5)
    landing, steps = predict_ball_landing_x(geometry, 80, 135, 4, 5)
    assert steps == 10
    assert landing == pytest.approx(70)
    assert is_serve_reachable(geometry, 80, 135, 4, 5, 40)
    assert not is_serve_reachable(geometry, 80, 135, 4, 5, 10)


def test_scenario_states_are_shared_and_deterministic():
    validator = EliteValidator(seed=12, games=100, difficulty=7.5)
    scenarios = validator.scenarios_for(3)
    assert scenarios == validator.scenarios_for(3)
    zone = Game([IndividualPlayer()], difficulty=7.5).zones[0]
    for scenario in scenarios:
        validator.configure_scenario(type("GameStub", (), {"zones": [zone]})(), scenario)
        assert (zone.ball.pos_x, zone.ball.pos_y, zone.ball.speed.x, zone.ball.speed.y) == (
            scenario.ball_x, scenario.ball_y, scenario.ball_vx, scenario.ball_vy
        )
        for paddle in (40, 436):
            assert is_serve_reachable(validator.serve_geometry, scenario.ball_x, scenario.ball_y,
                                      scenario.ball_vx, scenario.ball_vy, paddle)


def test_configuring_validation_scenario_clears_previous_cpu_reaction():
    validator = EliteValidator(seed=12, games=1, difficulty=5)
    game = Game([IndividualPlayer()], difficulty=5)
    zone = game.zones[0]
    zone.ball.pos_x = zone.WIDTH - zone.ball.width / 2 + 0.1
    zone.ball.pos_y = 200
    zone.ball.speed.x, zone.ball.speed.y = 1, -2
    zone.check_collisions()
    zone.cpu_move()
    assert zone._cpu_reaction_y is not None

    validator.configure_scenario(game, validator.scenarios_for(3)[0])

    assert not zone._cpu_reaction_pending
    assert zone._cpu_reaction_y is None


def test_zone_serve_counters_remain_zero_for_extreme_paddle_positions():
    zone = Game([IndividualPlayer()], difficulty=VARIABLES["DIFFICULTY"]).zones[0]
    zone.ai_paddle.pos_x = zone.ai_paddle.width / 2
    zone.cpu_paddle.pos_x = zone.WIDTH - zone.cpu_paddle.width / 2
    for _ in range(1000):
        zone.respawn_ball(zone.ball)
    assert zone.serves_total == 1001
    assert zone.serves_unsaveable_ai == zone.serves_unsaveable_cpu == 0
