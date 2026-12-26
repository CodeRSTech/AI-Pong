import math
from copy import deepcopy

import numpy as np
import pytest

from src.components.geometry import Vec2
from src.fast_forward import FAST_FORWARD_POLICY, multiplier
from src.ga.network import BatchedPopulationBrain
from src.ga.player import IndividualPlayer
from src.game import Game


@pytest.mark.parametrize("angle,expected", [(0, 5), (1, 73 / 15), (10, 11 / 3), (30, 1), (90, 1)])
def test_multiplier(angle, expected):
    radians = math.radians(angle)
    assert multiplier(math.cos(radians), math.sin(radians)) == pytest.approx(expected)


@pytest.mark.parametrize("vx,vy", [(0, 0), (float("nan"), 1), (1, float("inf"))])
def test_invalid_velocity(vx, vy):
    with pytest.raises(ValueError, match="finite and nonzero"):
        multiplier(vx, vy)


def test_subset_inference_preserves_player_indices():
    players = [IndividualPlayer() for _ in range(4)]
    inputs = np.random.default_rng(42).normal(size=(4, 7)).astype(np.float32)
    brain = BatchedPopulationBrain(players)
    expected = brain.predict_batch(inputs)
    assert np.array_equal(brain.predict_batch(inputs[[3, 1]], [3, 1]), expected[[3, 1]])


def test_independent_zones_recompute_every_decision_and_reset():
    game = Game([IndividualPlayer(), IndividualPlayer()], timeout=-1)
    counts = [0, 0]
    for i, zone in enumerate(game.zones):
        zone.ball.speed = Vec2(5, 0) if i == 0 else Vec2(0, 5)
        original = zone.update

        def update(step_delta, index=i, advance=original):
            counts[index] += 1
            advance(step_delta)

        zone.update = update
    game.step(0.1)
    assert counts == [5, 1]
    assert game.time_running == pytest.approx(0.1)
    game._time_credit[0] = 0.3
    game.configure_epoch(game.players, timeout=1)
    assert game._time_credit == [0, 0]
    assert game.time_running == 0


def test_multiplier_changes_immediately_after_physical_step():
    game = Game([IndividualPlayer()], timeout=-1)
    zone = game.zones[0]
    zone.ball.speed = Vec2(5, 0)
    calls = []

    def update(step_delta):
        calls.append(1)
        zone.ball.speed = Vec2(0, 5)

    zone.update = update
    game.step(0.1)
    assert len(calls) == 1
    assert game._time_credit[0] == pytest.approx(0.8)
    game.step(0.1)
    assert len(calls) == 2
    assert game._time_credit[0] == pytest.approx(0.8)


def test_fractional_work_is_not_rounded_each_tick():
    game = Game([IndividualPlayer()], timeout=-1)
    zone = game.zones[0]
    zone.ball.speed = Vec2(math.cos(math.radians(15)), math.sin(math.radians(15)))
    calls = []
    zone.update = lambda step_delta: calls.append(1)
    for _ in range(10):
        game.step(0.1)
    assert len(calls) == 30
    assert game._time_credit[0] == pytest.approx(0, abs=1e-12)
    assert FAST_FORWARD_POLICY["version"] == 1


def test_scheduled_steps_match_ordinary_decisions_without_velocity_scaling():
    player = IndividualPlayer()
    scheduled = Game([player], timeout=-1)
    ordinary = Game([deepcopy(player)], timeout=-1)
    for game in (scheduled, ordinary):
        game.zones[0].ball.center = (238, 250)
        game.zones[0].ball.speed = Vec2(5, 0)
    observed = []
    zone = scheduled.zones[0]
    original = zone.ai_player.look_into

    def observe(current_zone, target):
        original(current_zone, target)
        observed.append(target.copy())

    zone.ai_player.look_into = observe
    scheduled.step(0.1)
    for _ in range(5):
        ordinary.step_physical(0.1)
    assert len(observed) == 5
    assert all(row[5] == pytest.approx(1) and row[6] == pytest.approx(0) for row in observed)
    actual, expected = scheduled.zones[0], ordinary.zones[0]
    assert (actual.ball.pos_x, actual.ball.pos_y) == pytest.approx((expected.ball.pos_x, expected.ball.pos_y))
    assert actual.ai_paddle.pos_x == pytest.approx(expected.ai_paddle.pos_x)
    assert actual.ai_player.scores == expected.ai_player.scores


def test_wall_reaction_matches_same_physical_steps_with_fast_forward():
    """Fast-forward changes wall-clock timing, not the physical reaction window."""
    player = IndividualPlayer()
    scheduled = Game([player], timeout=-1, difficulty=5)
    ordinary = Game([deepcopy(player)], timeout=-1, difficulty=5)
    for game in (scheduled, ordinary):
        zone = game.zones[0]
        zone.ball.center = (zone.WIDTH - zone.ball.width / 2 + 0.1, 150)
        zone.ball.speed = Vec2(5, -0.5)
        zone.cpu_paddle.pos_x = 100

    for _ in range(10):
        scheduled.step(0.1)
    steps = scheduled.zones[0].physical_steps
    assert steps > 10
    for _ in range(steps):
        ordinary.step_physical(0.1)

    actual, expected = scheduled.zones[0], ordinary.zones[0]
    assert actual.cpu_moves == expected.cpu_moves
    assert actual.cpu_paddle.pos_x == pytest.approx(expected.cpu_paddle.pos_x)
    assert actual.ball.center == pytest.approx(expected.ball.center)
    assert actual._cpu_reaction_y == pytest.approx(expected._cpu_reaction_y)


def test_timeout_counts_normal_ticks_for_mixed_angles():
    game = Game([IndividualPlayer(), IndividualPlayer()], timeout=0.3)
    game.zones[0].ball.speed = Vec2(5, 0)
    game.zones[1].ball.speed = Vec2(0, 5)
    counts = [0, 0]
    for i, zone in enumerate(game.zones):
        def update(step_delta, index=i):
            counts[index] += 1
        zone.update = update
    game.run_steps(100, 0.1)
    assert counts == [15, 3]
    assert game.time_running == pytest.approx(0.3)
