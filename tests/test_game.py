import random
from copy import deepcopy
from types import SimpleNamespace

import pytest

from src.game import Game, _PongWindow
from src.components.geometry import Vec2
from src.components.colors import CPU_ACCENT, PLAYER_ACCENT
from src.ga.player import IndividualPlayer
from src.timing import simulation_delta


def test_headless_epoch_runs_and_returns_players():
    players = [IndividualPlayer() for _ in range(3)]
    game = Game(players, width=400, height=500, timeout=0.5)
    result = game.run_headless(step_delta=1 / 60)
    assert result == players
    assert game.is_finished


def test_step_moves_the_ball():
    game = Game([IndividualPlayer()], width=400, height=500, timeout=-1)
    ball = game.zones[0].ball
    before = (ball.pos_x, ball.pos_y)
    game.step(1 / 60)
    assert (ball.pos_x, ball.pos_y) != before
    assert not game.is_finished


def test_paddle_collision_counts_edge_touch_as_a_hit():
    game = Game([IndividualPlayer()], width=400, height=500, timeout=-1)
    zone = game.zones[0]
    zone.ball.center = (zone.ai_paddle.pos_x, zone.ai_paddle.top - zone.ball.height / 2)
    zone.ball.speed = Vec2(0, 2)

    zone.check_collisions()

    assert zone.ai_player.scores.player_hits == 1


def test_overlapping_ball_bounces_once_and_separates():
    game = Game([IndividualPlayer()], width=400, height=500, timeout=-1)
    zone = game.zones[0]
    zone.ball.center = (zone.ai_paddle.pos_x - 20, zone.ai_paddle.top + 2)
    zone.ball.speed = Vec2(-2, 3)
    zone.update()
    assert zone.ai_player.scores.player_hits == 1
    assert zone.ball.bottom < zone.ai_paddle.top
    for _ in range(4):
        zone.update()
    assert zone.ai_player.scores.player_hits == 1
    assert zone.ai_player.scores.cpu == 0


def test_overlapping_ball_moving_away_does_not_count_another_hit():
    zone = Game([IndividualPlayer()], width=400, height=500, timeout=-1).zones[0]
    zone.ball.center = (zone.ai_paddle.pos_x, zone.ai_paddle.top)
    zone.ball.speed = Vec2(0, -2)
    zone.check_collisions()
    assert zone.ai_player.scores.player_hits == 0


def test_score_boundary_takes_precedence_over_paddle_overlap():
    zone = Game([IndividualPlayer()], width=400, height=500, timeout=-1).zones[0]
    zone.ball.center = (zone.ai_paddle.pos_x, 495)
    zone.ball.speed = Vec2(0, 2)
    zone.check_collisions()
    assert zone.ai_player.scores.cpu == 1
    assert zone.ai_player.scores.player_hits == 0


def test_cpu_contact_separates_and_does_not_repeat():
    zone = Game([IndividualPlayer()], width=400, height=500, timeout=-1).zones[0]
    zone.ball.center = (zone.cpu_paddle.pos_x, zone.cpu_paddle.bottom - 2)
    zone.ball.speed = Vec2(0, -3)
    zone.update()
    assert zone.ai_player.scores.cpu_hits == 1
    assert zone.ball.top > zone.cpu_paddle.bottom
    for _ in range(4):
        zone.update()
    assert zone.ai_player.scores.cpu_hits == 1


def test_close_flyby_outside_horizontal_overlap_remains_a_miss():
    zone = Game([IndividualPlayer()], width=400, height=500, timeout=-1).zones[0]
    zone.ball.center = (
        zone.ai_paddle.right + zone.ball.width / 2 + 0.1,
        zone.ai_paddle.top,
    )
    zone.ball.speed = Vec2(0, 3)
    zone.check_collisions()
    assert zone.ai_player.scores.player_hits == 0


def test_wall_bounce_and_paddle_contact_are_both_processed():
    zone = Game([IndividualPlayer()], width=400, height=500, timeout=-1).zones[0]
    zone.ai_paddle.pos_x = zone.ai_paddle.width / 2
    zone.ball.center = (zone.ball.width / 2 - 0.1, zone.ai_paddle.top - zone.ball.height / 2)
    zone.ball.speed = Vec2(-1, 2)
    zone.check_collisions()
    assert zone.ai_player.scores.player_hits == 1
    assert zone.ball.speed.y < 0


@pytest.mark.parametrize("difficulty", [0, 5, 10])
@pytest.mark.parametrize("offset,expected", [(10, 1), (100, 2.5)])
def test_cpu_tracking_uses_original_speed_at_all_difficulties(difficulty, offset, expected):
    zone = Game([IndividualPlayer()], timeout=-1, difficulty=difficulty).zones[0]
    zone.ball.speed = Vec2(0, -1)
    zone.ball.pos_x = zone.cpu_paddle.pos_x + offset
    before = zone.cpu_paddle.pos_x

    zone.cpu_move()

    assert zone.cpu_paddle.pos_x - before == pytest.approx(expected)


@pytest.mark.parametrize("difficulty,expected_moves", [(0, 8), (1, 8), (5, 15), (7.5, 23), (10, 36)])
def test_inbound_wall_bounce_allows_difficulty_scaled_flight_window(difficulty, expected_moves):
    """Include the decision at the contact plane, after both wall-bounce position updates."""
    zone = Game([IndividualPlayer()], width=400, height=500, timeout=-1, difficulty=difficulty).zones[0]
    contact_y = zone.cpu_paddle.bottom + zone.ball.height / 2
    zone.ball.center = (zone.WIDTH - zone.ball.width / 2 + 0.1, contact_y + 37 * 2)
    zone.ball.speed = Vec2(1, -2)
    zone.cpu_paddle.pos_x = 100

    zone.update()
    before = zone.cpu_moves
    for _ in range(36):
        zone.update()

    assert zone.cpu_moves - before == expected_moves


def test_later_inbound_bounce_recalculates_reaction_from_current_position():
    zone = Game([IndividualPlayer()], width=400, height=500, timeout=-1, difficulty=5).zones[0]
    zone.cpu_paddle.pos_x = 200
    zone.ball.center = (zone.WIDTH - zone.ball.width / 2 + 0.1, 300)
    zone.ball.speed = Vec2(1, -2)
    zone.check_collisions()
    zone.check_collisions()
    assert zone.ball.speed.x == -1
    zone.cpu_move()
    first_reaction_y = zone._cpu_reaction_y

    zone.ball.center = (zone.ball.width / 2 - 0.1, 180)
    zone.ball.speed = Vec2(-1, -2)
    zone.check_collisions()
    zone.cpu_move()

    assert zone._cpu_reaction_y < first_reaction_y
    contact_y = zone.cpu_paddle.bottom + zone.ball.height / 2
    assert zone._cpu_reaction_y == pytest.approx(contact_y + (zone.ball.pos_y - contact_y) * 0.4)


@pytest.mark.parametrize("vy", [1, 0])
def test_wall_bounce_does_not_delay_cpu_when_ball_is_not_inbound(vy):
    zone = Game([IndividualPlayer()], width=400, height=500, timeout=-1, difficulty=0).zones[0]
    zone.ball.center = (zone.WIDTH - zone.ball.width / 2 + 0.1, 200)
    zone.ball.speed = Vec2(1, vy)

    zone.check_collisions()

    assert zone.ball.speed.x == -1
    assert not zone._cpu_reaction_pending
    assert zone._cpu_reaction_y is None


def test_cpu_reaction_handles_very_shallow_and_already_arrived_ball():
    zone = Game([IndividualPlayer()], width=400, height=500, timeout=-1, difficulty=0).zones[0]
    zone.ball.center = (zone.WIDTH - zone.ball.width / 2 + 0.1, 200)
    zone.ball.speed = Vec2(1, -1e-320)
    zone.cpu_paddle.pos_x = 100
    zone.check_collisions()
    zone.cpu_move()
    assert zone._cpu_reaction_y is not None
    assert zone.cpu_paddle.pos_x == 100

    zone.ball.pos_y = zone.cpu_paddle.bottom + zone.ball.height / 2
    zone.cpu_move()
    assert zone.cpu_paddle.pos_x > 100


def test_respawn_clears_previous_wall_reaction():
    zone = Game([IndividualPlayer()], width=400, height=500, timeout=-1, difficulty=0).zones[0]
    zone.ball.center = (zone.WIDTH - zone.ball.width / 2 + 0.1, 200)
    zone.ball.speed = Vec2(1, -1)
    zone.check_collisions()
    zone.cpu_move()
    assert zone._cpu_reaction_y is not None

    zone.respawn_ball(zone.ball)

    assert not zone._cpu_reaction_pending
    assert zone._cpu_reaction_y is None


def test_wall_and_cpu_paddle_hit_together_clear_reaction():
    zone = Game([IndividualPlayer()], width=400, height=500, timeout=-1, difficulty=0).zones[0]
    zone.cpu_paddle.pos_x = zone.WIDTH - zone.cpu_paddle.width / 2
    zone.ball.center = (
        zone.WIDTH - zone.ball.width / 2 + 0.1,
        zone.cpu_paddle.bottom + zone.ball.height / 2,
    )
    zone.ball.speed = Vec2(1, -2)

    zone.check_collisions()

    assert zone.ai_player.scores.cpu_hits == 1
    assert zone.ball.speed.y > 0
    assert not zone._cpu_reaction_pending
    assert zone._cpu_reaction_y is None


def test_paddles_use_distinct_render_colors_without_changing_game_state():
    game = Game([IndividualPlayer()], width=400, height=500, timeout=-1)
    zone = game.zones[0]

    assert zone.ai_paddle.color == PLAYER_ACCENT
    assert zone.cpu_paddle.color == CPU_ACCENT


def test_only_the_visible_zone_routes_sound_events():
    game = Game([IndividualPlayer(), IndividualPlayer()], sound_enabled=True)
    events = []
    game._sound_effects = SimpleNamespace(play=events.append)
    game._display_zone = game.zones[0]

    game.zones[0]._emit_sound_event("paddle")
    game.zones[1]._emit_sound_event("wall")

    assert events == ["paddle"]


def test_headless_game_does_not_route_sound_events():
    game = Game([IndividualPlayer()], sound_enabled=False)
    events = []
    game._sound_effects = SimpleNamespace(play=events.append)
    game.zones[0]._emit_sound_event("score")

    assert events == []


@pytest.mark.parametrize("callback_delta", [0.001, 0.1, 1.0])
def test_standalone_playback_matches_headless_fixed_steps(callback_delta):
    """Callback delays must not change simulation time or the resulting trajectory."""
    player = IndividualPlayer()
    settings = dict(fps=60, speed=2.5, steps_per_frame=4, timeout=-1)
    random.seed(41)
    playback = Game([deepcopy(player)], **settings)
    random.seed(41)
    headless = Game([deepcopy(player)], **settings)
    initial_rng = random.getstate()
    window = SimpleNamespace(game=playback, _exiting=False, time_running=0)

    random.setstate(initial_rng)
    for _ in range(25):
        _PongWindow.on_update(window, callback_delta)
    random.setstate(initial_rng)
    headless.run_steps(100, simulation_delta(60, 2.5, 4))

    actual, expected = playback.zones[0], headless.zones[0]
    assert playback.time_running == headless.time_running == window.time_running
    assert playback.normal_ticks == headless.normal_ticks
    assert actual.physical_steps == expected.physical_steps
    assert (actual.ball.center, actual.ball.speed.x, actual.ball.speed.y) == (
        expected.ball.center, expected.ball.speed.x, expected.ball.speed.y,
    )
    assert (actual.ai_paddle.pos_x, actual.cpu_paddle.pos_x, actual.ai_player.scores) == (
        expected.ai_paddle.pos_x, expected.cpu_paddle.pos_x, expected.ai_player.scores,
    )
