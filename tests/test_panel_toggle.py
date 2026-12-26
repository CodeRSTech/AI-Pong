from types import SimpleNamespace
from unittest.mock import Mock

import arcade
import pytest

from src.ga.player import IndividualPlayer
from src.ga.validation_state import ValidationStatus
from src.game import Game, _PongWindow


def test_window_starts_with_panel_visible(monkeypatch):
    monkeypatch.setattr(arcade.Window, "__init__", lambda self, **kwargs: None)
    monkeypatch.setattr(_PongWindow, "set_update_rate", Mock())
    monkeypatch.setattr(arcade, "set_background_color", Mock())
    game = SimpleNamespace(
        fps=60, speed=1, play_width=476, panel_width=640, height=500, sound_enabled=False
    )

    window = _PongWindow(game)

    assert window.network_panel_visible is True
    assert window.score_overlay_visible is True


def test_n_key_toggles_size_without_changing_court():
    game = SimpleNamespace(play_width=476, panel_width=640, height=500)
    window = SimpleNamespace(game=game, network_panel_visible=True, set_size=Mock())

    _PongWindow.on_key_press(window, arcade.key.A, 0)
    window.set_size.assert_not_called()
    _PongWindow.on_key_press(window, arcade.key.N, 0)
    _PongWindow.on_key_press(window, arcade.key.N, 0)
    _PongWindow.on_key_press(window, arcade.key.N, 0)

    assert window.network_panel_visible is False
    assert window.set_size.call_args_list == [
        ((476, 500),), ((1116, 500),), ((476, 500),)
    ]
    assert (game.play_width, game.height) == (476, 500)


@pytest.mark.parametrize("training", [False, True])
def test_draw_skips_only_panel_work_and_refreshes_when_restored(monkeypatch, training):
    game = Game([IndividualPlayer()], width=400, height=500, timeout=-1)
    game.display_score = not training
    game.training_update_callback = Mock() if training else None
    game.validation_status = ValidationStatus(reached=True, generation=0, win_rate=1, shutout_rate=1)
    player = game.get_display_player()
    zone = game.get_display_zone()
    player.look = Mock(return_value=[0] * 7)
    player.think = Mock()
    zone.render_to = Mock()
    text = Mock()
    monkeypatch.setattr(arcade, "draw_text", text)
    monkeypatch.setattr(arcade, "draw_line", Mock())
    window = SimpleNamespace(
        game=game, height=500, network_panel_visible=True, score_overlay_visible=True,
        clear=Mock(), _draw_arena=Mock(), _draw_network_panel=Mock(),
        _draw_training_status=Mock(), set_size=Mock(),
    )

    _PongWindow.on_draw(window)
    _PongWindow.on_key_press(window, arcade.key.N, 0)
    _PongWindow.on_draw(window)
    assert player.look.call_count == player.think.call_count == 1
    assert window._draw_network_panel.call_count == 1
    assert zone.render_to.call_count == 2
    assert window._draw_arena.call_count == 2
    assert window._draw_training_status.call_count == (2 if training else 0)
    assert text.call_count == (2 if training else 4)
    assert game.get_display_player() is player
    assert game.get_display_zone() is zone

    _PongWindow.on_key_press(window, arcade.key.N, 0)
    _PongWindow.on_draw(window)
    assert player.look.call_count == player.think.call_count == 2
    assert window._draw_network_panel.call_count == 2
    assert zone.render_to.call_count == 3


@pytest.mark.parametrize("panel_visible", [True, False])
def test_score_toggle_hides_only_court_overlay(monkeypatch, panel_visible):
    """The score overlay toggles independently of the dashboard."""
    game = Game([IndividualPlayer()], width=400, height=500, timeout=-1)
    game.display_score = True
    game.get_display_zone().render_to = Mock()
    text = Mock()
    monkeypatch.setattr(arcade, "draw_text", text)
    window = SimpleNamespace(
        game=game, height=500, network_panel_visible=panel_visible, score_overlay_visible=True,
        clear=Mock(), _draw_arena=Mock(), _draw_network_panel=Mock(), set_size=Mock(),
    )

    _PongWindow.on_draw(window)
    assert text.call_args.args[:3] == ("Player:0  CPU:0", 200, 250)
    assert text.call_args.args[3][3] == 150
    _PongWindow.on_key_press(window, arcade.key.S, 0)
    text.reset_mock()
    _PongWindow.on_draw(window)
    text.assert_not_called()
    assert window.network_panel_visible is panel_visible
    assert window._draw_network_panel.call_count == (2 if panel_visible else 0)
    _PongWindow.on_key_press(window, arcade.key.S, 0)
    _PongWindow.on_draw(window)
    assert text.call_count == 1


def test_visibility_persists_across_epoch_reconfiguration():
    game = Game([IndividualPlayer()], timeout=-1)
    window = SimpleNamespace(game=game, network_panel_visible=True, set_size=Mock())
    _PongWindow.on_key_press(window, arcade.key.N, 0)

    game.configure_epoch([IndividualPlayer()], phase="Validation", timeout=-1)

    assert window.network_panel_visible is False
    _PongWindow.on_key_press(window, arcade.key.N, 0)
    assert window.network_panel_visible is True


def test_validation_status_identifies_the_displayed_pool_player(monkeypatch):
    game = SimpleNamespace(
        play_width=476, generation=0, training_phase="Pool validation", num_zones=3,
        validation_count=2, validation_scenario=1, validation_record=(1, 0, 0),
        training_scores=SimpleNamespace(player=2, cpu=0),
    )
    text = Mock()
    monkeypatch.setattr(arcade, "draw_text", text)
    _PongWindow._draw_training_status(SimpleNamespace(game=game, height=500))
    assert "Player 1/3" in text.call_args_list[1].args[0]
