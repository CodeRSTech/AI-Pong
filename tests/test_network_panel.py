from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

import src.game as game_module
from src.components.colors import WEIGHT_NEGATIVE, WEIGHT_POSITIVE
from src.game import Game, _PongWindow, _display_progress
from src.ga.player import IndividualPlayer


def draw_panel(monkeypatch, activations):
    first = torch.nn.Linear(2, 2)
    second = torch.nn.Linear(2, 1)
    with torch.no_grad():
        first.weight.copy_(torch.tensor([[2.0, -1.0], [0.5, -2.0]]))
        second.weight.copy_(torch.tensor([[-4.0, 2.0]]))

    net = SimpleNamespace(layers=[[first], [second]], last_activations=activations, last_output_binary=None)
    player = SimpleNamespace(neural_net=net)
    game = SimpleNamespace(
        play_width=400,
        panel_width=400,
        get_display_zone=lambda: None,
        get_display_player=lambda: player,
        get_display_architecture=lambda: [2, 2, 1],
    )
    window = SimpleNamespace(
        game=game,
        height=500,
        time_running=0,
        _text_cache={},
        _nn_layers_positions=None,
        _nn_cache_key=None,
        network_panel_margin_x=_PongWindow.network_panel_margin_x,
        network_panel_margin_y=_PongWindow.network_panel_margin_y,
        network_node_radius=_PongWindow.network_node_radius,
        network_fallback_architecture=_PongWindow.network_fallback_architecture,
        network_input_labels=_PongWindow.network_input_labels,
        network_output_labels=_PongWindow.network_output_labels,
    )
    draw_line = Mock()
    monkeypatch.setattr(game_module.arcade, "draw_line", draw_line)
    monkeypatch.setattr(game_module.arcade, "draw_lrbt_rectangle_filled", Mock())
    monkeypatch.setattr(game_module.arcade, "draw_circle_filled", Mock())
    monkeypatch.setattr(game_module.arcade, "Text", Mock(side_effect=lambda *args, **kwargs: Mock()))

    _PongWindow._draw_network_panel(window)
    return [call.args for call in draw_line.call_args_list[1:]]


def test_connection_opacity_uses_frame_wide_weighted_signals(monkeypatch):
    activations = [
        np.array([[-0.5, 0.5]]),
        np.array([[0.125, 0.0]]),
        np.array([[0.75]]),
    ]

    lines = draw_panel(monkeypatch, activations)

    assert [line[4] for line in lines] == [
        (*WEIGHT_POSITIVE, 255), (*WEIGHT_NEGATIVE, 128),
        (*WEIGHT_POSITIVE, 64), (*WEIGHT_NEGATIVE, 255),
        (*WEIGHT_NEGATIVE, 128), (*WEIGHT_POSITIVE, 0),
    ]
    assert [line[5] for line in lines] == pytest.approx([1.25, 0.875, 0.6875, 1.25, 2.0, 1.25])


@pytest.mark.parametrize("activations", [None, []])
def test_connections_are_hidden_without_activations(monkeypatch, activations):
    assert draw_panel(monkeypatch, activations) == []


def test_unavailable_layer_connections_are_hidden(monkeypatch):
    lines = draw_panel(monkeypatch, [np.array([[0.5, -0.5]])])

    assert len(lines) == 4
    assert [line[4][3] for line in lines] == [255, 128, 64, 255]


def test_zero_signals_are_transparent(monkeypatch):
    activations = [np.zeros((1, 2)), np.zeros((1, 2)), np.zeros((1, 1))]

    lines = draw_panel(monkeypatch, activations)

    assert len(lines) == 6
    assert all(line[4][3] == 0 for line in lines)


def test_unavailable_source_node_connections_are_hidden(monkeypatch):
    lines = draw_panel(monkeypatch, [np.array([[-0.5]]), np.array([[0.25, 0.0]])])

    assert len(lines) == 4
    assert [line[4][3] for line in lines] == [255, 64, 255, 0]


def test_player_diagnostics_update_live_and_follow_displayed_player(monkeypatch):
    class FakeText:
        def __init__(self, text, *args, **kwargs):
            self.text = text

        def draw(self):
            pass

    monkeypatch.setattr(game_module.arcade, "Text", FakeText)
    first = IndividualPlayer()
    zone = SimpleNamespace(ai_player=first, cpu_moves=9)
    window = SimpleNamespace(game=SimpleNamespace(play_width=400, get_display_zone=lambda: zone), _text_cache={})
    first.scores.player, first.scores.cpu = 2, 1
    first.scores.left_moves, first.scores.player_hits, first.scores.hit_streak = 3, 4, 2
    first.current_hit_streak = 1
    _PongWindow._draw_player_diagnostics(window, first)
    assert "AI 2  CPU 1" in window._text_cache["player_diagnostics_1"].text
    assert "left 3  right 0" in window._text_cache["player_diagnostics_2"].text
    assert "AI 3" in window._text_cache["player_diagnostics_2"].text
    assert "CPU 9" in window._text_cache["player_diagnostics_2"].text
    assert "1 (best 2)" in window._text_cache["player_diagnostics_3"].text

    second = IndividualPlayer()
    second.scores.right_moves = 7
    _PongWindow._draw_player_diagnostics(window, second)
    assert "CPU n/a" in window._text_cache["player_diagnostics_2"].text
    zone = SimpleNamespace(ai_player=second, cpu_moves=12)
    _PongWindow._draw_player_diagnostics(window, second)
    assert "left 0  right 7" in window._text_cache["player_diagnostics_2"].text
    assert "AI 7" in window._text_cache["player_diagnostics_2"].text
    assert "CPU 12" in window._text_cache["player_diagnostics_2"].text
    assert "AI 0  CPU 0" in window._text_cache["player_diagnostics_1"].text


def test_progress_tracks_gameplay_and_each_validation_scenario():
    game = Game([IndividualPlayer()], timeout=10)
    game.training_update_callback = Mock()
    game.training_phase = "Generation gameplay"
    game.time_running = 5
    assert _display_progress(game) == ("Generation gameplay", 0.5)
    game.time_running = 11
    assert _display_progress(game) == ("Generation gameplay", 1.0)
    game.training_phase = "Fitness and checkpoints"
    assert _display_progress(game) == ("Fitness and checkpoints", None)
    game.configure_epoch([IndividualPlayer()], timeout=4, phase="Elite validation",
                         validation_scenario=1, validation_count=2)
    assert _display_progress(game) == ("Validation 1/2", 0.0)
    game.time_running = 2
    assert _display_progress(game) == ("Validation 1/2", 0.5)
    game.configure_epoch([IndividualPlayer()], timeout=8, phase="Elite validation",
                         validation_scenario=2, validation_count=2)
    assert _display_progress(game) == ("Validation 2/2", 0.0)
    game.training_phase = "Selection"
    assert _display_progress(game) == ("Selection", None)


def test_progress_handles_unlimited_playback():
    game = Game([IndividualPlayer()], timeout=-1)
    assert _display_progress(game) == ("Gameplay (unlimited)", None)


def test_progress_bar_uses_clamped_fraction_and_reuses_text(monkeypatch):
    class FakeText:
        def __init__(self, text, *args, **kwargs):
            self.text = text

        def draw(self):
            pass

    text = Mock(side_effect=FakeText)
    rectangles = Mock()
    monkeypatch.setattr(game_module.arcade, "Text", text)
    monkeypatch.setattr(game_module.arcade, "draw_lrbt_rectangle_filled", rectangles)
    game = Game([IndividualPlayer()], width=400, timeout=10)
    game.time_running = 5
    window = SimpleNamespace(game=game, _text_cache={})
    _PongWindow._draw_progress(window)
    assert window._text_cache["player_dashboard_progress"].text == "Gameplay: 50%"
    assert rectangles.call_args_list[1].args[:4] == (416, 416 + (game.panel_width - 32) / 2, 12, 22)
    game.time_running = 12
    _PongWindow._draw_progress(window)
    assert text.call_count == 1
    assert window._text_cache["player_dashboard_progress"].text == "Gameplay: 100%"
