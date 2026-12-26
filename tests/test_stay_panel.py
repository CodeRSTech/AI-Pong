from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

import src.game as game_module
from src.components.colors import PLAYER_ACCENT
from src.game import _PongWindow


@pytest.mark.parametrize(
    "outputs,expected",
    [([1, 0, 0], 0), ([0, 0, 1], 2), ([0, 0, 0], 1),
     ([1, 0, 1], 1), ([1, 1, 0], 1), ([0, 1, 1], 1)],
)
def test_panel_highlights_effective_action(monkeypatch, outputs, expected):
    net = SimpleNamespace(
        layers=[[torch.nn.Linear(1, 3)]],
        last_activations=None,
        last_output_binary=np.array([outputs]),
    )
    game = SimpleNamespace(
        play_width=400, panel_width=400,
        get_display_zone=lambda: None,
        get_display_player=lambda: SimpleNamespace(neural_net=net),
        get_display_architecture=lambda: [1, 3],
    )
    window = SimpleNamespace(
        game=game, height=500, time_running=0, _text_cache={},
        _nn_layers_positions=None, _nn_cache_key=None,
        network_panel_margin_x=_PongWindow.network_panel_margin_x,
        network_panel_margin_y=_PongWindow.network_panel_margin_y,
        network_node_radius=_PongWindow.network_node_radius,
        network_fallback_architecture=_PongWindow.network_fallback_architecture,
        network_input_labels=_PongWindow.network_input_labels,
        network_output_labels=_PongWindow.network_output_labels,
    )
    circles = Mock()
    monkeypatch.setattr(game_module.arcade, "draw_circle_filled", circles)
    monkeypatch.setattr(game_module.arcade, "draw_line", Mock())
    rectangles = Mock()
    monkeypatch.setattr(game_module.arcade, "draw_lrbt_rectangle_filled", rectangles)
    monkeypatch.setattr(game_module.arcade, "Text", Mock(side_effect=lambda *args, **kwargs: Mock()))

    _PongWindow._draw_network_panel(window)

    active = [call.args for call in circles.call_args_list if call.args[-1] == PLAYER_ACCENT]
    assert len(active) == 1
    assert active[0][:2] == window._nn_layers_positions[-1][expected]
    assert window._text_cache["out_labels"][expected].color == PLAYER_ACCENT
    assert any(call.args[-1] == (*PLAYER_ACCENT, 45) for call in rectangles.call_args_list)
