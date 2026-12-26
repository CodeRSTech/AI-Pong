import json

import pytest

from src import tester
from src.ga.player import IndividualPlayer
from src.game import Game
from src.variables import VARIABLES


@pytest.fixture
def saved_settings():
    return {
        "fps": 60,
        "speed": 2.5,
        "steps_per_frame": 4,
        "spawn": {"difficulty": 4},
        "variables": {"WIDTH": 476, "HEIGHT": 500, "PADDLE_WIDTH": 95, "DIFFICULTY": 4},
    }


@pytest.mark.parametrize("render", [False, True])
@pytest.mark.parametrize("nested", [False, True])
def test_tester_loads_run_settings_for_both_checkpoint_locations(tmp_path, monkeypatch, saved_settings,
                                                                 render, nested):
    saved_settings["render"] = render
    (tmp_path / "settings.json").write_text(json.dumps(saved_settings), encoding="utf-8")
    checkpoint_dir = tmp_path / "checkpoints" if nested else tmp_path
    checkpoint_dir.mkdir(exist_ok=True)
    checkpoint = checkpoint_dir / ("p0gen1.pt" if nested else "elite_model.pt")
    IndividualPlayer().neural_net.save_weights(checkpoint)
    games = []
    monkeypatch.setattr(Game, "start", lambda self: games.append(self))

    assert tester.main(["--checkpoint", str(checkpoint), "--no-sound"]) == 0

    game = games[0]
    assert (game.fps, game.speed, game.steps_per_frame) == (60, 2.5, 4)
    assert (game.play_width, game.height, game.paddle_width) == (476, 500, 95)
    assert game.difficulty == 4
    assert game.timeout == -1


def test_tester_warns_when_explicit_difficulty_differs(tmp_path, monkeypatch, saved_settings):
    (tmp_path / "settings.json").write_text(json.dumps(saved_settings), encoding="utf-8")
    checkpoint = tmp_path / "elite_model.pt"
    IndividualPlayer().neural_net.save_weights(checkpoint)
    warnings = []
    games = []
    monkeypatch.setattr(tester.logger, "warning", lambda message, *args: warnings.append(message.format(*args)))
    monkeypatch.setattr(Game, "start", lambda self: games.append(self))

    assert tester.main(["--checkpoint", str(checkpoint), "--difficulty", "7.5", "--no-sound"]) == 0

    assert games[0].difficulty == 7.5
    assert any("7.5 overrides" in warning and "4" in warning for warning in warnings)


def test_tester_paddle_width_override_applies_to_both_paddles(tmp_path, monkeypatch, saved_settings):
    settings_path = tmp_path / "settings.json"
    original = json.dumps(saved_settings)
    settings_path.write_text(original, encoding="utf-8")
    checkpoint = tmp_path / "elite_model.pt"
    IndividualPlayer().neural_net.save_weights(checkpoint)
    warnings = []
    games = []
    monkeypatch.setattr(tester.logger, "warning", lambda message, *args: warnings.append(message.format(*args)))
    monkeypatch.setattr(Game, "start", lambda self: games.append(self))

    assert tester.main(["--checkpoint", str(checkpoint), "--paddle-width", "140", "--no-sound"]) == 0

    zone = games[0].zones[0]
    assert zone.ai_paddle.width == zone.cpu_paddle.width == 140
    assert any("paddle width" in warning and "95" in warning and "140" in warning for warning in warnings)
    assert settings_path.read_text(encoding="utf-8") == original


@pytest.mark.parametrize("width", ["0", "-1", "nan", "inf", "477"])
def test_tester_rejects_invalid_paddle_width(tmp_path, saved_settings, width):
    (tmp_path / "settings.json").write_text(json.dumps(saved_settings), encoding="utf-8")
    checkpoint = tmp_path / "elite_model.pt"
    IndividualPlayer().neural_net.save_weights(checkpoint)
    with pytest.raises(SystemExit):
        tester.main(["--checkpoint", str(checkpoint), "--paddle-width", width])


def test_tester_uses_the_settings_of_the_automatically_selected_checkpoint(tmp_path, monkeypatch, saved_settings):
    run = tmp_path / "20261225"
    run.mkdir()
    (run / "settings.json").write_text(json.dumps(saved_settings), encoding="utf-8")
    IndividualPlayer().neural_net.save_weights(run / "elite_model.pt")
    games = []
    monkeypatch.setattr(Game, "start", lambda self: games.append(self))

    assert tester.main(["--runs-dir", str(tmp_path), "--no-sound"]) == 0

    assert games[0].difficulty == 4
    assert games[0].steps_per_frame == 4


def test_missing_or_older_settings_fall_back_with_warning(tmp_path, monkeypatch, saved_settings):
    checkpoint = tmp_path / "elite_model.pt"
    warnings = []
    monkeypatch.setattr(tester.logger, "warning", lambda message, *args: warnings.append(message.format(*args)))
    defaults = tester.load_playback_settings(checkpoint)
    assert defaults.fps == VARIABLES["FPS"]
    assert defaults.difficulty == VARIABLES["DIFFICULTY"]
    assert any("No run settings" in warning for warning in warnings)

    del saved_settings["steps_per_frame"]
    del saved_settings["spawn"]
    (tmp_path / "settings.json").write_text(json.dumps(saved_settings), encoding="utf-8")
    warnings.clear()
    older = tester.load_playback_settings(checkpoint)
    assert older.steps_per_frame == VARIABLES["STEPS_PER_FRAME"]
    assert older.difficulty == 4
    assert any("steps_per_frame" in warning for warning in warnings)


@pytest.mark.parametrize("invalid", [
    "not json",
    "[]",
    '{"variables": null}',
    '{"fps": 0}',
    '{"steps_per_frame": 1.5}',
    '{"variables": {"PADDLE_WIDTH": -1}}',
    '{"spawn": {"difficulty": 11}}',
    '{"fps": true}',
])
def test_invalid_saved_settings_fail_explicitly(tmp_path, invalid):
    (tmp_path / "settings.json").write_text(invalid, encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid settings file"):
        tester.load_playback_settings(tmp_path / "elite_model.pt")
