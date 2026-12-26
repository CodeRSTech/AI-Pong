import json
import random
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src import main, tester, train
from src.ga import GeneticAlgorithm
from src.ga.ga_core.rendered import RenderedPhase
from src.ga.player import IndividualPlayer
from src.ga.player_state import DisplayScores
from src.ga.validation_state import ScenarioResult, ValidationResult
from src.game import Game
from src.tester import find_latest_checkpoint, load_player
from src.training_cli import run_training, seed_everything
from src.variables import VARIABLES


def test_headless_cli_accepts_training_and_timing_options():
    args = train.create_arg_parser().parse_args([
        "--population", "40",
        "--generations", "12",
        "--seed", "19",
        "--timeout", "3.5",
        "--output-dir", "training-runs",
        "--fps", "60",
        "--speed", "1.5",
        "--steps-per-frame", "4",
        "--torch-threads", "2",
    ])
    assert (args.population, args.generations, args.seed) == (40, 12, 19)
    assert args.timeout == 3.5
    assert args.output_dir.name == "training-runs"
    assert (args.fps, args.speed, args.steps_per_frame) == (60, 1.5, 4)
    assert args.torch_threads == 2


def test_rendered_runner_is_the_main_default():
    assert main.create_arg_parser().parse_args([]).generations is None
    assert train.create_arg_parser().parse_args([]).generations is None
    assert main.create_arg_parser().parse_args([]).sound_enabled
    assert not main.create_arg_parser().parse_args(["--no-sound"]).sound_enabled
    assert not hasattr(train.create_arg_parser().parse_args([]), "sound_enabled")


@pytest.mark.parametrize("module", [main, train])
def test_training_cli_selects_fitness_variant(module):
    parser = module.create_arg_parser()
    assert parser.parse_args([]).fitness == "score-priority"
    assert parser.parse_args(["--fitness", "legacy"]).fitness == "legacy"
    assert parser.parse_args(["--fitness", "score-priority"]).fitness == "score-priority"
    with pytest.raises(SystemExit):
        parser.parse_args(["--fitness", "unknown"])


def test_genetic_algorithm_rejects_unknown_fitness_variant():
    with pytest.raises(ValueError, match="Unknown fitness variant"):
        GeneticAlgorithm([IndividualPlayer(), IndividualPlayer()], fitness_variant="unknown")


def test_genetic_algorithm_defaults_to_score_priority():
    ga = GeneticAlgorithm([IndividualPlayer(), IndividualPlayer()])
    assert ga.fitness_variant == "score-priority"


def test_validation_defaults_to_two_games_and_accepts_larger_suites():
    from src.ga.validation import EliteValidator

    for module in (main, train):
        assert module.create_arg_parser().parse_args([]).validation_games == 2
        assert module.create_arg_parser().parse_args(["--validation-games", "20"]).validation_games == 20
    assert EliteValidator(seed=23).games == 2
    assert GeneticAlgorithm([IndividualPlayer(), IndividualPlayer()]).validator.games == 2


def test_difficulty_cli_and_validation_reject_invalid_values():
    args = train.create_arg_parser().parse_args(["--difficulty", "6.5", "--no-verbose-logs"])
    assert args.difficulty == 6.5
    assert not args.verbose_logging
    for module in (train, main, tester):
        parser = module.create_parser() if module is tester else module.create_arg_parser()
        expected_default = None if module is tester else VARIABLES["DIFFICULTY"]
        assert parser.parse_args([]).difficulty == expected_default
        assert parser.parse_args(["--difficulty", "0"]).difficulty == 0
        assert parser.parse_args(["--difficulty", "10"]).difficulty == 10
        for value in ("-0.01", "10.01", "nan"):
            with pytest.raises(SystemExit):
                module.main(["--difficulty", value])


def test_tester_passes_selected_difficulty_to_game(monkeypatch, tmp_path):
    """Playback must use the selected policy rather than the training default."""
    seen = []
    monkeypatch.setattr(tester, "load_player", lambda *args: IndividualPlayer())
    monkeypatch.setattr(tester, "find_latest_checkpoint", lambda *args: tmp_path / "elite_model.pt")
    monkeypatch.setattr(Game, "start", lambda self: seen.append(self.zones[0].serve_geometry.difficulty))
    assert tester.main(["--no-sound", "--difficulty", "6.25"]) == 0
    assert seen == [6.25]


def test_epoch_reconfiguration_preserves_and_overrides_difficulty():
    game = Game([IndividualPlayer()], difficulty=8)
    game.configure_epoch([IndividualPlayer()])
    assert game.zones[0].serve_geometry.difficulty == 8
    game.configure_epoch([IndividualPlayer()], difficulty=6)
    assert game.zones[0].serve_geometry.difficulty == 6


@pytest.mark.parametrize("value", [True, -1, 11, float("nan"), "7"])
def test_difficulty_is_validated_at_public_boundaries(value):
    from src.ga.validation import EliteValidator

    with pytest.raises(ValueError, match="Difficulty"):
        EliteValidator(seed=1, difficulty=value)
    with pytest.raises(ValueError, match="Difficulty"):
        GeneticAlgorithm([IndividualPlayer(), IndividualPlayer()], difficulty=value)
    with pytest.raises(ValueError, match="Difficulty"):
        Game([IndividualPlayer()], difficulty=value)
    game = Game([IndividualPlayer()])
    with pytest.raises(ValueError, match="Difficulty"):
        game.configure_epoch([IndividualPlayer()], difficulty=value)


@pytest.mark.parametrize(("module", "render_expected"), [(main, True), (train, False)])
def test_entry_points_select_their_expected_render_mode(monkeypatch, module, render_expected):
    rendered = []

    def capture_render_mode(args, render):
        rendered.append(render)
        return 0

    monkeypatch.setattr(
        module,
        "run_training",
        capture_render_mode,
    )
    assert module.main(["--population", "2", "--generations", "1"]) == 0
    assert rendered == [render_expected]


@pytest.mark.parametrize(
    ("render", "sound_option", "expected"),
    [(True, True, True), (True, False, False), (False, True, False)],
)
def test_training_only_enables_sound_for_unmuted_rendered_runs(
    monkeypatch, render, sound_option, expected
):
    captured = {}

    class FakeGA:
        def __init__(self, population, **kwargs):
            captured.update(kwargs)
            self.run_dir = "test-runs"

        def start(self, generations):
            pass

    monkeypatch.setattr("src.training_cli.seed_everything", lambda seed: None)
    monkeypatch.setattr("src.training_cli.torch.set_num_threads", lambda threads: None)
    monkeypatch.setattr("src.training_cli.IndividualPlayer", object)
    monkeypatch.setattr("src.training_cli.GeneticAlgorithm", FakeGA)
    args = main.create_arg_parser().parse_args(
        ["--population", "2", "--difficulty", "6.25"] + ([] if sound_option else ["--no-sound"])
    )

    assert run_training(args, render=render) == 0
    assert captured["sound_enabled"] is expected
    assert captured["difficulty"] == 6.25
    assert captured["fitness_variant"] == "score-priority"


@pytest.mark.parametrize(("module", "render"), [(main, True), (train, False)])
def test_training_passes_selected_fitness_to_ga(monkeypatch, module, render):
    seen = []

    class FakeGA:
        def __init__(self, population, **kwargs):
            seen.append(kwargs["fitness_variant"])
            self.run_dir = "test-runs"

        def start(self, generations):
            pass

    monkeypatch.setattr("src.training_cli.GeneticAlgorithm", FakeGA)
    monkeypatch.setattr("src.training_cli.IndividualPlayer", object)
    args = module.create_arg_parser().parse_args(["--population", "2", "--fitness", "score-priority"])
    assert run_training(args, render=render) == 0
    assert seen == ["score-priority"]


@pytest.mark.parametrize(("module", "render"), [(main, True), (train, False)])
def test_training_can_explicitly_select_legacy_fitness(monkeypatch, module, render):
    seen = []

    class FakeGA:
        def __init__(self, population, **kwargs):
            seen.append(kwargs["fitness_variant"])
            self.run_dir = "test-runs"

        def start(self, generations):
            pass

    monkeypatch.setattr("src.training_cli.GeneticAlgorithm", FakeGA)
    monkeypatch.setattr("src.training_cli.IndividualPlayer", object)
    args = module.create_arg_parser().parse_args(["--population", "2", "--fitness", "legacy"])
    assert run_training(args, render=render) == 0
    assert seen == ["legacy"]


def test_headless_cli_rejects_unbounded_timeout():
    with pytest.raises(SystemExit):
        train.main(["--population", "2", "--timeout", "-1", "--generations", "1"])


@pytest.mark.parametrize("timeout", ["nan", "inf", "0"])
def test_cli_rejects_non_finite_or_zero_timeout(timeout):
    with pytest.raises(SystemExit):
        train.main(["--population", "2", "--timeout", timeout, "--generations", "1"])


def test_seed_everything_repeats_all_random_sources():
    seed_everything(72)
    first = (random.random(), np.random.random(), torch.rand(1).item())
    first_weights = IndividualPlayer().neural_net.layers[0][0].weight.clone()

    seed_everything(72)
    second = (random.random(), np.random.random(), torch.rand(1).item())
    second_weights = IndividualPlayer().neural_net.layers[0][0].weight.clone()

    assert first == second
    assert torch.equal(first_weights, second_weights)


def test_headless_epoch_uses_configured_time_step(monkeypatch):
    captured = {}

    class FakeGame:
        def __init__(self, players, **kwargs):
            captured["players"] = players
            captured["settings"] = kwargs
            self.zones = [
                SimpleNamespace(
                    ai_player=player, physical_steps=0, cpu_moves=0, serves_total=1,
                    serves_unsaveable_ai=0, serves_unsaveable_cpu=0,
                )
                for player in players
            ]

        def run_headless(self, step_delta, progress_callback=None):
            captured["step_delta"] = step_delta
            return captured["players"]

    monkeypatch.setattr("src.game.Game", FakeGame)
    fps, speed, steps = 40, 2, 5
    ga = GeneticAlgorithm(
        [IndividualPlayer(), IndividualPlayer()],
        render=False,
        timeout=0.1,
        fps=fps,
        speed=speed,
        steps_per_frame=steps,
    )

    ga.epoch()

    assert captured["settings"]["steps_per_frame"] == steps
    assert captured["settings"]["paddle_width"] == ga.validator.paddle_width == VARIABLES["PADDLE_WIDTH"]
    assert captured["step_delta"] == pytest.approx(1 / (fps * speed * steps))
    assert captured["settings"]["validation_status"] is None
    assert captured["settings"]["sound_enabled"] is False


@pytest.mark.parametrize("callback_delta", [0.001, 0.1, 1.0])
def test_rendered_training_uses_fixed_delta_regardless_of_callback(callback_delta):
    ga = GeneticAlgorithm([IndividualPlayer(), IndividualPlayer()], fps=20, speed=2, steps_per_frame=3)
    seen = []
    ga._rendered.game = SimpleNamespace(
        run_steps=lambda count, delta: seen.append((count, delta)),
        get_display_player=lambda: None,
        is_finished=False,
    )
    ga._rendered.phase = RenderedPhase.GAMEPLAY
    ga._rendered.update(callback_delta)
    assert seen == [(3, pytest.approx(1 / 120))]


def test_rendered_and_headless_training_use_same_tick_budget(monkeypatch, tmp_path):
    def run(render):
        seed_everything(311)
        ga = GeneticAlgorithm(
            [IndividualPlayer(), IndividualPlayer()], output_dir=tmp_path, render=render,
            seed=311, timeout=0.11, fps=20, speed=2, steps_per_frame=3, sound_enabled=False,
        )
        if render:
            ga._rendered.begin_generation(0)
            monkeypatch.setattr(ga._rendered, "set_display_scores", lambda game: None)
            while ga._rendered.phase == RenderedPhase.GAMEPLAY:
                ga._rendered.update(0.9)
        else:
            ga.epoch()
        return ga

    headless = run(False)
    rendered = run(True)
    assert rendered._gameplay_snapshot.normal_ticks == headless._gameplay_snapshot.normal_ticks
    assert rendered._gameplay_snapshot.simulated_time_seconds == pytest.approx(
        headless._gameplay_snapshot.simulated_time_seconds
    )
    assert [p.scores for p in rendered.population] == [p.scores for p in headless.population]


@pytest.mark.parametrize("paddle_width", [80, 110])
def test_validator_generates_fresh_scenarios_in_configured_ranges(monkeypatch, paddle_width):
    from src.ga.validation import EliteValidator
    from src.components.serves import spawn_bounds

    applied_scenarios = []

    class FakeGame:
        win_count = 20
        shutout_count = 20

        def __init__(self, players, **kwargs):
            self.player = players[0]
            self.zones = [SimpleNamespace(
                ball=SimpleNamespace(
                    pos_x=0,
                    pos_y=0,
                    speed=SimpleNamespace(y=2),
                ),
                ai_paddle=SimpleNamespace(pos_x=0),
                cpu_paddle=SimpleNamespace(pos_x=0),
                cpu_moves=0,
                physical_steps=0,
                reset_cpu_reaction=lambda: None,
                reset_serve_counters=lambda: None,
                record_serve=lambda ball: None,
            )]
            self.timeout = kwargs["timeout"]
            self.paddle_width = kwargs["paddle_width"]
            self.normal_ticks = 0

        def run_headless(self, step_delta):
            zone = self.zones[0]
            applied_scenarios.append((
                self.timeout,
                self.paddle_width,
                zone.ball.pos_x,
                zone.ball.pos_y,
                1 if zone.ball.speed.y > 0 else -1,
                zone.ai_paddle.pos_x,
                zone.cpu_paddle.pos_x,
            ))
            scenario_index = len(applied_scenarios) - 1
            self.player.scores.player = int(scenario_index < self.win_count)
            self.player.scores.cpu = int(scenario_index >= self.shutout_count)
            self.player.scores.left_moves = scenario_index
            self.player.scores.right_moves = 1
            zone.cpu_moves = scenario_index + 2
            zone.physical_steps = scenario_index + 3
            self.normal_ticks = scenario_index + 3

    monkeypatch.setattr("src.game.Game", FakeGame)
    validator = EliteValidator(seed=23, games=20, paddle_width=paddle_width)
    scenarios = validator.scenarios_for(0)
    elite = IndividualPlayer()

    random.seed(91)
    np.random.seed(91)
    torch.manual_seed(91)
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state().clone()
    result = validator.evaluate(elite, 0)

    assert len(scenarios) == 20
    assert {scenario.ball_vertical_direction for scenario in scenarios} == {-1, 1}
    assert all(6 <= scenario.duration <= 18 for scenario in scenarios)
    assert all(scenario.paddle_width == paddle_width for scenario in scenarios)
    for scenario in scenarios:
        bounds = spawn_bounds(validator.serve_geometry, scenario.ball_vertical_direction)
        assert bounds.x_min <= scenario.ball_x <= bounds.x_max
        assert bounds.y_min <= scenario.ball_y <= bounds.y_max
    assert all(paddle_width / 2 <= scenario.ai_paddle_x <= 476 - paddle_width / 2 for scenario in scenarios)
    assert all(paddle_width / 2 <= scenario.cpu_paddle_x <= 476 - paddle_width / 2 for scenario in scenarios)
    assert scenarios == validator.scenarios_for(0)
    assert len({scenario.duration for scenario in scenarios}) > 1
    assert len({scenario.ball_x for scenario in scenarios}) > 1
    assert len({scenario.ai_paddle_x for scenario in scenarios}) > 1
    assert len({scenario.cpu_paddle_x for scenario in scenarios}) > 1
    assert scenarios != validator.scenarios_for(1)
    assert result.win_rate == 1
    assert result.shutout_rate == 1
    assert result.reached
    assert len(applied_scenarios) == 20
    assert all(6 <= applied[0] <= 18 and applied[1] == paddle_width for applied in applied_scenarios)
    assert all(scenario.paddle_width == paddle_width for scenario in result.scenarios)
    for index, scenario in enumerate(result.scenarios):
        assert (scenario.left_moves, scenario.right_moves, scenario.total_moves) == (index, 1, index + 1)
        assert (scenario.cpu_moves, scenario.normal_ticks, scenario.physical_steps) == (
            index + 2, index + 3, index + 3
        )
    assert random.getstate() == python_state
    assert all(np.array_equal(actual, expected) if isinstance(actual, np.ndarray) else actual == expected
               for actual, expected in zip(np.random.get_state(), numpy_state))
    assert torch.equal(torch.random.get_rng_state(), torch_state)

    applied_scenarios.clear()
    FakeGame.win_count = 18
    below_target = validator.evaluate(elite, 2)
    assert below_target.win_rate == 0.9
    assert below_target.shutout_rate == 1
    assert not below_target.reached


def test_rendered_training_keeps_one_window_through_two_generations(tmp_path, monkeypatch):
    from src.ga.validation import ValidationScenario

    class FakeZone:
        def __init__(self, player):
            self.ai_player = player
            self.ball = SimpleNamespace(
                pos_x=0,
                pos_y=0,
                speed=SimpleNamespace(y=2),
            )
            self.ai_paddle = SimpleNamespace(pos_x=0)
            self.cpu_paddle = SimpleNamespace(pos_x=0)
            self.cpu_moves = 0
            self.physical_steps = 0
            self.serves_total = 1
            self.serves_unsaveable_ai = 0
            self.serves_unsaveable_cpu = 0

        def reset_serve_counters(self):
            pass

        def reset_cpu_reaction(self):
            pass

        def record_serve(self, ball):
            pass

    class FakeGame:
        instance = None

        def __init__(self, players, **kwargs):
            self.play_width = 476
            self.height = 500
            self.training_update_callback = None
            self.training_close_callback = None
            self.validation_status = kwargs["validation_status"]
            self.sound_enabled = kwargs["sound_enabled"]
            self.training_scores = DisplayScores()
            self.validation_record = (0, 0, 0)
            self.configure_calls = 0
            self.started = 0
            self.drawn_phases = []
            self.simulation_steps = []
            self.paddle_widths = []
            self.configure_epoch(
                players,
                timeout=kwargs["timeout"],
                paddle_width=kwargs["paddle_width"],
                phase=kwargs["training_phase"],
                generation=kwargs["generation"],
            )
            FakeGame.instance = self

        def configure_epoch(
            self, players, *, timeout, phase=None, generation=None,
            paddle_width=None, validation_scenario=0, validation_count=0, difficulty=None,
        ):
            self.players = players
            self.timeout = timeout
            self.training_phase = phase or self.training_phase
            self.generation = generation if generation is not None else self.generation
            self.validation_scenario = validation_scenario
            self.validation_count = validation_count
            self.paddle_widths.append((phase, paddle_width))
            self.zones = [FakeZone(player) for player in players]
            self.time_running = 0
            self.normal_ticks = 0
            self._finished = False
            self.configure_calls += 1

        @property
        def is_finished(self):
            return self._finished

        def run_steps(self, steps, step_delta):
            self.simulation_steps.append((steps, step_delta))
            self.players[0].scores.player = 1
            self.players[0].scores.cpu = 0
            self.time_running = self.timeout
            self._finished = True

        def get_display_player(self):
            return self.players[0]

        def start(self):
            self.started += 1
            for _ in range(80):
                if ga._rendered.phase in (RenderedPhase.COMPLETE, RenderedPhase.STOPPED):
                    break
                self.training_update_callback(1 / 60)
                self.drawn_phases.append(
                    (self.training_phase, self.validation_scenario, self.validation_count)
                )
            assert ga._rendered.phase == RenderedPhase.COMPLETE

    monkeypatch.setattr("src.game.Game", FakeGame)
    monkeypatch.setitem(VARIABLES, "PADDLE_WIDTH", 110)
    ga = GeneticAlgorithm(
        [IndividualPlayer(), IndividualPlayer()],
        output_dir=tmp_path,
        render=True,
        timeout=1,
        validation_games=20,
    )
    ga.validator.scenarios_for = lambda generation: [
        ValidationScenario(
            seed=index + 1,
            duration=1,
            paddle_width=ga.paddle_width,
            ball_x=100,
            ball_y=200,
            ball_vertical_direction=1,
            ai_paddle_x=100,
            cpu_paddle_x=300,
            ball_vx=1,
            ball_vy=4,
        )
        for index in range(20)
    ]

    ga.start(runs=2)

    game = FakeGame.instance
    assert game.started == 1
    assert game.configure_calls == 42  # each generation and all 20 scenarios share the window
    assert all(width == 110 for _, width in game.paddle_widths)
    settings = json.loads((ga.run_dir / "settings.json").read_text(encoding="utf-8"))
    assert settings["variables"]["PADDLE_WIDTH"] == 110
    assert settings["validation"]["paddle_width_range_pixels"] == [110, 110]
    assert any(phase == "Pool validation" for phase, _, _ in game.drawn_phases)
    assert {count for _, _, count in game.drawn_phases if count} == {20}
    assert [scenario for _, scenario, count in game.drawn_phases if count] == list(range(1, 21)) * 2
    assert game.training_phase == "Training complete"
    assert ga.generation == 1
    assert (ga.run_dir / "validation.csv").is_file()
    assert len((ga.run_dir / "validation.csv").read_text(encoding="utf-8").splitlines()) == 3
    validation_steps = [
        (steps, delta)
        for steps, delta in game.simulation_steps
        if delta == pytest.approx(1 / (ga.fps * ga.speed * ga.steps_per_frame))
    ]
    assert len(validation_steps) == 42  # both gameplay generations and all validation scenarios
    assert all(steps == ga.steps_per_frame for steps, _ in validation_steps)
    assert all(delta == pytest.approx(1 / (ga.fps * ga.speed * ga.steps_per_frame))
               for _, delta in validation_steps)


def test_closing_during_validation_restores_rng_and_stops_transitions():
    from src.ga.validation import EliteValidator

    validator = EliteValidator(seed=7, games=2)
    elite = IndividualPlayer()
    random.seed(41)
    np.random.seed(41)
    torch.manual_seed(41)
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state().clone()
    run = validator.start(elite, 0)

    run.close()

    assert random.getstate() == python_state
    assert all(
        np.array_equal(actual, expected) if isinstance(actual, np.ndarray) else actual == expected
        for actual, expected in zip(np.random.get_state(), numpy_state)
    )
    assert torch.equal(torch.random.get_rng_state(), torch_state)

    ga = GeneticAlgorithm([IndividualPlayer(), IndividualPlayer()], render=True, timeout=1)
    closed = []
    ga._rendered.validation_run = SimpleNamespace(close=lambda: closed.append(True))
    ga._rendered.phase = RenderedPhase.VALIDATION
    ga._rendered.cancel()
    ga._rendered.update(1 / 60)

    assert closed == [True]
    assert ga._rendered.phase == RenderedPhase.STOPPED
    assert ga.generation == 0


def test_rendered_and_headless_validation_share_scenario_metrics():
    from src.ga.validation import EliteValidator

    validator = EliteValidator(
        seed=17,
        games=2,
        duration_range=(0.01, 0.01),
        fps=60,
        speed=2.5,
        steps_per_frame=1,
        paddle_width=110,
        difficulty=6,
    )
    elite = IndividualPlayer()
    headless_result = validator.evaluate(elite, 3)
    rendered_game = Game(
        [elite],
        timeout=0.01,
        fps=60,
        speed=2.5,
        steps_per_frame=1,
    )
    rendered_run = validator.start(elite, 3, game=rendered_game)
    assert rendered_game.zones[0].ai_paddle.width == 110
    assert rendered_game.zones[0].cpu_paddle.width == 110
    assert rendered_game.zones[0].serve_geometry.difficulty == 6
    zone = rendered_game.zones[0]
    assert zone.serves_total == 1
    from src.components.serves import is_serve_reachable
    paddle = zone.ai_paddle if zone.ball.speed.y > 0 else zone.cpu_paddle
    missed = not is_serve_reachable(zone.serve_geometry, zone.ball.pos_x, zone.ball.pos_y,
                                    zone.ball.speed.x, zone.ball.speed.y, paddle.pos_x)
    assert zone.serves_unsaveable_ai + zone.serves_unsaveable_cpu == int(missed)
    step_delta = 1 / (validator.fps * validator.speed * validator.steps_per_frame)
    while not rendered_run.is_complete:
        rendered_run.advance(1, step_delta)

    assert rendered_run.result == headless_result


def test_shared_width_applies_to_game_tester_and_validator(monkeypatch, tmp_path):
    from src.ga.validation import EliteValidator

    monkeypatch.setitem(VARIABLES, "PADDLE_WIDTH", 110)
    player = IndividualPlayer()
    game = Game([player])
    assert game.paddle_width == 110
    assert game.zones[0].ai_paddle.width == game.zones[0].cpu_paddle.width == 110
    assert EliteValidator(seed=1).scenarios_for(0)[0].paddle_width == 110
    ga = GeneticAlgorithm([IndividualPlayer(), IndividualPlayer()], render=False)
    assert ga.paddle_width == ga.validator.paddle_width == 110

    captured = []

    def fake_start(self):
        captured.append(self.paddle_width)

    monkeypatch.setattr(tester, "load_player", lambda *args: player)
    monkeypatch.setattr(tester, "find_latest_checkpoint", lambda *args: tmp_path / "elite_model.pt")
    monkeypatch.setattr(Game, "start", fake_start)
    assert tester.main(["--no-sound"]) == 0
    assert captured == [110]


def test_headless_run_records_and_validates_training_width(tmp_path, monkeypatch):
    monkeypatch.setitem(VARIABLES, "PADDLE_WIDTH", 110)
    ga = GeneticAlgorithm(
        [IndividualPlayer(), IndividualPlayer()], output_dir=tmp_path, render=False,
        seed=11, timeout=1, fps=1, speed=2.5, steps_per_frame=1, validation_games=2, difficulty=6,
    )
    ga.start(1)
    settings = json.loads((ga.run_dir / "settings.json").read_text(encoding="utf-8"))
    result = json.loads((ga.run_dir / "validation_scenarios.jsonl").read_text(encoding="utf-8"))
    assert settings["variables"]["PADDLE_WIDTH"] == 110
    assert settings["variables"]["DIFFICULTY"] == settings["spawn"]["difficulty"] == 6
    assert settings["spawn"]["serve_forgiveness"] == pytest.approx(0.4)
    assert settings["spawn"]["down"]["effective_serve_forgiveness"] == pytest.approx(0.4)
    assert settings["validation"]["paddle_width_range_pixels"] == [110, 110]
    assert [scenario["paddle_width"] for scenario in result["scenarios"]] == [110, 110]


def test_run_records_and_warns_when_requested_forgiveness_is_clamped(tmp_path, monkeypatch):
    """Keep requested and achievable margins distinct in reproducibility data."""
    warnings = []
    monkeypatch.setattr("src.ga.ga_core.algorithm.logger.warning", lambda *args: warnings.append(args))
    ga = GeneticAlgorithm(
        [IndividualPlayer(), IndividualPlayer()], output_dir=tmp_path, render=False,
        seed=11, timeout=0.01, fps=1, speed=2.5, steps_per_frame=1, validation_games=1, difficulty=0,
    )
    ga.start(1)
    settings = json.loads((ga.run_dir / "settings.json").read_text(encoding="utf-8"))
    assert settings["variables"]["DIFFICULTY"] == settings["spawn"]["difficulty"] == 0
    assert settings["spawn"]["serve_forgiveness"] == 1
    assert 0 < settings["spawn"]["down"]["effective_serve_forgiveness"] < 1
    assert len(warnings) == 2


@pytest.mark.parametrize("paddle_width", [0, -1, 477, float("nan"), float("inf"), True, "80"])
def test_invalid_paddle_widths_are_rejected(paddle_width):
    from src.ga.validation import EliteValidator

    with pytest.raises(ValueError, match="Paddle width"):
        EliteValidator(seed=1, paddle_width=paddle_width)
    game = Game([IndividualPlayer()])
    with pytest.raises(ValueError, match="Paddle width"):
        game.configure_epoch(game.players, paddle_width=paddle_width)
    assert game.paddle_width == 80


def test_validation_success_latches_and_does_not_stop_training(tmp_path, monkeypatch):
    population = [IndividualPlayer() for _ in range(4)]
    ga = GeneticAlgorithm(population, output_dir=tmp_path, render=False, timeout=1, validation_games=1)
    ga.epoch = lambda: None

    def successful_validation(players, generation):
        scenario = ga.validator.scenarios_for(generation)[0]
        result = ScenarioResult(
            **asdict(scenario), player_score=1, cpu_score=0, win=True, shutout=True,
            left_moves=0, right_moves=0, total_moves=0, cpu_moves=0, normal_ticks=1, physical_steps=1,
        )
        return [ga.validator.aggregate(generation, [result]) for _ in players]

    monkeypatch.setattr(ga.validator, "evaluate_pool", successful_validation)
    ga.start(runs=2)

    assert ga.generation == 1
    assert ga.validation_reached
    assert ga.validation_status.reached


def test_headless_progress_callback_reports_completion():
    game = Game([IndividualPlayer()], width=400, height=500, timeout=0.03)
    progress = []
    step_delta = 0.01

    game.run_headless(step_delta, lambda steps, total, elapsed: progress.append((steps, total)))

    assert progress
    assert progress[-1][0] == 3
    assert progress[-1][1] == 3
    assert game.time_running >= game.timeout


def test_tester_finds_latest_run_checkpoint_and_loads_it(tmp_path):
    older = tmp_path / "20260101"
    newer = tmp_path / "20260102"
    older.mkdir()
    newer.mkdir()
    player = IndividualPlayer()
    player.neural_net.save_weights(older / "elite_model.pt")
    player.neural_net.save_weights(newer / "elite_model.pt")

    checkpoint = find_latest_checkpoint(tmp_path)
    loaded = load_player(checkpoint)

    assert checkpoint.parent == newer
    assert len(loaded.neural_net.layers) == 3
