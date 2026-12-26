import random
import csv
import json
from copy import deepcopy
from dataclasses import asdict
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from src.ga import GeneticAlgorithm
from src.ga.player import IndividualPlayer
from src.ga.validation import EliteValidator
from src.ga.validation_state import ScenarioResult
from src.game import Game
from src.timing import simulation_delta
from scripts.benchmark_artifacts import validate_run


def _result(validator, *, player_score, cpu_score):
    scenario = validator.scenarios_for(0)[0]
    outcome = ScenarioResult(
        **asdict(scenario), player_score=player_score, cpu_score=cpu_score,
        win=player_score > cpu_score, shutout=cpu_score == 0,
        left_moves=0, right_moves=0, total_moves=0, cpu_moves=0, normal_ticks=1, physical_steps=1,
    )
    return validator.aggregate(0, [outcome])


def test_pooled_scenarios_share_starts_and_isolate_serve_rng():
    validator = EliteValidator(seed=23, games=1, duration_range=(0.2, 0.2),
                               fps=10, speed=2.5, steps_per_frame=2)
    player = IndividualPlayer()
    before_python = random.getstate()
    before_numpy = np.random.get_state()
    before_torch = torch.random.get_rng_state().clone()
    run = validator.start_pool([player, deepcopy(player)], 0)
    try:
        first, second = run.game.zones
        assert first.serve_rng is not second.serve_rng
        assert (first.ball.center, first.ball.speed.x, first.ball.speed.y,
                first.ai_paddle.pos_x, first.cpu_paddle.pos_x) == (
            second.ball.center, second.ball.speed.x, second.ball.speed.y,
            second.ai_paddle.pos_x, second.cpu_paddle.pos_x,
        )
        first.respawn_ball(first.ball)
        first_serve = (first.ball.center, first.ball.speed.x, first.ball.speed.y)
        first.respawn_ball(first.ball)
        second.respawn_ball(second.ball)
        assert first_serve == (second.ball.center, second.ball.speed.x, second.ball.speed.y)
    finally:
        run.close()
    assert random.getstate() == before_python
    after_numpy = np.random.get_state()
    assert all(np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b
               for a, b in zip(before_numpy, after_numpy))
    assert torch.equal(torch.random.get_rng_state(), before_torch)


def test_pooled_headless_and_incremental_results_match():
    validator = EliteValidator(seed=29, games=2, duration_range=(0.2, 0.3),
                               fps=10, speed=2.5, steps_per_frame=2)
    players = [IndividualPlayer(), IndividualPlayer()]
    expected = validator.evaluate_pool(players, 0)
    rendered_game = Game([IndividualPlayer()], fps=10, speed=2.5, steps_per_frame=2)
    run = validator.start_pool(players, 0, game=rendered_game)
    try:
        while not run.is_complete:
            run.advance(2, simulation_delta(10, 2.5, 2))
        assert run.pool_results == expected
    finally:
        run.close()


def test_identical_pool_players_complete_with_identical_results():
    validator = EliteValidator(seed=32, games=2, duration_range=(0.5, 0.5),
                               fps=10, speed=2.5, steps_per_frame=2)
    player = IndividualPlayer()
    results = validator.evaluate_pool([player, deepcopy(player)], 0)
    assert results[0] == results[1]


def test_pool_bonus_reranks_before_selection_and_records_raw_fitness(tmp_path):
    players = [IndividualPlayer() for _ in range(20)]
    ga = GeneticAlgorithm(players, output_dir=tmp_path, render=False, validation_games=1)
    for player in players:
        player.scores.fitness = 0
    players[0].scores.fitness = 10
    players[1].scores.fitness = 9.5
    first, second = players[:2]
    candidates = ga._validation_candidates()
    ga._finish_fitness_calculation = Mock(side_effect=lambda: ga.population.sort(
        key=lambda player: player.scores.fitness, reverse=True))
    ga._record_validation = Mock()
    ga._artifacts.append_pool_validation = Mock()
    loss = _result(ga.validator, player_score=0, cpu_score=1)
    win = _result(ga.validator, player_score=1, cpu_score=0)

    ga._finish_pool_validation(candidates, [loss, win])

    assert ga.population[0] is second
    assert first.scores.fitness == 10
    assert second.scores.fitness == 10.5
    records = ga._artifacts.append_pool_validation.call_args.args[1]
    assert records[1]["training_fitness"] == 9.5
    assert records[1]["validation_bonus"] == 1
    ga._record_validation.assert_called_once_with(win)


def test_scoreless_tie_receives_only_the_shutout_half_of_the_bonus(tmp_path):
    players = [IndividualPlayer(), IndividualPlayer()]
    ga = GeneticAlgorithm(players, output_dir=tmp_path, render=False, validation_games=1)
    players[0].scores.fitness = 10
    players[1].scores.fitness = 0
    ga._finish_fitness_calculation = Mock()
    ga._record_validation = Mock()
    ga._artifacts.append_pool_validation = Mock()

    ga._finish_pool_validation([players[0]], [_result(ga.validator, player_score=0, cpu_score=0)])

    assert players[0].scores.fitness == pytest.approx(10.5)
    assert players[1].scores.fitness == 0


@pytest.mark.parametrize(("tied", "expected"), [(0, 0.1), (-10, 1), (10, 1)])
def test_pool_bonus_uses_tied_fitness_fallback(tmp_path, tied, expected):
    players = [IndividualPlayer(), IndividualPlayer()]
    ga = GeneticAlgorithm(players, output_dir=tmp_path, render=False, validation_games=1)
    for player in players:
        player.scores.fitness = tied
    ga._finish_fitness_calculation = Mock()
    ga._record_validation = Mock()
    ga._artifacts.append_pool_validation = Mock()

    ga._finish_pool_validation([players[0]], [_result(ga.validator, player_score=1, cpu_score=0)])

    assert players[0].scores.fitness == pytest.approx(tied + expected)


def test_pool_rejects_incomplete_results_without_mutating_scores(tmp_path):
    players = [IndividualPlayer(), IndividualPlayer()]
    ga = GeneticAlgorithm(players, output_dir=tmp_path, render=False, validation_games=1)
    result = _result(ga.validator, player_score=1, cpu_score=0)
    result.scenarios.clear()
    before = [player.scores.fitness for player in players]
    with pytest.raises(ValueError, match="incomplete"):
        ga._finish_pool_validation([players[0]], [result])
    assert [player.scores.fitness for player in players] == before
    assert not ga.run_dir.exists()


def test_training_persists_pooled_results_and_benchmarkable_winner(tmp_path):
    players = [IndividualPlayer() for _ in range(20)]
    ga = GeneticAlgorithm(players, output_dir=tmp_path, render=False, seed=31, timeout=0.1,
                          fps=1, speed=2.5, steps_per_frame=1, validation_games=1)
    ga.start(1)

    pool = json.loads((ga.run_dir / "validation_pool.jsonl").read_text(encoding="utf-8"))
    assert len(pool["candidates"]) == 2
    with (ga.run_dir / "individuals.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    winner = rows[0]
    assert winner["uid"] in {candidate["uid"] for candidate in pool["candidates"]}
    selected = next(candidate for candidate in pool["candidates"] if candidate["uid"] == winner["uid"])
    assert float(winner["selection_fitness"]) == pytest.approx(selected["selection_fitness"])
    assert float(winner["fitness"]) == pytest.approx(selected["training_fitness"])
    assert float(winner["validation_bonus"]) == pytest.approx(selected["validation_bonus"])
    settings, checkpoints = validate_run(ga.run_dir)
    assert settings["validation"]["policy_version"] == 1
    assert checkpoints == [ga.run_dir / "checkpoints" / "p0gen0.pt"]
