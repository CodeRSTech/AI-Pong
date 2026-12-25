import numpy as np
import pytest
import torch

from src.game import Game
from src.ga.network import BatchedPopulationBrain, NeuralNet
from src.ga.player import IndividualPlayer, effective_action


def test_new_player_has_architecture_and_zeroed_scores():
    p = IndividualPlayer()
    assert len(p.neural_net.layers) == 3
    assert p.scores.fitness == 0
    assert p.scores.player == 0


def test_look_into_matches_allocating_observation():
    player = IndividualPlayer()
    zone = Game([player], width=400, height=500, timeout=-1).zones[0]
    expected = player.look(zone)
    reusable = np.empty(7, dtype=np.float32)

    player.look_into(zone, reusable)

    np.testing.assert_allclose(reusable, expected, rtol=1e-7)


def test_reset_hit_streak_tracks_max_hit_streak():
    p = IndividualPlayer()
    for _ in range(3):
        p.add_hit_to_streak()
    p.reset_hit_streak()
    assert p.max_hit_streak == 3
    assert p.current_hit_streak == 0


def test_reset_winning_streak_tracks_win_streak_only():
    p = IndividualPlayer()
    p.add_win_to_streak()
    p.add_win_to_streak()
    p.add_hit_to_streak()
    p.reset_winning_streak()
    assert p.max_win_streak == 2
    assert p.current_win_streak == 0
    assert p.current_hit_streak == 1


def test_fitness_rewards_winning():
    good, bad = IndividualPlayer(), IndividualPlayer()
    good.scores.player, good.scores.cpu, good.scores.player_hits = 5, 0, 10
    bad.scores.player, bad.scores.cpu, bad.scores.cpu_hits = 0, 5, 10
    assert good.calculate_fitness() > bad.calculate_fitness()


@pytest.mark.parametrize("cpu", [0, 1, 10, 1000])
def test_fitness_prioritizes_gap_and_fewer_cpu_points_for_equal_movement(cpu):
    weaker = IndividualPlayer()
    stronger = IndividualPlayer()
    weaker.scores.player, weaker.scores.cpu = cpu + 4, cpu + 1
    weaker.scores.player_hits, weaker.scores.hit_streak = 100000, 100000
    stronger.scores.player, stronger.scores.cpu = cpu + 3, cpu
    assert stronger.calculate_fitness("score-priority") > weaker.calculate_fitness("score-priority")
    stronger.scores.player, stronger.scores.cpu = cpu + 4, cpu
    assert stronger.calculate_fitness("score-priority") > weaker.calculate_fitness("score-priority")


def test_movement_reward_is_bounded_by_physical_steps():
    player = IndividualPlayer()
    player.scores.left_moves = 100
    player.calculate_fitness("score-priority")
    assert player.fitness_decomposition.move_bonus == 0
    player.movement_physical_steps = 100
    player.calculate_fitness("score-priority")
    capped = player.fitness_decomposition.move_bonus
    assert capped == pytest.approx(20)
    assert player.movement_baseline_rate == player.fitness_decomposition.movement_baseline_rate == 1
    player.scores.right_moves = 1
    with pytest.raises(ValueError, match="cannot exceed physical steps"):
        player.calculate_fitness("score-priority")


@pytest.mark.parametrize(("steps", "moves"), [(100, 25), (1000, 250)])
def test_movement_reward_scales_with_physical_opportunities(steps, moves):
    player = IndividualPlayer()
    player.movement_physical_steps = steps
    player.scores.left_moves = moves
    player.calculate_fitness("score-priority")
    assert player.fitness_decomposition.move_bonus == pytest.approx(10)


def test_movement_curve_has_diminishing_increments():
    player = IndividualPlayer()
    player.movement_physical_steps = 100
    bonuses = []
    for moves in (0, 25, 50, 75, 100):
        player.scores.left_moves = moves
        player.calculate_fitness("score-priority")
        bonuses.append(player.fitness_decomposition.move_bonus)
    assert bonuses == pytest.approx([0, 10, 15, 18, 20])
    assert all(a > b for a, b in zip(np.diff(bonuses), np.diff(bonuses)[1:]))


def test_early_movement_can_overcome_a_limited_score_deficit():
    moving, stationary = IndividualPlayer(), IndividualPlayer()
    moving.scores.cpu = 10
    moving.scores.left_moves = moving.movement_physical_steps = 100
    assert moving.calculate_fitness() > stationary.calculate_fitness()
    moving.scores.cpu = 30
    assert moving.calculate_fitness() < stationary.calculate_fitness()
    moving.scores.cpu = 10
    assert moving.calculate_fitness(movement_bonus_weight=2) < stationary.calculate_fitness()


@pytest.mark.parametrize("steps", [-1, 1.5, True, 2**31])
def test_fitness_rejects_invalid_physical_step_counts(steps):
    player = IndividualPlayer()
    player.movement_physical_steps = steps
    with pytest.raises(ValueError, match="physical_steps"):
        player.calculate_fitness()


@pytest.mark.parametrize("weight", [1.99, 20.01, float("nan"), float("inf")])
def test_fitness_rejects_invalid_movement_weights(weight):
    with pytest.raises(ValueError, match="Movement weight"):
        IndividualPlayer().calculate_fitness(movement_bonus_weight=weight)


@pytest.mark.parametrize("value", [-1, 1.5, True, 2**31])
def test_fitness_rejects_invalid_score_counts(value):
    player = IndividualPlayer()
    player.scores.cpu = value
    with pytest.raises(ValueError, match="CPU must be"):
        player.calculate_fitness("score-priority")


def test_fitness_rejects_scores_that_cannot_preserve_numeric_order():
    player = IndividualPlayer()
    player.scores.player, player.scores.cpu = 2**31 - 1, 100_000_000
    with pytest.raises(ValueError, match="numeric range"):
        player.calculate_fitness("score-priority")


def test_legacy_fitness_preserves_original_formula_when_selected():
    player = IndividualPlayer()
    player.scores.player, player.scores.cpu = 3, 0
    player.scores.left_moves, player.scores.right_moves = 600, 400
    player.scores.player_hits, player.scores.cpu_hits = 10, 8
    player.scores.hit_streak, player.scores.winning_streak = 4, 3
    expected = ((3 * 17 + 1000 * np.tanh(1) * 2 ** (2 * 400 / 600)
                 + 10 * (10 / 9) * 2 + 4 * 2.5 + 5 * np.tanh(3 / 5))
                * (3 + 1) ** 2 * 1.03)
    assert player.calculate_fitness("legacy") == pytest.approx(expected)
    assert player.fitness_variant == "legacy"
    assert "1.03000000 <victory>" in player.get_scores()


def test_score_priority_fitness_is_direct_call_default():
    player = IndividualPlayer()
    player.scores.player, player.scores.cpu = 2, 1
    default_fitness = player.calculate_fitness()
    default_parts = player.fitness_decomposition
    assert player.fitness_variant == "score-priority"

    explicit_player = IndividualPlayer()
    explicit_player.scores.player, explicit_player.scores.cpu = 2, 1
    assert explicit_player.calculate_fitness("score-priority") == pytest.approx(default_fitness)
    assert explicit_player.fitness_decomposition == default_parts


def test_invalid_fitness_variant_is_rejected():
    with pytest.raises(ValueError, match="Unknown fitness variant"):
        IndividualPlayer().calculate_fitness("unknown")


def test_str_is_callable():
    assert 'fitness' in str(IndividualPlayer())


@pytest.mark.parametrize(
    "left,stay,right,expected",
    [(False, False, False, 1), (False, False, True, 2),
     (False, True, False, 1), (False, True, True, 1),
     (True, False, False, 0), (True, False, True, 1),
     (True, True, False, 1), (True, True, True, 1)],
)
def test_stay_override_truth_table(left, stay, right, expected):
    player = IndividualPlayer()
    game = Game([player], timeout=-1)
    zone = game.zones[0]
    before = zone.ai_paddle.pos_x
    game.batched_brain = type("Brain", (), {
        "predict_batch": lambda self, inputs, indices=None: np.array([[left, stay, right]])
    })()
    assert effective_action(left, stay, right) == expected

    game.step_physical(1 / 60)

    direction = (-1, 0, 1)[expected]
    assert zone.ai_paddle.pos_x == pytest.approx(before + direction * max(2.0, zone.speed))
    assert player.scores.left_moves == (direction == -1)
    assert player.scores.right_moves == (direction == 1)


def test_single_and_batched_thresholds_include_stay():
    players = [IndividualPlayer(), IndividualPlayer()]
    for player in players:
        with torch.no_grad():
            for parameter in player.neural_net.parameters():
                parameter.zero_()
            player.neural_net.layers[-1][0].bias.copy_(torch.tensor([-0.01, 0.0, 0.01]))
    inputs = np.zeros((2, 7), dtype=np.float32)
    batched = BatchedPopulationBrain(players).predict_batch(inputs)
    single = np.asarray([player.think(row)[0] for player, row in zip(players, inputs)], dtype=bool)
    np.testing.assert_array_equal(single, [[False, False, True], [False, False, True]])
    np.testing.assert_array_equal(batched, single)


def test_stay_preserves_existing_no_direction_return_behavior():
    player = IndividualPlayer()
    zone = Game([player], timeout=-1).zones[0]
    assert player.apply_move(zone, False, False, False) is True
    assert player.apply_move(zone, True, False, True) is False
    assert player.apply_move(zone, False, True, False) is False


@pytest.mark.parametrize("hidden_size", [5, 8])
def test_checkpoint_compatibility_requires_new_output_shape(tmp_path, hidden_size):
    player = IndividualPlayer()
    new_path = tmp_path / "new.pt"
    player.neural_net.save_weights(str(new_path))
    IndividualPlayer().neural_net.load_weights(str(new_path))
    legacy = tmp_path / "legacy.pt"
    old_network = NeuralNet()
    old_network.add_layer(7, 10, "tanh")
    old_network.add_layer(10, hidden_size, "relu")
    old_network.add_layer(hidden_size, 2, "binary")
    old_network.save_weights(str(legacy))
    with pytest.raises(RuntimeError, match="legacy two-output.*Retrain"):
        IndividualPlayer().neural_net.load_weights(str(legacy))


def test_five_neuron_checkpoint_requires_matching_architecture(tmp_path):
    """Five-neuron checkpoint weights cannot load into the eight-neuron model."""
    previous = NeuralNet()
    previous.add_layer(7, 10, "tanh")
    previous.add_layer(10, 5, "relu")
    previous.add_layer(5, 3, "binary")
    path = tmp_path / "previous.pt"
    previous.save_weights(str(path))

    with pytest.raises(RuntimeError, match="7-10-5-3.*7-10-8-3.*Retrain"):
        IndividualPlayer().neural_net.load_weights(str(path))
