import numpy as np
import pytest
import torch

from src.game import Game
from src.ga.network import BatchedPopulationBrain
from src.ga.player import IndividualPlayer, effective_action


def test_new_player_has_architecture_and_zeroed_scores():
    p = IndividualPlayer()
    assert len(p.neural_net.layers) == 3
    assert p.scores['fitness'] == 0
    assert p.scores['Player'] == 0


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
    good.scores.update({'Player': 5, 'CPU': 0, 'Player Hits': 10})
    bad.scores.update({'Player': 0, 'CPU': 5, 'CPU Hits': 10})
    assert good.calculate_fitness() > bad.calculate_fitness()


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
    assert player.scores["Left Moves"] == (direction == -1)
    assert player.scores["Right Moves"] == (direction == 1)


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


def test_checkpoint_compatibility_requires_new_output_shape(tmp_path):
    player = IndividualPlayer()
    new_path = tmp_path / "new.pt"
    player.neural_net.save_weights(str(new_path))
    IndividualPlayer().neural_net.load_weights(str(new_path))
    legacy = tmp_path / "legacy.pt"
    state = player.neural_net.state_dict()
    state["layers.2.0.weight"] = state["layers.2.0.weight"][:2]
    state["layers.2.0.bias"] = state["layers.2.0.bias"][:2]
    torch.save(state, legacy)
    with pytest.raises(RuntimeError, match="legacy two-output.*Retrain"):
        IndividualPlayer().neural_net.load_weights(str(legacy))
