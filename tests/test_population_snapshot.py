import hashlib
import json

import pytest
import torch

from src.ga.player import IndividualPlayer
from src.ga.population_snapshot import load_population_snapshot, save_population_snapshot


def test_snapshot_round_trip_preserves_population_and_rng(tmp_path):
    players = [IndividualPlayer(), IndividualPlayer()]
    players[0].scores.player = 3
    players[0].calculate_fitness()
    players[0].age = 4
    players[0].crossover_cut_points = (2, 8)
    state = torch.random.get_rng_state().clone()
    path = tmp_path / "generation-0"

    save_population_snapshot(path, players, {"generation": 0})

    assert torch.equal(state, torch.random.get_rng_state())
    loaded, metadata = load_population_snapshot(path)
    assert metadata == {"generation": 0}
    assert [player.uid for player in loaded] == [player.uid for player in players]
    assert loaded[0].scores == players[0].scores
    assert loaded[0].age == 4
    assert loaded[0].crossover_cut_points == (2, 8)
    for original, restored in zip(players, loaded):
        assert all(torch.equal(a, b) for a, b in zip(
            original.neural_net.state_dict().values(), restored.neural_net.state_dict().values()
        ))


@pytest.mark.parametrize("variant", ["legacy", "score-priority"])
def test_snapshot_preserves_version_one_player_record_schema(tmp_path, variant):
    """Keep the saved score and fitness fields readable by version-one consumers."""
    player = IndividualPlayer()
    player.scores.player, player.scores.cpu, player.scores.left_moves = 3, 1, 2
    player.movement_physical_steps = 10
    player.calculate_fitness(variant, movement_bonus_weight=11)
    expected = {
        "scores": player.scores.as_dict(),
        "fit_scores": player.fit_scores.as_dict(),
        "fitness_decomposition": player.fitness_decomposition.as_dict(),
    }
    path = tmp_path / "population"
    save_population_snapshot(path, [player], {"generation": 1})

    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["version"] == 1
    state = manifest["members"][0]["state"]
    assert state["scores"] == {
        "Player": 3, "CPU": 1, "Left Moves": 2, "Right Moves": 0,
        "Player Hits": 0, "CPU Hits": 0, "Hit Streak": 0, "Winning Streak": 0,
        "fitness": player.get_fitness(),
    }
    if variant == "legacy":
        assert set(state["fit_scores"]) == {
            "Gap", "Move-bonus", "Hits", "Hits-streak", "Winning-streak",
            "Score Ratio", "Total Moves", "Move Ratio", "Fitness",
        }
        assert set(state["fitness_decomposition"]) == {
            "gap_score", "move_bonus", "hits_score", "hits_streak_score", "winning_streak_score",
            "pre_multiplier_sum", "score_ratio_multiplier", "victory_bonus_multiplier", "fitness",
            "move_bonus_share", "had_negative_pre_multiplier",
        }
    else:
        assert set(state["fit_scores"]) == {"Score Ratio", "Total Moves", "Move Ratio"}
        assert set(state["fitness_decomposition"]) == {
            "gap_score", "cpu_preference", "tie_budget", "hits_score", "hits_streak_score",
            "move_bonus", "movement_baseline_rate", "movement_expected_moves", "fitness",
        }
    for name, value in expected.items():
        assert state[name] == value
    restored, _ = load_population_snapshot(path)
    for name, value in expected.items():
        assert getattr(restored[0], name).as_dict() == value
    assert restored[0].movement_physical_steps == 10
    assert restored[0].movement_baseline_rate == player.movement_baseline_rate


def test_snapshot_loads_original_version_one_dictionary_records(tmp_path):
    """Load score and fitness dictionaries written before typed player state."""
    path = tmp_path / "population"
    save_population_snapshot(path, [IndividualPlayer()], {})
    manifest_path = path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    state = manifest["members"][0]["state"]
    state["scores"] = {
        "Player": 2, "CPU": 1, "Left Moves": 3, "Right Moves": 4,
        "Player Hits": 5, "CPU Hits": 6, "Hit Streak": 7, "Winning Streak": 8, "fitness": 12.5,
    }
    state["fit_scores"] = {"Score Ratio": 1.0, "Total Moves": 7, "Move Ratio": 0.75}
    state["fitness_decomposition"] = {
        "gap_score": 1, "cpu_preference": 0.25, "tie_budget": 0.04, "hits_score": 0.02,
        "hits_streak_score": 0.01, "move_bonus": 0.0, "movement_baseline_rate": 0.0,
        "movement_expected_moves": 0.0, "fitness": 12.5,
    }
    state["fitness_variant"] = "score-priority"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    players, _ = load_population_snapshot(path)
    restored = players[0]
    assert restored.scores.as_dict() == state["scores"]
    assert restored.fit_scores.as_dict() == state["fit_scores"]
    assert restored.fitness_decomposition.as_dict() == state["fitness_decomposition"]


def test_snapshot_rejects_corruption_without_changing_original(tmp_path):
    path = tmp_path / "generation-0"
    save_population_snapshot(path, [IndividualPlayer()], {})
    (path / "member-000000.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        load_population_snapshot(path)
    with pytest.raises(FileExistsError):
        save_population_snapshot(path, [IndividualPlayer()], {})
    assert (path / "member-000000.pt").read_bytes() == b"corrupt"


def test_snapshot_rejects_five_neuron_network_architecture(tmp_path):
    """A five-neuron snapshot cannot be restored into the eight-neuron network."""
    path = tmp_path / "population"
    save_population_snapshot(path, [IndividualPlayer()], {})
    weights_path = path / "member-000000.pt"
    weights = torch.load(weights_path, weights_only=True)
    weights["layers.1.0.weight"] = torch.zeros(5, 10)
    weights["layers.1.0.bias"] = torch.zeros(5)
    weights["layers.2.0.weight"] = torch.zeros(3, 5)
    torch.save(weights, weights_path)
    manifest_path = path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["members"][0]["sha256"] = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="Incompatible weights"):
        load_population_snapshot(path)


def test_snapshot_rejects_duplicate_members_and_path_traversal(tmp_path):
    path = tmp_path / "generation-0"
    player = IndividualPlayer()
    with pytest.raises(ValueError, match="Duplicate"):
        save_population_snapshot(path, [player, player], {})
    assert not path.exists()
    save_population_snapshot(path, [player], {})
    manifest_path = path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["members"][0]["weights"] = "..\\outside.pt"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid record"):
        load_population_snapshot(path)


@pytest.mark.parametrize("failure_point", ["save", "verify", "publish"])
def test_snapshot_write_failure_preserves_previous_generation(tmp_path, monkeypatch, failure_point):
    """A failed new snapshot must not damage the last published generation."""
    import src.ga.population_snapshot as snapshot

    previous = tmp_path / "generation-0"
    destination = tmp_path / "generation-1"
    player = IndividualPlayer()
    save_population_snapshot(previous, [player], {"generation": 0})

    def fail(*args, **kwargs):
        raise OSError("injected snapshot failure")

    with monkeypatch.context() as patch:
        if failure_point == "save":
            patch.setattr(snapshot.torch, "save", fail)
        elif failure_point == "verify":
            patch.setattr(snapshot, "load_population_snapshot", fail)
        else:
            patch.setattr(snapshot.os, "rename", fail)
        with pytest.raises(OSError, match="injected"):
            save_population_snapshot(destination, [player], {"generation": 1})

    assert not destination.exists()
    assert not list(tmp_path.glob(".population-staging-*"))
    restored, metadata = load_population_snapshot(previous)
    assert restored[0].uid == player.uid
    assert metadata == {"generation": 0}
