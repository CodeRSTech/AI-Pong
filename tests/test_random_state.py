import json
import random
from copy import deepcopy

import numpy as np
import pytest
import torch

from src.ga.random_state import capture_random_state, restore_random_state
from src.ga.player import IndividualPlayer
from src.ga.population_snapshot import load_population_snapshot, save_population_snapshot


def test_random_state_round_trip_restores_all_streams():
    state = json.loads(json.dumps(capture_random_state()))
    expected = (random.random(), np.random.random(), torch.rand(3))
    expected_cuda = torch.rand(3, device="cuda") if torch.cuda.is_available() else None
    restore_random_state(state)
    actual = (random.random(), np.random.random(), torch.rand(3))
    assert actual[0] == expected[0]
    assert actual[1] == expected[1]
    assert torch.equal(actual[2], expected[2])
    if expected_cuda is not None:
        assert torch.equal(torch.rand(3, device="cuda"), expected_cuda)


@pytest.mark.parametrize("part", ["python", "numpy", "torch", "cuda"])
def test_invalid_state_does_not_change_any_stream(part):
    state = capture_random_state()
    invalid = deepcopy(state)
    invalid[part] = None
    with pytest.raises(ValueError):
        restore_random_state(invalid)
    assert capture_random_state() == state


def test_random_state_survives_population_snapshot(tmp_path):
    players = [IndividualPlayer(), IndividualPlayer()]
    state = capture_random_state()
    save_population_snapshot(tmp_path / "population", players, {"random_state": state})
    expected = (random.random(), np.random.random(), torch.rand(3))
    _, metadata = load_population_snapshot(tmp_path / "population")
    restore_random_state(metadata["random_state"])
    assert random.random() == expected[0]
    assert np.random.random() == expected[1]
    assert torch.equal(torch.rand(3), expected[2])


def test_cuda_device_count_mismatch_fails_without_changing_random_streams():
    state = capture_random_state()
    invalid = deepcopy(state)
    invalid["cuda"].append("AA==")
    with pytest.raises(ValueError, match="device count"):
        restore_random_state(invalid)
    assert capture_random_state() == state
