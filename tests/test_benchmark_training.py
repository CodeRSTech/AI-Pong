import csv
import json
import xml.etree.ElementTree as ET

import pytest
import torch

from scripts.benchmark_training import benchmark, main, validate_run
from src.ga import GeneticAlgorithm
from src.ga.player import IndividualPlayer
from src.training_cli import seed_everything


@pytest.fixture
def training_run(tmp_path):
    seed_everything(11)
    torch.set_num_threads(1)
    ga = GeneticAlgorithm(
        [IndividualPlayer(), IndividualPlayer()], output_dir=tmp_path, render=False,
        seed=11, timeout=2, fps=1, speed=1, steps_per_frame=1, validation_games=1,
    )
    ga.start(2)
    return ga.run_dir


def read_results(path):
    with (path / "benchmark.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    scenarios = [json.loads(line) for line in (path / "scenarios.jsonl").read_text(encoding="utf-8").splitlines()]
    return rows, scenarios


def test_fixed_suite_repeats_and_records_complete_results(training_run, tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    benchmark(training_run, first, seed=25, games=3)
    benchmark(training_run, second, seed=25, games=3)
    rows, results = read_results(first)
    assert (rows, results) == read_results(second)
    assert [int(row["generation"]) for row in rows] == [0, 1]
    assert [entry["generation"] for entry in results] == [0, 1]
    initial_states = []
    for row, entry in zip(rows, results):
        games = entry["scenarios"]
        assert len(games) == int(row["games"]) == 3
        assert sum(int(row[key]) for key in ("wins", "losses", "ties")) == 3
        assert int(row["wins"]) == sum(game["player_score"] > game["cpu_score"] for game in games)
        assert int(row["shutouts"]) == sum(game["cpu_score"] == 0 for game in games)
        assert int(row["player_score"]) == sum(game["player_score"] for game in games)
        assert int(row["cpu_score"]) == sum(game["cpu_score"] for game in games)
        assert float(row["mean_score_difference"]) == pytest.approx(
            (int(row["player_score"]) - int(row["cpu_score"])) / 3
        )
        assert float(row["win_rate"]) == pytest.approx(int(row["wins"]) / 3)
        assert entry["checkpoint_sha256"] == row["checkpoint_sha256"]
        initial_states.append([
            {key: value for key, value in game.items() if key not in ("player_score", "cpu_score", "win", "shutout")}
            for game in games
        ])
    assert initial_states[0] == initial_states[1]
    provenance = json.loads((first / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["training_settings"]["seed"] == 11
    assert (provenance["benchmark_seed"], provenance["benchmark_games"]) == (25, 3)
    assert len(provenance["evaluation_commit"]) == 40
    assert (first / "requirements-freeze.txt").read_text(encoding="utf-8")
    assert json.loads((first / "complete.json").read_text(encoding="utf-8")) == {
        "generations": 2, "games_per_generation": 3, "total_games": 6,
    }
    for name in ("win-rate.svg", "score-difference.svg"):
        root = ET.parse(first / name).getroot()
        assert root.tag.endswith("svg")
        assert len(root.findall(".//{http://www.w3.org/2000/svg}circle")) == 2


def test_missing_checkpoint_and_incomplete_validation_are_rejected(training_run):
    checkpoint = training_run / "checkpoints" / "p0gen1.pt"
    checkpoint.unlink()
    with pytest.raises(ValueError, match="Missing generation checkpoints"):
        validate_run(training_run)
    (training_run / "validation.csv").write_text("generation\n0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="validation.csv"):
        validate_run(training_run)


def test_invalid_benchmark_inputs_are_rejected(training_run, tmp_path):
    with pytest.raises(ValueError, match="at least 1"):
        benchmark(training_run, tmp_path / "out", seed=25, games=0)
    with pytest.raises(ValueError, match="differ from the training seed"):
        benchmark(training_run, tmp_path / "out", seed=11 + 2**32, games=2)
    assert not (tmp_path / "out").exists()
    with pytest.raises(SystemExit):
        main(["--run-dir", str(training_run)])


def test_existing_output_directory_is_not_overwritten(training_run, tmp_path):
    output = tmp_path / "existing"
    output.mkdir()
    with pytest.raises(FileExistsError):
        benchmark(training_run, output, seed=25, games=1)
