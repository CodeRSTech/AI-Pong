import csv
import json
import xml.etree.ElementTree as ET

import pytest
import torch

from scripts.benchmark_training import benchmark, main, validate_run
from src.ga import GeneticAlgorithm
from src.fast_forward import FAST_FORWARD_POLICY
from src.ga.player import IndividualPlayer
from src.training_cli import seed_everything


@pytest.fixture
def training_run(tmp_path):
    seed_everything(11)
    torch.set_num_threads(1)
    ga = GeneticAlgorithm(
        [IndividualPlayer(), IndividualPlayer()], output_dir=tmp_path, render=False,
        seed=11, timeout=2, fps=1, speed=2.5, steps_per_frame=1, validation_games=1,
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
        assert all(game["paddle_width"] == 80 for game in games)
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
            {key: value for key, value in game.items() if key not in (
                "player_score", "cpu_score", "win", "shutout", "left_moves", "right_moves",
                "total_moves", "cpu_moves", "normal_ticks", "physical_steps",
            )}
            for game in games
        ])
    assert initial_states[0] == initial_states[1]
    provenance = json.loads((first / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["training_settings"]["seed"] == 11
    assert provenance["training_settings"]["fast_forward"] == FAST_FORWARD_POLICY
    assert provenance["evaluation_fast_forward"] == FAST_FORWARD_POLICY
    assert (provenance["benchmark_seed"], provenance["benchmark_games"]) == (25, 3)
    assert provenance["paddle_width_range_pixels"] == [80, 80]
    assert len(provenance["evaluation_commit"]) == 40
    assert (first / "requirements-freeze.txt").read_text(encoding="utf-8")
    assert json.loads((first / "complete.json").read_text(encoding="utf-8")) == {
        "generations": 2, "games_per_generation": 3, "total_games": 6,
    }
    for name in ("win-rate.svg", "score-difference.svg"):
        root = ET.parse(first / name).getroot()
        assert root.tag.endswith("svg")
        assert len(root.findall(".//{http://www.w3.org/2000/svg}circle")) == 2


def test_legacy_training_policy_warns_and_records_evaluation_policy(training_run, tmp_path):
    settings_path = training_run / "settings.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    del settings["fast_forward"]
    settings_path.write_text(json.dumps(settings), encoding="utf-8")
    output = tmp_path / "legacy"
    with pytest.warns(UserWarning, match="policies differ"):
        benchmark(training_run, output, seed=25, games=1)
    provenance = json.loads((output / "provenance.json").read_text(encoding="utf-8"))
    assert "fast_forward" not in provenance["training_settings"]
    assert provenance["evaluation_fast_forward"] == FAST_FORWARD_POLICY


@pytest.mark.parametrize(("recorded_width", "expected"), [(110, 110), ("legacy", 80)])
def test_benchmark_uses_training_width_or_legacy_default(training_run, tmp_path, recorded_width, expected):
    settings_path = training_run / "settings.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    if recorded_width == "legacy":
        del settings["variables"]["PADDLE_WIDTH"]
    else:
        settings["variables"]["PADDLE_WIDTH"] = recorded_width
    settings_path.write_text(json.dumps(settings), encoding="utf-8")
    output = tmp_path / "width"
    benchmark(training_run, output, seed=25, games=2)
    _, entries = read_results(output)
    assert all(game["paddle_width"] == expected for entry in entries for game in entry["scenarios"])
    provenance = json.loads((output / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["paddle_width_range_pixels"] == [expected, expected]


def test_benchmark_uses_recorded_difficulty(training_run, tmp_path, monkeypatch):
    from src.ga.validation import EliteValidator

    settings_path = training_run / "settings.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    settings["spawn"]["difficulty"] = 6
    settings_path.write_text(json.dumps(settings), encoding="utf-8")
    seen = []
    original = EliteValidator.evaluate

    def capture(self, elite, generation):
        seen.append(self.serve_geometry.difficulty)
        return original(self, elite, generation)

    monkeypatch.setattr(EliteValidator, "evaluate", capture)
    benchmark(training_run, tmp_path / "target", seed=25, games=1)
    assert seen == [6, 6]
    provenance = json.loads((tmp_path / "target" / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["evaluation_serve_policy"]["difficulty"] == 6


def test_legacy_spawn_policy_warns_and_uses_new_default(training_run, tmp_path):
    settings_path = training_run / "settings.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    settings["spawn"] = {"target_unsaveable_rate": 0.01}
    settings_path.write_text(json.dumps(settings), encoding="utf-8")
    output = tmp_path / "legacy-spawn"
    with pytest.warns(UserWarning, match="serve policies differ"):
        benchmark(training_run, output, seed=25, games=1)
    provenance = json.loads((output / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["evaluation_serve_policy"]["difficulty"] == 7.5
    assert provenance["training_settings"]["spawn"]["target_unsaveable_rate"] == 0.01


@pytest.mark.parametrize("recorded_width", [None, 0, 477, "80"])
def test_benchmark_rejects_invalid_recorded_paddle_width(training_run, tmp_path, recorded_width):
    settings_path = training_run / "settings.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    settings["variables"]["PADDLE_WIDTH"] = recorded_width
    settings_path.write_text(json.dumps(settings), encoding="utf-8")
    output = tmp_path / "invalid-width"
    with pytest.raises(ValueError, match="Paddle width"):
        benchmark(training_run, output, seed=25, games=1)
    assert not output.exists()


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


def make_rendered(training_run, generations):
    settings_path = training_run / "settings.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    settings["render"] = True
    settings["generations"] = generations
    settings_path.write_text(json.dumps(settings), encoding="utf-8")


@pytest.mark.parametrize("generations", [None, 2, 5])
def test_rendered_prefix_requires_opt_in_and_reports_completed_generations(training_run, tmp_path, generations):
    make_rendered(training_run, generations)
    with pytest.raises(ValueError, match="finite headless"):
        validate_run(training_run)
    output = tmp_path / "report"
    benchmark(training_run, output, seed=25, games=1, rendered_prefix=True)
    provenance = json.loads((output / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["source_mode"] == "rendered"
    assert provenance["configured_generations"] == generations
    assert provenance["validated_generations"] == 2
    assert provenance["excluded_unvalidated_generations"] == 0
    assert "unverified" in provenance["source_completion"]
    assert "--rendered-prefix" in provenance["benchmark_argv"]
    assert "Fully validated generations evaluated: 2" in (output / "summary.txt").read_text()


def test_rendered_prefix_accepts_scenarios_without_movement_telemetry(training_run):
    """Historical validation records remain valid without newly added fields."""
    make_rendered(training_run, None)
    path = training_run / "validation_scenarios.jsonl"
    entries = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for entry in entries:
        for scenario in entry["scenarios"]:
            for key in ("left_moves", "right_moves", "total_moves", "cpu_moves", "normal_ticks", "physical_steps"):
                del scenario[key]
    path.write_text("".join(json.dumps(entry) + "\n" for entry in entries), encoding="utf-8")
    validate_run(training_run, rendered_prefix=True)


def test_rendered_prefix_excludes_last_unvalidated_checkpoint(training_run, tmp_path):
    make_rendered(training_run, None)
    validation = training_run / "validation.csv"
    validation.write_text("\n".join(validation.read_text().splitlines()[:2]) + "\n")
    scenarios = training_run / "validation_scenarios.jsonl"
    scenarios.write_text(scenarios.read_text().splitlines()[0] + "\n")
    output = tmp_path / "report"
    benchmark(training_run, output, seed=25, games=1, rendered_prefix=True)
    assert len(read_results(output)[0]) == 1
    assert "Unvalidated metrics generations excluded: 1" in (output / "summary.txt").read_text()


def test_rendered_prefix_rejects_mismatched_or_empty_validation(training_run):
    make_rendered(training_run, None)
    scenarios = training_run / "validation_scenarios.jsonl"
    lines = scenarios.read_text().splitlines()
    item = json.loads(lines[0])
    item["scenarios"][0]["player_score"] += 100
    lines[0] = json.dumps(item)
    scenarios.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="does not match"):
        validate_run(training_run, rendered_prefix=True)
    validation = training_run / "validation.csv"
    validation.write_text(validation.read_text().splitlines()[0] + "\n")
    with pytest.raises(ValueError, match="no fully validated generations"):
        validate_run(training_run, rendered_prefix=True)


def test_rendered_prefix_fails_if_source_changes_during_evaluation(training_run, tmp_path, monkeypatch):
    from src.ga.validation import EliteValidator

    make_rendered(training_run, None)
    original = EliteValidator.evaluate

    def modify_source(self, elite, generation):
        result = original(self, elite, generation)
        path = training_run / "metrics.csv"
        path.write_text(path.read_text() + "\n")
        return result

    monkeypatch.setattr(EliteValidator, "evaluate", modify_source)
    output = tmp_path / "report"
    with pytest.raises(RuntimeError, match="changed during evaluation"):
        benchmark(training_run, output, seed=25, games=1, rendered_prefix=True)
    assert not (output / "complete.json").exists()
