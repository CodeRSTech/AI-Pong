import csv
import json

import pytest

from scripts.analyze_movement import analyze_movement, main


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def legacy_run(tmp_path):
    settings = {
        "fitness": {"variant": "legacy", "version": 1}, "verbose_logging": True,
        "population_size": 2, "generations": 13, "validation": {"games": 1},
        "timeout_seconds": 3, "fps": 144, "speed": 2.5, "steps_per_frame": 15,
    }
    (tmp_path / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
    metrics, individuals, summaries, scenarios = [], [], [], []
    for generation in range(12):
        metrics.append({
            "generation": generation, "best_fitness": 100 + generation,
            "player_score": 2, "cpu_score": 3,
        })
        for rank in range(2):
            individuals.append({
                "generation": generation, "rank": rank, "uid": f"{generation}-{rank}",
                "player_score": 2, "cpu_score": 3, "fitness": 100 + generation - rank,
                "fitness_variant": "legacy", "left_moves": generation + 1, "right_moves": 0,
                "total_moves": generation + 1, "cpu_moves": 10, "normal_ticks": 20, "physical_steps": 20,
            })
        summaries.append({
            "generation": generation, "games": 1, "wins": 0, "losses": 1, "ties": 0, "shutouts": 0,
        })
        scenarios.append({
            "generation": generation, "scenarios": [{
                "player_score": 1, "cpu_score": 3, "left_moves": 0, "right_moves": 2,
                "total_moves": 2, "cpu_moves": 5, "normal_ticks": 10, "physical_steps": 12,
            }],
        })
    metrics.append({"generation": 12, "best_fitness": 1, "player_score": 0, "cpu_score": 1})
    for name, rows in (("metrics.csv", metrics), ("individuals.csv", individuals), ("validation.csv", summaries)):
        write_csv(tmp_path / name, rows)
    (tmp_path / "validation_scenarios.jsonl").write_text(
        "".join(json.dumps(item) + "\n" for item in scenarios), encoding="utf-8"
    )
    return tmp_path


def change_csv(path, change):
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    change(rows)
    write_csv(path, rows)


def test_last_ten_winners_and_validation_are_reported_without_modifying_run(legacy_run, capsys):
    before = {path.name: path.read_bytes() for path in legacy_run.iterdir()}
    assert main(["--run-dir", str(legacy_run), "--stopped-run"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["source_run"] == str(legacy_run.resolve())
    assert result["fully_validated_generations"] == 12
    assert result["excluded_unvalidated_generations"] == 1
    assert [row["generation"] for row in result["winners"]] == list(range(2, 12))
    assert result["median_ai_to_cpu_moves"] == pytest.approx(0.75)
    assert result["winners"][0]["uid"] == "2-0"
    assert result["winners"][0]["validation"]["losses"] == 1
    assert result["winners"][0]["validation_scenarios"][0]["cpu_moves"] == 5
    assert before == {path.name: path.read_bytes() for path in legacy_run.iterdir()}


def test_pooled_run_uses_selection_fitness_for_ranking_and_metrics(legacy_run):
    settings_path = legacy_run / "settings.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    settings["validation"]["policy_version"] = 1
    settings_path.write_text(json.dumps(settings), encoding="utf-8")

    def update(rows):
        for row in rows:
            row["selection_fitness"] = row["fitness"]
            if row["rank"] == "0":
                row["fitness"] = float(row["fitness"]) - 2

    change_csv(legacy_run / "individuals.csv", update)
    assert len(analyze_movement(legacy_run)["winners"]) == 10


def test_requires_stopped_run_confirmation(legacy_run):
    with pytest.raises(SystemExit):
        main(["--run-dir", str(legacy_run)])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda rows: rows[4].update(cpu_moves="0"), "zero CPU moves"),
        (lambda rows: rows[4].update(total_moves="19"), "inconsistent AI movement"),
        (lambda rows: rows[5].update(rank="0"), "one uniquely identified individual per rank"),
        (lambda rows: rows[4].update(uid=""), "one uniquely identified individual per rank"),
        (lambda rows: rows[4].update(fitness="NaN"), "invalid fitness or rank ordering"),
        (lambda rows: rows[5].update(fitness="10000"), "invalid fitness or rank ordering"),
        (lambda rows: rows[5].update(fitness_variant="score-priority"), "does not use legacy fitness"),
        (lambda rows: rows[4].update(player_score="4"), "does not match generation metrics"),
    ],
)
def test_rejects_bad_winner_or_population(legacy_run, change, message):
    change_csv(legacy_run / "individuals.csv", change)
    with pytest.raises(ValueError, match=message):
        analyze_movement(legacy_run)


def test_rejects_missing_telemetry(legacy_run):
    path = legacy_run / "individuals.csv"
    change_csv(path, lambda rows: [row.pop("cpu_moves") for row in rows])
    with pytest.raises(ValueError, match="missing columns: cpu_moves"):
        analyze_movement(legacy_run)


def test_rejects_insufficient_generations(legacy_run):
    path = legacy_run / "validation.csv"
    change_csv(path, lambda rows: rows.__delitem__(slice(9, None)))
    with pytest.raises(ValueError, match="at least 10"):
        analyze_movement(legacy_run)


def test_rejects_validation_mismatch(legacy_run):
    path = legacy_run / "validation.csv"
    change_csv(path, lambda rows: rows[2].update(wins="1"))
    with pytest.raises(ValueError, match="validation summary does not match"):
        analyze_movement(legacy_run)


@pytest.mark.parametrize("fitness,verbose", [("score-priority", True), ("legacy", False)])
def test_rejects_wrong_fitness_or_disabled_verbose_logging(legacy_run, fitness, verbose):
    path = legacy_run / "settings.json"
    settings = json.loads(path.read_text(encoding="utf-8"))
    settings["fitness"]["variant"] = fitness
    settings["verbose_logging"] = verbose
    path.write_text(json.dumps(settings), encoding="utf-8")
    with pytest.raises(ValueError, match="legacy|verbose"):
        analyze_movement(legacy_run)
