"""Analyze movement of the last ten validated legacy-training winners."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

WINDOW = 10


def _csv_rows(path: Path, fields: set[str]) -> list[dict[str, str]]:
    """Read a CSV and reject missing or malformed columns."""
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"{path} has missing or duplicate column names.")
        missing = fields - set(reader.fieldnames)
        if missing:
            raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}.")
        rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f"{path} contains malformed CSV rows.")
    return rows


def _number(value: object, label: str, *, positive: bool = False) -> int:
    """Parse a nonnegative integer counter, rejecting booleans and fractions."""
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError(f"{label} must be a nonnegative integer.")
    try:
        result = int(value)
    except ValueError as exc:
        raise ValueError(f"{label} must be a nonnegative integer.") from exc
    if result < (1 if positive else 0):
        raise ValueError(f"{label} must be {'positive' if positive else 'nonnegative'}.")
    return result


def _movement(row: dict, label: str) -> dict[str, int]:
    """Validate paired movement and physical-step counters."""
    try:
        values = {key: _number(row[key], f"{label} {key}") for key in (
            "left_moves", "right_moves", "total_moves", "cpu_moves", "normal_ticks", "physical_steps"
        )}
    except KeyError as exc:
        raise ValueError(f"{label} is missing movement field {exc.args[0]}.") from exc
    if values["total_moves"] != values["left_moves"] + values["right_moves"]:
        raise ValueError(f"{label} has inconsistent AI movement counts.")
    if (values["normal_ticks"] < 1 or values["physical_steps"] < values["normal_ticks"]
            or values["cpu_moves"] > values["physical_steps"]
            or values["total_moves"] > values["physical_steps"]):
        raise ValueError(f"{label} has inconsistent movement or step counts.")
    return values


def analyze_movement(run_dir: Path) -> dict:
    """Return a descriptive candidate baseline from a stopped legacy run.

    Args:
        run_dir: Directory containing the original, unmodified training artifacts.

    Returns:
        Run provenance, selected winner and validation records, and median ratio.

    Raises:
        ValueError: If run records are incomplete, inconsistent, or unsuitable.
        OSError: If a required artifact cannot be read.
    """
    paths = {name: run_dir / name for name in (
        "settings.json", "metrics.csv", "individuals.csv", "validation.csv", "validation_scenarios.jsonl"
    )}
    before = {name: (path.stat().st_size, path.stat().st_mtime_ns) for name, path in paths.items()}
    settings = json.loads(paths["settings.json"].read_text(encoding="utf-8"))
    if not isinstance(settings, dict) or not isinstance(settings.get("fitness"), dict):
        raise ValueError("Run settings must identify the fitness variant.")
    if settings["fitness"].get("variant") != "legacy":
        raise ValueError("Movement baseline requires a legacy-fitness run.")
    if settings.get("verbose_logging") is not True:
        raise ValueError("Movement baseline requires verbose individual telemetry.")
    population = _number(settings.get("population_size"), "population_size", positive=True)
    validation = settings.get("validation")
    if not isinstance(validation, dict):
        raise ValueError("Run settings must describe validation.")
    games = _number(validation.get("games"), "validation games", positive=True)
    policy_version = validation.get("policy_version")
    if policy_version is not None and (type(policy_version) is not int or policy_version != 1):
        raise ValueError("Unsupported validation policy version.")
    pooled = policy_version == 1
    fitness_column = "selection_fitness" if pooled else "fitness"

    metrics = _csv_rows(paths["metrics.csv"], {"generation", "best_fitness", "player_score", "cpu_score"})
    summaries = _csv_rows(paths["validation.csv"], {"generation", "games", "wins", "losses", "ties", "shutouts"})
    individuals = _csv_rows(paths["individuals.csv"], {
        "generation", "rank", "uid", "player_score", "cpu_score", "fitness", "fitness_variant",
        "left_moves", "right_moves", "total_moves", "cpu_moves", "normal_ticks", "physical_steps",
    } | {fitness_column})
    with paths["validation_scenarios.jsonl"].open(encoding="utf-8") as file:
        scenarios = [json.loads(line) for line in file]

    completed = [_number(row["generation"], "validation generation") for row in summaries]
    if completed != list(range(len(completed))) or len(completed) < WINDOW:
        raise ValueError(f"Run must contain at least {WINDOW} contiguous fully validated generations.")
    evaluated = [_number(row["generation"], "metrics generation") for row in metrics]
    if evaluated not in (completed, completed + [len(completed)]):
        raise ValueError("Metrics must match the validated prefix, with at most one unfinished generation.")
    configured = settings.get("generations")
    if configured is not None and (type(configured) is not int or configured < len(evaluated)):
        raise ValueError("Run exceeds its configured generation limit.")
    if len(scenarios) != len(completed):
        raise ValueError("Validation scenarios must match the completed validation generations.")
    if any(not isinstance(suite, dict) or suite.get("generation") != generation
           or not isinstance(suite.get("scenarios"), list) or len(suite["scenarios"]) != games
           for generation, suite in enumerate(scenarios)):
        raise ValueError("Validation scenario records must form a complete contiguous prefix.")

    by_generation: dict[int, list[dict[str, str]]] = {}
    for row in individuals:
        generation = _number(row["generation"], "individual generation")
        if generation not in evaluated:
            raise ValueError("Individuals contain a generation missing from metrics.")
        by_generation.setdefault(generation, []).append(row)

    winners = []
    for generation in completed[-WINDOW:]:
        label = f"generation {generation}"
        rows = by_generation.get(generation, [])
        ranks = [_number(row["rank"], f"{label} rank") for row in rows]
        uids = [row["uid"] for row in rows]
        if len(rows) != population or sorted(ranks) != list(range(population)) or not all(uids) \
                or len(set(uids)) != population:
            raise ValueError(f"{label} must contain one uniquely identified individual per rank.")
        ranked_rows = sorted(rows, key=lambda row: int(row["rank"]))
        if any(row["fitness_variant"] != "legacy" for row in ranked_rows):
            raise ValueError(f"{label} contains an individual that does not use legacy fitness.")
        try:
            ranked_fitnesses = [float(row[fitness_column]) for row in ranked_rows]
        except ValueError as exc:
            raise ValueError(f"{label} has invalid fitness.") from exc
        if (not all(math.isfinite(value) for value in ranked_fitnesses)
                or any(first < second for first, second in zip(ranked_fitnesses, ranked_fitnesses[1:]))):
            raise ValueError(f"{label} has invalid fitness or rank ordering.")
        winner = ranked_rows[0]
        movement = _movement(winner, f"{label} winner")
        if movement["cpu_moves"] == 0:
            raise ValueError(f"{label} winner has zero CPU moves; its ratio is undefined.")
        ai_score = _number(winner["player_score"], f"{label} player score")
        cpu_score = _number(winner["cpu_score"], f"{label} CPU score")
        try:
            metric_fitness = float(metrics[generation]["best_fitness"])
        except ValueError as exc:
            raise ValueError(f"{label} has invalid fitness.") from exc
        if (ranked_fitnesses[0] != metric_fitness
                or ai_score != _number(metrics[generation]["player_score"], f"{label} metrics player score")
                or cpu_score != _number(metrics[generation]["cpu_score"], f"{label} metrics CPU score")):
            raise ValueError(f"{label} winner does not match generation metrics.")

        suite = scenarios[generation]
        results = []
        for index, scenario in enumerate(suite["scenarios"]):
            scenario_label = f"{label} validation scenario {index + 1}"
            if not isinstance(scenario, dict):
                raise ValueError(f"{scenario_label} must be an object.")
            try:
                player_score = _number(scenario["player_score"], f"{scenario_label} player score")
                opponent_score = _number(scenario["cpu_score"], f"{scenario_label} CPU score")
            except KeyError as exc:
                raise ValueError(f"{scenario_label} is missing score {exc.args[0]}.") from exc
            results.append({
                "player_score": player_score, "cpu_score": opponent_score,
                **_movement(scenario, scenario_label),
            })
        summary = summaries[generation]
        actual = {
            "games": len(results), "wins": sum(s["player_score"] > s["cpu_score"] for s in results),
            "losses": sum(s["player_score"] < s["cpu_score"] for s in results),
            "ties": sum(s["player_score"] == s["cpu_score"] for s in results),
            "shutouts": sum(s["cpu_score"] == 0 for s in results),
        }
        if any(_number(summary[key], f"{label} validation {key}") != value for key, value in actual.items()):
            raise ValueError(f"{label} validation summary does not match its scenarios.")
        winners.append({
            "generation": generation, "uid": winner["uid"], "player_score": ai_score,
            "cpu_score": cpu_score, **movement,
            "ai_to_cpu_moves": movement["total_moves"] / movement["cpu_moves"],
            "validation": actual, "validation_scenarios": results,
        })

    after = {name: (path.stat().st_size, path.stat().st_mtime_ns) for name, path in paths.items()}
    if before != after:
        raise RuntimeError("Run artifacts changed during analysis; stop training and retry.")
    return {
        "source_run": str(run_dir.resolve()),
        "fitness_variant": "legacy",
        "settings": settings,
        "fully_validated_generations": len(completed),
        "excluded_unvalidated_generations": len(evaluated) - len(completed),
        "median_ai_to_cpu_moves": median(winner["ai_to_cpu_moves"] for winner in winners),
        "winners": winners,
    }


def main(argv: list[str] | None = None) -> int:
    """Print a candidate baseline as JSON after explicit stopped-run confirmation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="legacy run directory")
    parser.add_argument(
        "--stopped-run", action="store_true", required=True,
        help="confirm training has stopped; this command does not lock the run",
    )
    args = parser.parse_args(argv)
    print(json.dumps(analyze_movement(args.run_dir), indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
