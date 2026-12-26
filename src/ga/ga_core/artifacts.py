"""Persist settings, summaries, validation outcomes, and checkpoints."""

import csv
import json
from pathlib import Path
from statistics import mean, median

from src.ga.player import IndividualPlayer
from src.ga.validation_state import ValidationResult
from .configuration import RunConfiguration
from .gameplay import MovementCalibration


class RunArtifacts:
    """Write artifacts belonging to a single training run."""

    def __init__(self, run_dir: Path) -> None:
        """Associate the writer with the run's output directory."""
        self.run_dir = run_dir

    def write_settings(self, configuration: RunConfiguration) -> None:
        """Write the reproducibility settings for a new run."""
        (self.run_dir / "settings.json").write_text(
            json.dumps(configuration.as_dict(), indent=2) + "\n", encoding="utf-8"
        )

    def append_calibration(self, calibration: MovementCalibration) -> None:
        """Append one generation's movement calibration."""
        with (self.run_dir / "fitness_calibration.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(calibration.as_dict()) + "\n")

    def append_pool_validation(self, generation: int, candidates: list[dict]) -> None:
        """Persist the complete pool's raw results and selection contributions."""
        with (self.run_dir / "validation_pool.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps({"generation": generation, "candidates": candidates}, allow_nan=False) + "\n")

    def append_validation(self, result: ValidationResult) -> None:
        """Append validation summary and scenario artifacts."""
        fields = (
            "generation", "games", "wins", "losses", "ties", "win_rate",
            "shutouts", "shutout_rate", "win_rate_target",
            "shutout_rate_target", "reached",
        )
        path = self.run_dir / "validation.csv"
        write_header = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as validation_file:
            writer = csv.DictWriter(validation_file, fieldnames=fields)
            if write_header:
                writer.writeheader()
            values = result.as_dict()
            writer.writerow({field: values[field] for field in fields})

        scenario_path = self.run_dir / "validation_scenarios.jsonl"
        with scenario_path.open("a", encoding="utf-8") as scenario_file:
            scenario_file.write(json.dumps({
                "generation": result.generation,
                "scenarios": [scenario.as_dict() for scenario in result.scenarios],
            }) + "\n")

    def append_metrics(
        self, population: list[IndividualPlayer], generation: int, metric_fields: tuple[str, ...],
    ) -> None:
        """Append summary metrics for the ranked generation."""
        best = population[0]
        values = {
            "generation": generation,
            "best_fitness": best.scores.fitness,
            "mean_fitness": mean(player.scores.fitness for player in population),
            "median_fitness": median(player.scores.fitness for player in population),
            "player_score": best.scores.player,
            "cpu_score": best.scores.cpu,
            "player_hits": best.scores.player_hits,
            "cpu_hits": best.scores.cpu_hits,
        }
        self.run_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = self.run_dir / "metrics.csv"
        write_header = not metrics_path.exists()
        with metrics_path.open("a", newline="", encoding="utf-8") as metrics_file:
            writer = csv.DictWriter(metrics_file, fieldnames=metric_fields)
            if write_header:
                writer.writeheader()
            writer.writerow(values)

    def save_generation_samples(
        self, population: list[IndividualPlayer], generation: int, top_n: int,
    ) -> None:
        """Save the generation's top checkpoints and its current elite."""
        if not population:
            raise RuntimeError("Cannot save checkpoints for an empty population.")
        if top_n < 0:
            raise ValueError("top_n cannot be negative.")
        checkpoint_dir = self.run_dir / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        for rank, player in enumerate(population[:top_n]):
            player.neural_net.save_weights(checkpoint_dir / f"p{rank}gen{generation}.pt")
        population[0].neural_net.save_weights(self.run_dir / "elite_model.pt")
