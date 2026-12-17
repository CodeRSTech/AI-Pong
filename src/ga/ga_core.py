"""
Genetic algorithm core: selection, crossover, mutation, and run artifacts.
"""

import csv
import json
import math
import random
import sys
import uuid
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime
from itertools import count
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np
import torch

from src.ga.player import FITNESS_VARIANTS, IndividualPlayer
from src.ga.validation import EliteValidator
from src.components.serves import spawn_bounds
from src.fast_forward import FAST_FORWARD_POLICY
from src.utils import logger
from src.utils.functions import two_point_crossover
from src.variables import VARIABLES


class GeneticAlgorithm:
    """Manage one population and persist its training run."""

    elite_factor = 0.1
    crossover_rate = 0.4
    movement_calibration_generations = 5
    metric_fields = (
        "generation", "best_fitness", "mean_fitness", "median_fitness",
        "player_score", "cpu_score", "player_hits", "cpu_hits",
    )
    individual_fields = (
        "generation", "rank", "uid", "origin", "source_uid", "parent_1_uid", "parent_2_uid",
        "crossover_cut_start", "crossover_cut_end", "age", "player_score", "cpu_score",
        "score_gap", "score_ratio", "player_hits", "cpu_hits", "hits_ratio", "hit_streak",
        "winning_streak", "left_moves", "right_moves", "total_moves", "moves_ratio",
        "normal_ticks", "physical_steps", "serves_total", "serves_unsaveable_ai",
        "serves_unsaveable_cpu", "cpu_moves", "fitness_variant", "gap_score", "cpu_preference", "tie_budget",
        "hits_score", "hits_streak_score", "move_bonus", "movement_baseline_rate",
        "movement_expected_moves", "winning_streak_score", "pre_multiplier_sum",
        "score_ratio_multiplier", "victory_bonus_multiplier", "move_bonus_share",
        "had_negative_pre_multiplier", "fitness",
    )

    def __init__(
        self,
        population: list[IndividualPlayer],
        *,
        output_dir: str | Path = "runs",
        render: bool = True,
        seed: int | None = None,
        timeout: float = VARIABLES["TIME_OUT"],
        fps: float = VARIABLES["FPS"],
        speed: float = VARIABLES["SPEED"],
        steps_per_frame: int = VARIABLES["STEPS_PER_FRAME"],
        validation_games: int = 2,
        sound_enabled: bool = True,
        verbose_logging: bool = True,
        difficulty: float | None = None,
        fitness_variant: str = "score-priority",
    ):
        if len(population) < 2:
            raise ValueError("The genetic algorithm requires at least two individuals.")
        if fitness_variant not in FITNESS_VARIANTS:
            raise ValueError(f"Unknown fitness variant {fitness_variant!r}; choose from {FITNESS_VARIANTS}.")
        if (
            not math.isfinite(fps)
            or not math.isfinite(speed)
            or fps <= 0
            or speed <= 0
            or not math.isfinite(fps * speed)
            or steps_per_frame < 1
            or not math.isfinite(fps * speed * steps_per_frame)
        ):
            raise ValueError("fps, speed, and steps_per_frame must be positive.")
        if not math.isfinite(timeout) or (timeout <= 0 and timeout != -1):
            raise ValueError("timeout must be positive, or -1 for an unbounded game.")
        if not render and timeout == -1:
            raise ValueError("Headless training requires a finite positive timeout.")

        self.population = population
        self.population_size = len(population)
        self.render = render
        self.sound_enabled = render and sound_enabled
        self.verbose_logging = verbose_logging
        self.fitness_variant = fitness_variant
        self.seed = seed
        self.timeout = timeout
        self.fps = fps
        self.speed = speed
        self.steps_per_frame = steps_per_frame
        self.paddle_width = VARIABLES["PADDLE_WIDTH"]
        self.validator = EliteValidator(
            seed=seed if seed is not None else random.randrange(2**32),
            games=validation_games,
            fps=fps,
            speed=speed,
            steps_per_frame=steps_per_frame,
            paddle_width=self.paddle_width,
            difficulty=difficulty,
        )
        self.validation_reached = False
        self.validation_status = None
        self.validation_achievement = None
        self._rendered_game = None
        self._rendered_phase = None
        self._rendered_generation_limit = None
        self._fitness_cursor = 0
        self._offsprings = []
        self._validation_run = None
        self._gameplay_snapshot = {}
        self._movement_samples = []
        self._movement_calibration = None
        self._audit = None
        self._mating_children = []
        self._gameplay_started = None
        timestamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S.%f")
        self.run_dir = Path(output_dir) / timestamp
        self.generation = 0

    def start(self, runs: int | None = None) -> None:
        """Run generations until interrupted or the optional limit is reached."""
        if runs is not None and runs < 1:
            raise ValueError("runs must be at least 1.")
        self.run_dir.mkdir(parents=True, exist_ok=False)
        configuration = {
            "created_at": datetime.now().astimezone().isoformat(),
            "seed": self.seed,
            "population_size": self.population_size,
            "generations": runs,
            "render": self.render,
            "timeout_seconds": self.timeout,
            "fps": self.fps,
            "speed": self.speed,
            "steps_per_frame": self.steps_per_frame,
            "fast_forward": FAST_FORWARD_POLICY,
            "output_directory": str(self.run_dir),
            "elite_factor": self.elite_factor,
            "crossover_rate": self.crossover_rate,
            "mutation_scale": 0.2,
            "mutation_probability": 0.1,
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__,
            "torch_version": str(torch.__version__),
            "torch_device": "cuda" if torch.cuda.is_available() else "cpu",
            "torch_threads": torch.get_num_threads(),
            "sound_enabled": self.sound_enabled,
            "verbose_logging": self.verbose_logging,
            "fitness": {
                "variant": self.fitness_variant,
                "version": 1 if self.fitness_variant == "legacy" else 2,
                **({
                    "movement_calibration_generations": self.movement_calibration_generations,
                    "movement_baseline": "cpu_moves_per_physical_step",
                } if self.fitness_variant == "score-priority" else {}),
            },
            "spawn": {
                "difficulty": self.validator.serve_geometry.difficulty,
                "serve_forgiveness": 1.0 - self.validator.serve_geometry.difficulty / 10.0,
                "geometry": asdict(self.validator.serve_geometry),
                "up": asdict(spawn_bounds(self.validator.serve_geometry, -1)),
                "down": asdict(spawn_bounds(self.validator.serve_geometry, 1)),
            },
            "variables": {
                **VARIABLES, "PADDLE_WIDTH": self.paddle_width,
                "DIFFICULTY": self.validator.serve_geometry.difficulty,
            },
            "validation": {
                "seed": self.validator.seed,
                "games": self.validator.games,
                "duration_range_seconds": self.validator.duration_range,
                "paddle_width_range_pixels": [self.paddle_width, self.paddle_width],
                "win_rate_target": self.validator.win_rate_target,
                "shutout_rate_target": self.validator.shutout_rate_target,
            },
        }
        (self.run_dir / "settings.json").write_text(
            json.dumps(configuration, indent=2) + "\n", encoding="utf-8"
        )
        for direction in ("up", "down"):
            effective = configuration["spawn"][direction]["effective_serve_forgiveness"]
            if effective < configuration["spawn"]["serve_forgiveness"] - 1e-12:
                logger.warning(
                    "{}-going serve forgiveness is clamped to {:.2%} by the court geometry.",
                    direction.capitalize(), effective,
                )
        logger.info(
            "Starting GA for {} generations.",
            runs if runs is not None else "unlimited",
        )
        if self.render:
            self._rendered_generation_limit = runs
            self._begin_rendered_generation(0)
            self._rendered_game.start()
            return

        generations = range(runs) if runs is not None else count()
        for generation in generations:
            self.generation = generation
            logger.info("Generation: {}, Population: {}", generation, self.population_size)
            self.selection()
            offsprings = self.crossover()
            self.mutate_and_append_to_population(offsprings)

    def selection(self) -> None:
        """Run one epoch, calculate fitness, and prepare the next population."""
        self.epoch()
        logger.info("Performing selection...")
        self.calculate_fitness()
        self.cull_population()
        self.repopulate()

    def epoch(self) -> None:
        """Play one generation, with or without an Arcade window."""
        self._gameplay_started = perf_counter()
        for player in self.population:
            player.reset_scores()

        random.shuffle(self.population)
        from src.game import Game

        game = Game(
            self.population,
            width=self.validator.width,
            height=self.validator.height,
            timeout=self.timeout,
            fps=self.fps,
            speed=self.speed,
            steps_per_frame=self.steps_per_frame,
            paddle_width=self.paddle_width,
            difficulty=self.validator.serve_geometry.difficulty,
            validation_status=self.validation_status,
            sound_enabled=self.sound_enabled,
        )
        if self.render:
            self.population = game.start()
        else:
            step_delta = 1.0 / (self.fps * self.speed * self.steps_per_frame)

            def report_progress(steps: int, total: int, elapsed: float) -> None:
                simulated_seconds = min(steps * step_delta, self.timeout)
                rate = steps / elapsed if elapsed else 0
                logger.info(
                    "Generation {} simulation: {:.0%} ({:.3f}/{:.3f}s, {:.0f} ticks/s)",
                    self.generation,
                    min(steps / total, 1.0),
                    simulated_seconds,
                    self.timeout,
                    rate,
                )

            self.population = game.run_headless(step_delta, report_progress)

        self._capture_gameplay(game)
        for player in self.population:
            player.age += 1

    def _begin_rendered_generation(self, generation: int) -> None:
        """Start gameplay inside the window already owned by the rendered run."""
        self.generation = generation
        self._gameplay_started = perf_counter()
        logger.info("Generation: {}, Population: {}", generation, self.population_size)
        for player in self.population:
            player.reset_scores()
        random.shuffle(self.population)

        if self._rendered_game is None:
            from src.game import Game

            self._rendered_game = Game(
                self.population,
                width=self.validator.width,
                height=self.validator.height,
                timeout=self.timeout,
                fps=self.fps,
                speed=self.speed,
                steps_per_frame=self.steps_per_frame,
                paddle_width=self.paddle_width,
                difficulty=self.validator.serve_geometry.difficulty,
                validation_status=self.validation_status,
                sound_enabled=self.sound_enabled,
                generation=generation,
                training_phase="Generation gameplay",
            )
            self._rendered_game.training_update_callback = self._update_rendered_training
            self._rendered_game.training_close_callback = self._cancel_rendered_training
        else:
            # Replacing only the simulation keeps Arcade's window, event loop, and audio owner alive.
            self._rendered_game.configure_epoch(
                self.population,
                timeout=self.timeout,
                paddle_width=self.paddle_width,
                phase="Generation gameplay",
                generation=generation,
            )
            self._rendered_game.validation_status = self.validation_status
        self._rendered_phase = "gameplay"

    def _update_rendered_training(self, delta_time: float) -> None:
        """Advance one bounded lifecycle unit from Arcade's main-thread update callback."""
        game = self._rendered_game
        if game is None or self._rendered_phase in (None, "stopped", "complete"):
            return

        # Development proceeds gameplay -> fitness/checkpoints -> elite validation ->
        # selection/reproduction -> next generation; validation yields after each bounded batch.
        if self._rendered_phase == "gameplay":
            step_delta = 1.0 / (self.fps * self.speed * self.steps_per_frame)
            game.run_steps(self.steps_per_frame, step_delta)
            self._set_display_scores(game)
            if game.is_finished:
                self._capture_gameplay(game)
                for player in self.population:
                    player.age += 1
                self._fitness_cursor = 0
                self._rendered_phase = "fitness"
                game.training_phase = "Fitness and checkpoints"
            return

        if self._rendered_phase == "fitness":
            end = min(self._fitness_cursor + 16, len(self.population))
            for player in self.population[self._fitness_cursor:end]:
                player.calculate_fitness(self.fitness_variant)
            self._fitness_cursor = end
            if self._fitness_cursor == len(self.population):
                self._finish_fitness_calculation()
                self._validation_run = self.validator.start(
                    self.population[0], self.generation, game=game
                )
                self._rendered_phase = "validation"
                game.training_phase = "Elite validation"
                game.validation_scenario = 1
                game.validation_count = self.validator.games
                game.validation_record = (0, 0, 0)
                self._set_display_scores(game)
            return

        if self._rendered_phase == "validation":
            step_delta = 1.0 / (self.fps * self.speed * self.steps_per_frame)
            self._validation_run.advance(self.steps_per_frame, step_delta)
            self._set_display_scores(game)
            game.validation_scenario = min(
                self._validation_run.scenario_index + 1, self.validator.games
            )
            game.validation_record = self._validation_record_so_far()
            if self._validation_run.is_complete:
                result = self._validation_run.result
                self._validation_run = None
                self._record_validation(result)
                self._rendered_phase = "selection"
                game.training_phase = "Selection"
                game.validation_scenario = 0
                game.validation_count = 0
            return

        if self._rendered_phase == "selection":
            self.cull_population()
            self.repopulate()
            self._rendered_phase = "crossover"
            game.training_phase = "Crossover"
            return

        if self._rendered_phase == "crossover":
            self._offsprings = self.crossover()
            self._rendered_phase = "mutation"
            game.training_phase = "Mutation"
            return

        if self._rendered_phase == "mutation":
            self.mutate_and_append_to_population(self._offsprings)
            if (
                self._rendered_generation_limit is not None
                and self.generation + 1 >= self._rendered_generation_limit
            ):
                self._rendered_phase = "complete"
                game.training_phase = "Training complete"
                return
            self._begin_rendered_generation(self.generation + 1)

    def _set_display_scores(self, game) -> None:
        display_player = game.get_display_player()
        if display_player is not None:
            game.training_scores = {
                "Player": display_player.scores.get("Player", 0),
                "CPU": display_player.scores.get("CPU", 0),
            }

    def _validation_record_so_far(self) -> tuple[int, int, int]:
        results = self._validation_run.results
        wins = sum(result["win"] for result in results)
        losses = sum(result["player_score"] < result["cpu_score"] for result in results)
        ties = len(results) - wins - losses
        return wins, losses, ties

    def _cancel_rendered_training(self) -> None:
        """Closing the sole window cancels validation and prevents future generations."""
        if self._validation_run is not None:
            self._validation_run.close()
            self._validation_run = None
        self._rendered_phase = "stopped"

    def calculate_fitness(self) -> None:
        """Calculate, rank, record, and checkpoint the current generation."""
        logger.info("Calculating fitness...")
        for player in self.population:
            player.calculate_fitness(self.fitness_variant)

        self._finish_fitness_calculation()
        logger.info("Evaluating generation {} elite on fresh scenarios.", self.generation)
        result = self.validator.evaluate(self.population[0], self.generation)
        self._record_validation(result)

    def _finish_fitness_calculation(self) -> None:
        """Rank and persist an evaluated population before its elite validation."""
        self.population.sort(key=lambda player: player.scores["fitness"], reverse=True)
        if not self.population:
            raise RuntimeError("Cannot calculate fitness for an empty population.")

        self._append_metrics(self.generation)
        self.save_generation_samples()
        if self._movement_calibration is not None:
            with (self.run_dir / "fitness_calibration.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps(self._movement_calibration) + "\n")
        if self.verbose_logging:
            self._begin_telemetry()

    def _capture_gameplay(self, game) -> None:
        """Snapshot training before validation reuses the rendered game."""
        self._gameplay_snapshot = {
            "wall_time_seconds": perf_counter() - self._gameplay_started if self._gameplay_started else None,
            "simulated_time_seconds": getattr(game, "time_running", None),
            "normal_ticks": getattr(game, "normal_ticks", None),
            "zones": {
                id(zone.ai_player): {
                    field: getattr(zone, field)
                    for field in ("physical_steps", "cpu_moves", "serves_total", "serves_unsaveable_ai",
                                  "serves_unsaveable_cpu")
                }
                for zone in getattr(game, "zones", [])
                if hasattr(zone, "ai_player") and hasattr(zone, "physical_steps")
            },
        }
        zones = self._gameplay_snapshot["zones"]
        if not zones or self.fitness_variant != "score-priority":
            return
        if len(self._movement_samples) < self.movement_calibration_generations:
            self._movement_samples.append({
                "cpu_moves": sum(zone["cpu_moves"] for zone in zones.values()),
                "physical_steps": sum(zone["physical_steps"] for zone in zones.values()),
                "zones": len(zones),
            })
        total_moves = sum(sample["cpu_moves"] for sample in self._movement_samples)
        total_steps = sum(sample["physical_steps"] for sample in self._movement_samples)
        total_zones = sum(sample["zones"] for sample in self._movement_samples)
        rate = total_moves / total_steps if total_steps else 0.0
        self._movement_calibration = {
            "generation": self.generation,
            "fitness_version": 2,
            "sampled_generations": len(self._movement_samples),
            "sampled_zones": total_zones,
            "cpu_moves": total_moves,
            "physical_steps": total_steps,
            "mean_cpu_moves_per_zone": total_moves / total_zones,
            "cpu_moves_per_physical_step": rate,
            "frozen": len(self._movement_samples) == self.movement_calibration_generations,
        }
        if rate == 0:
            logger.warning("CPU movement calibration is zero; movement receives no fitness bonus.")
        for player in self.population:
            zone = zones.get(id(player))
            if zone is None:
                raise RuntimeError("Missing gameplay movement data for a population member.")
            player.movement_baseline_rate = rate
            player.movement_physical_steps = zone["physical_steps"]

    def _begin_telemetry(self) -> None:
        snapshot = self._gameplay_snapshot
        rows = []
        for rank, player in enumerate(self.population):
            scores = player.scores
            fit = player.fit_scores
            cuts = player.crossover_cut_points
            row = {
                "generation": self.generation, "rank": rank, "uid": str(player.uid),
                "origin": player.origin, "source_uid": player.source_uid,
                "parent_1_uid": player.parent_1_uid, "parent_2_uid": player.parent_2_uid,
                "crossover_cut_start": cuts[0] if cuts else None,
                "crossover_cut_end": cuts[1] if cuts else None, "age": player.age,
                "player_score": scores["Player"], "cpu_score": scores["CPU"],
                "score_gap": scores["Player"] - scores["CPU"], "score_ratio": fit["Score Ratio"],
                "player_hits": scores["Player Hits"], "cpu_hits": scores["CPU Hits"],
                "hits_ratio": scores["Player Hits"] / (scores["CPU Hits"] + 1),
                "hit_streak": scores["Hit Streak"], "winning_streak": scores["Winning Streak"],
                "left_moves": scores["Left Moves"], "right_moves": scores["Right Moves"],
                "total_moves": fit["Total Moves"], "moves_ratio": fit["Move Ratio"],
                "normal_ticks": snapshot.get("normal_ticks"),
                "fitness_variant": self.fitness_variant,
                **snapshot.get("zones", {}).get(id(player), {}),
                **player.fitness_decomposition,
            }
            rows.append(row)
        path = self.run_dir / "individuals.csv"
        with path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=self.individual_fields)
            if file.tell() == 0:
                writer.writeheader()
            writer.writerows(rows)
        fitnesses = [row["fitness"] for row in rows]
        physical = [row["physical_steps"] for row in rows if "physical_steps" in row]
        self._audit = {
            "generation": self.generation, "render": self.render,
            "fitness_variant": self.fitness_variant,
            "wall_time_seconds": snapshot.get("wall_time_seconds"),
            "simulated_time_seconds": snapshot.get("simulated_time_seconds"),
            "configured_timeout_seconds": self.timeout, "normal_ticks": snapshot.get("normal_ticks"),
            "mean_physical_steps_per_zone": mean(physical) if physical else None,
            "population_size": len(rows), "best_fitness": max(fitnesses),
            "mean_fitness": mean(fitnesses), "median_fitness": median(fitnesses),
            "min_fitness": min(fitnesses),
            "mean_move_bonus": mean(row["move_bonus"] for row in rows),
            "negative_pre_multiplier_count": (
                sum(row["had_negative_pre_multiplier"] for row in rows)
                if self.fitness_variant == "legacy" else None
            ),
            "mean_move_bonus_share": (
                mean(row["move_bonus_share"] for row in rows)
                if self.fitness_variant == "legacy" else None
            ),
            "mean_moves_ratio": mean(row["moves_ratio"] for row in rows),
            "elite_copies_added": [], "probabilistic_survivors": [],
            "post_repopulate_fresh_uids": [], "dropped_before_next_gen_uids": [],
            "matings": [], "mutation_scale": 0.2, "mutation_probability": 0.1,
        }
        self._mating_children = []

    def _record_validation(self, result: dict) -> None:
        """Persist shared suite results and latch the success indicator for the window."""
        just_reached = result["reached"] and not self.validation_reached
        self.validation_reached = self.validation_reached or result["reached"]
        if just_reached:
            self.validation_achievement = {
                "generation": self.generation,
                "win_rate": result["win_rate"],
                "shutout_rate": result["shutout_rate"],
            }
        self.validation_status = {
            "reached": self.validation_reached,
            **(self.validation_achievement or {
                "generation": self.generation,
                "win_rate": result["win_rate"],
                "shutout_rate": result["shutout_rate"],
            }),
        }
        if self._rendered_game is not None:
            self._rendered_game.validation_status = self.validation_status
        result["reached"] = self.validation_reached
        self._append_validation(result)
        logger.info(
            "Elite validation: wins {:.0%} ({}/{}), CPU shutouts {:.0%} ({}/{}).",
            result["win_rate"],
            result["wins"],
            result["games"],
            result["shutout_rate"],
            result["shutouts"],
            result["games"],
        )
        if just_reached:
            logger.success(
                "Validation target reached; training continues. Rendered status will be green."
            )
        self.print_scores()

    def _append_validation(self, result: dict) -> None:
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
            writer.writerow({field: result[field] for field in fields})

        scenario_path = self.run_dir / "validation_scenarios.jsonl"
        with scenario_path.open("a", encoding="utf-8") as scenario_file:
            scenario_file.write(json.dumps({
                "generation": result["generation"],
                "scenarios": result["scenarios"],
            }) + "\n")

    def _append_metrics(self, generation: int) -> None:
        best = self.population[0]
        values = {
            "generation": generation,
            "best_fitness": best.scores["fitness"],
            "mean_fitness": mean(player.scores["fitness"] for player in self.population),
            "median_fitness": median(player.scores["fitness"] for player in self.population),
            "player_score": best.scores["Player"],
            "cpu_score": best.scores["CPU"],
            "player_hits": best.scores["Player Hits"],
            "cpu_hits": best.scores["CPU Hits"],
        }
        self.run_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = self.run_dir / "metrics.csv"
        write_header = not metrics_path.exists()
        with metrics_path.open("a", newline="", encoding="utf-8") as metrics_file:
            writer = csv.DictWriter(metrics_file, fieldnames=self.metric_fields)
            if write_header:
                writer.writeheader()
            writer.writerow(values)

    def cull_population(self) -> None:
        """Keep elite copies and retain fitter members for reproduction."""
        population = self.population
        if not population:
            raise RuntimeError("Cannot select survivors from an empty population.")

        fittest = population[0]
        weakest = population[-1]
        num_elites = max(1, int(len(population) * self.elite_factor))
        elites = population[:num_elites]
        logger.info("Elite players chosen: {}", num_elites)

        max_score = fittest.get_fitness()
        min_score = weakest.get_fitness()
        score_range = max_score - min_score
        survivors = deepcopy(elites) + deepcopy(elites) + deepcopy(elites)
        for index, clone in enumerate(survivors):
            original = elites[index % num_elites]
            clone.uid = uuid.uuid4()
            clone.origin = "elite_clone"
            clone.source_uid = str(original.uid)
            if self._audit is not None:
                self._audit["elite_copies_added"].append({
                    "uid": str(clone.uid), "source_uid": clone.source_uid,
                })

        retained = 0
        for rank, player in enumerate(population):
            player_score = player.get_fitness()
            favourable_factor = (
                (player_score - min_score) / score_range if score_range > 0 else 0.1
            )
            if random.random() < favourable_factor:
                retained += 1
                if self._audit is not None:
                    self._audit["probabilistic_survivors"].append({
                        "uid": str(player.uid), "rank": rank, "fitness": player_score,
                        "favourable_factor": favourable_factor, "was_already_elite": rank < num_elites,
                    })
                player.origin = "survivor"
                player.source_uid = str(player.uid)
                survivors.append(player)

        self.population = survivors
        if self._audit is not None:
            self._audit.update({
                "num_elites": num_elites, "elite_uids": [str(player.uid) for player in elites],
                "culled_count": len(population) - retained, "post_cull_size": len(survivors),
            })

    def repopulate(self) -> None:
        """Restore the population to its configured size."""
        logger.info("Repopulating population...")
        current_size = len(self.population)
        if current_size < self.population_size:
            for _ in range(self.population_size - current_size):
                player = IndividualPlayer()
                player.origin = "fresh_random"
                self.population.append(player)
                if self._audit is not None:
                    self._audit["post_repopulate_fresh_uids"].append(str(player.uid))
        elif current_size > self.population_size:
            if self._audit is not None:
                self._audit["dropped_before_next_gen_uids"].extend(
                    str(player.uid) for player in self.population[self.population_size:]
                )
            del self.population[self.population_size:]

    def crossover(self) -> list[IndividualPlayer]:
        """Create paired offspring from the top-ranked mating pool."""
        logger.info("Performing crossover...")
        num_to_mate = min(self.population_size, max(2, int(self.population_size * self.crossover_rate)))
        if num_to_mate % 2:
            num_to_mate += 1 if num_to_mate < self.population_size else -1

        mating_pool = self.population[:num_to_mate]
        random.shuffle(mating_pool)
        if self._audit is not None:
            uids = [str(player.uid) for player in mating_pool]
            self._audit.update({
                "mating_pool_size": len(mating_pool), "mating_pool_unique_uids": len(set(uids)),
                "mating_pool_uids": uids,
                "mating_pool_unique_sources": len({player.source_uid or str(player.uid)
                                                    for player in mating_pool}),
            })
        offsprings = []
        for index in range(0, len(mating_pool), 2):
            parent_1, parent_2 = mating_pool[index:index + 2]
            child_1 = two_point_crossover(parent_1, parent_2)
            child_2 = two_point_crossover(parent_2, parent_1)
            for child, first, second in ((child_1, parent_1, parent_2), (child_2, parent_2, parent_1)):
                child.origin = "offspring"
                child.parent_1_uid = str(first.uid)
                child.parent_2_uid = str(second.uid)
            offsprings.extend((child_1, child_2))
            if self._audit is not None:
                self._mating_children.append((parent_1, parent_2, child_1, child_2))

        logger.debug("Number of offsprings: {}", len(offsprings))
        return offsprings

    def mutate_and_append_to_population(self, offsprings: list[IndividualPlayer]) -> None:
        """Reset and mutate offspring, replacing the weakest population members."""
        for offspring in offsprings:
            offspring.reset_defaults()
            offspring.neural_net.mutate(mutation_scale=0.2)
        offspring = offsprings[:self.population_size]
        survivors = self.population[:self.population_size - len(offspring)]
        if self._audit is not None:
            self._audit["dropped_before_next_gen_uids"].extend(
                str(player.uid) for player in self.population[len(survivors):]
            )
        self.population = survivors + offspring
        self.repopulate()
        if self._audit is not None:
            for parent_1, parent_2, child_1, child_2 in self._mating_children:
                source_1 = parent_1.source_uid or str(parent_1.uid)
                source_2 = parent_2.source_uid or str(parent_2.uid)
                self._audit["matings"].append({
                    "parent_1_uid": str(parent_1.uid), "parent_2_uid": str(parent_2.uid),
                    "parent_1_source_uid": source_1, "parent_2_source_uid": source_2,
                    "is_clone_self_cross": source_1 == source_2,
                    "cut_points": [child_1.crossover_cut_points, child_2.crossover_cut_points],
                    "child_1_uid": str(child_1.uid), "child_2_uid": str(child_2.uid),
                })
            self._audit["next_gen_origin_counts"] = {
                origin: sum(player.origin == origin for player in self.population)
                for origin in ("elite_clone", "survivor", "offspring", "fresh_random")
            }
            self._audit["next_gen_unique_lineage_count"] = len({
                player.source_uid or str(player.uid) for player in self.population
            })
            with (self.run_dir / "ga_lineage.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps(self._audit) + "\n")
            self._audit = None
            self._mating_children = []

    def save_generation_samples(self, top_n: int = 2) -> None:
        """Save the generation's top checkpoints and its current elite."""
        if not self.population:
            raise RuntimeError("Cannot save checkpoints for an empty population.")
        if top_n < 0:
            raise ValueError("top_n cannot be negative.")

        checkpoint_dir = self.run_dir / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        for rank, player in enumerate(self.population[:top_n]):
            player.neural_net.save_weights(checkpoint_dir / f"p{rank}gen{self.generation}.pt")
        self.population[0].neural_net.save_weights(self.run_dir / "elite_model.pt")

    def print_scores(self) -> None:
        """Print the best individual's fitness breakdown."""
        if self.population:
            print(f"P0: {self.population[0].get_scores()}\n")
