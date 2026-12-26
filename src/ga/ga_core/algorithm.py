"""
Genetic algorithm orchestration: selection, crossover, mutation, and run artifacts.
"""

import math
import random
import sys
from datetime import datetime
from itertools import count
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from src.ga.player import FITNESS_VARIANTS, IndividualPlayer
from src.ga.fitness import (
    FINAL_MOVEMENT_WEIGHT, INITIAL_MOVEMENT_WEIGHT, movement_fraction, movement_weight,
)
from src.ga.player_state import FitnessVariant
from src.ga.validation import EliteValidator
from src.ga.validation_state import ValidationResult, ValidationStatus
from src.components.serves import spawn_bounds
from src.fast_forward import FAST_FORWARD_POLICY
from src.timing import simulation_delta, valid_timing
from src.utils import logger
from src.variables import VARIABLES
from .artifacts import RunArtifacts
from .configuration import FitnessConfiguration, RunConfiguration, SpawnConfiguration, ValidationConfiguration
from .constants import MUTATION_PROBABILITY, MUTATION_SCALE
from .evolution import create_offspring, refill_population, replace_with_offspring, select_survivors
from .gameplay import GameplaySnapshot, MovementCalibration, ZoneSnapshot
from .rendered import RenderedTraining
from .telemetry import GenerationTelemetry


class GeneticAlgorithm:
    """Manage one population and persist its training run."""

    elite_factor = 0.1
    crossover_rate = 0.4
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
        "movement_expected_moves", "movement_fraction", "movement_weight", "winning_streak_score", "pre_multiplier_sum",
        "score_ratio_multiplier", "victory_bonus_multiplier", "move_bonus_share",
        "had_negative_pre_multiplier", "fitness",
        "validation_bonus", "selection_fitness",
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
        fitness_variant: str = FitnessVariant.SCORE_PRIORITY.value,
    ):
        """Configure a population and its training and validation settings."""
        if len(population) < 2:
            raise ValueError("The genetic algorithm requires at least two individuals.")
        if fitness_variant not in FITNESS_VARIANTS:
            raise ValueError(f"Unknown fitness variant {fitness_variant!r}; choose from {FITNESS_VARIANTS}.")
        if not valid_timing(fps, speed, steps_per_frame):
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
        self._rendered = RenderedTraining(self)
        self._gameplay_snapshot = GameplaySnapshot()
        self._movement_progress = 0.0
        self._movement_bonus_weight = INITIAL_MOVEMENT_WEIGHT
        self._movement_calibration = None
        self._telemetry: GenerationTelemetry | None = None
        self._gameplay_started = None
        timestamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S.%f")
        self.run_dir = Path(output_dir) / timestamp
        self._artifacts = RunArtifacts(self.run_dir)
        self.generation = 0

    def start(self, runs: int | None = None) -> None:
        """Run generations until interrupted or the optional limit is reached."""
        if runs is not None and runs < 1:
            raise ValueError("runs must be at least 1.")
        self.run_dir.mkdir(parents=True, exist_ok=False)
        geometry = self.validator.serve_geometry
        score_priority = self.fitness_variant == FitnessVariant.SCORE_PRIORITY
        configuration = RunConfiguration(
            created_at=datetime.now().astimezone().isoformat(),
            seed=self.seed,
            population_size=self.population_size,
            generations=runs,
            render=self.render,
            timeout_seconds=self.timeout,
            fps=self.fps,
            speed=self.speed,
            steps_per_frame=self.steps_per_frame,
            fast_forward=FAST_FORWARD_POLICY,
            output_directory=str(self.run_dir),
            elite_factor=self.elite_factor,
            selection_policy="three_elite_copies_with_fitness_scaled_survival",
            crossover_rate=self.crossover_rate,
            mutation_scale=MUTATION_SCALE,
            mutation_probability=MUTATION_PROBABILITY,
            python_version=sys.version.split()[0],
            numpy_version=np.__version__,
            torch_version=str(torch.__version__),
            torch_device="cuda" if torch.cuda.is_available() else "cpu",
            torch_threads=torch.get_num_threads(),
            sound_enabled=self.sound_enabled,
            verbose_logging=self.verbose_logging,
            fitness=FitnessConfiguration(
                variant=self.fitness_variant,
                version=3 if score_priority else 1,
                movement_baseline="per_zone_physical_steps" if score_priority else None,
                movement_weight_initial=INITIAL_MOVEMENT_WEIGHT if score_priority else None,
                movement_weight_final=FINAL_MOVEMENT_WEIGHT if score_priority else None,
                movement_progress="prior_population_median_high_water" if score_priority else None,
            ),
            spawn=SpawnConfiguration(
                difficulty=geometry.difficulty,
                serve_forgiveness=1.0 - geometry.difficulty / 10.0,
                geometry=geometry,
                up=spawn_bounds(geometry, -1),
                down=spawn_bounds(geometry, 1),
            ),
            variables={
                **VARIABLES, "PADDLE_WIDTH": self.paddle_width,
                "DIFFICULTY": geometry.difficulty,
            },
            validation=ValidationConfiguration(
                seed=self.validator.seed,
                games=self.validator.games,
                duration_range_seconds=self.validator.duration_range,
                paddle_width_range_pixels=[self.paddle_width, self.paddle_width],
                win_rate_target=self.validator.win_rate_target,
                shutout_rate_target=self.validator.shutout_rate_target,
                pool_fraction=self.elite_factor,
                bonus_fraction=0.1,
                policy_version=1,
            ),
        )
        self._artifacts.write_settings(configuration)
        for direction, bounds in (("up", configuration.spawn.up), ("down", configuration.spawn.down)):
            effective = bounds.effective_serve_forgiveness
            if effective < configuration.spawn.serve_forgiveness - 1e-12:
                logger.warning(
                    "{}-going serve forgiveness is clamped to {:.2%} by the court geometry.",
                    direction.capitalize(), effective,
                )
        logger.info(
            "Starting GA for {} generations.",
            runs if runs is not None else "unlimited",
        )
        if self.render:
            self._rendered.start(runs)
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
        self._calculate_fitness()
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
            step_delta = simulation_delta(self.fps, self.speed, self.steps_per_frame)

            def report_progress(steps: int, total: int, elapsed: float) -> None:
                """Log progress through the current headless generation."""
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

    def _calculate_fitness(self) -> None:
        """Calculate training fitness, validate the pool, and select its winner."""
        logger.info("Calculating fitness...")
        for player in self.population:
            player.calculate_fitness(self.fitness_variant, movement_bonus_weight=self._movement_bonus_weight)

        candidates = self._validation_candidates()
        results = self.validator.evaluate_pool(candidates, self.generation)
        self._finish_pool_validation(candidates, results)

    def _validation_candidates(self) -> list[IndividualPlayer]:
        """Return the top training-ranked players to evaluate."""
        if not self.population:
            raise RuntimeError("Cannot validate an empty population.")
        self.population.sort(key=lambda player: player.scores.fitness, reverse=True)
        count = max(1, int(len(self.population) * self.elite_factor))
        logger.debug("Selected {} of {} players for pooled validation.", count, len(self.population))
        return self.population[:count]

    def _finish_pool_validation(
        self, candidates: list[IndividualPlayer], results: list[ValidationResult],
    ) -> None:
        """Apply complete validation results and persist the combined ranking."""
        if not candidates or len(candidates) != len(results):
            raise ValueError("Pooled validation results must match the candidate count.")
        population_ids = {id(player) for player in self.population}
        candidate_ids = {id(player) for player in candidates}
        if len(candidate_ids) != len(candidates) or not candidate_ids.issubset(population_ids):
            raise ValueError("Pooled validation candidates must be unique population members.")
        values = [player.scores.fitness for player in self.population]
        if not values or not all(math.isfinite(value) for value in values):
            raise ValueError("Pooled validation requires finite population fitness values.")
        score_range = max(values) - min(values)
        maximum_bonus = 0.1 * (score_range if score_range else abs(values[0]) or 1.0)
        if not math.isfinite(maximum_bonus):
            raise ValueError("Pooled validation fitness range must be finite.")
        records = []
        for player, result in zip(candidates, results):
            if (result.generation != self.generation or result.games != self.validator.games
                    or len(result.scenarios) != self.validator.games):
                raise ValueError("Cannot apply an incomplete pooled validation suite.")
            if not (0 <= result.win_rate <= 1 and 0 <= result.shutout_rate <= 1):
                raise ValueError("Pooled validation rates must be between zero and one.")
            training_fitness = player.scores.fitness
            bonus = maximum_bonus * (result.win_rate + result.shutout_rate) / 2
            if not math.isfinite(training_fitness + bonus):
                raise ValueError("Pooled validation selection fitness must be finite.")
            records.append({
                "uid": str(player.uid), "training_fitness": training_fitness,
                "validation_bonus": bonus, "selection_fitness": training_fitness + bonus,
                "validation": result.as_dict(),
            })
        for player, record in zip(candidates, records):
            player.scores.fitness = record["selection_fitness"]
            logger.trace("Pool candidate {}: wins={:.1%}, shutouts={:.1%}, training={}, bonus={}, selection={}.",
                         player.uid, record["validation"]["win_rate"], record["validation"]["shutout_rate"],
                         record["training_fitness"], record["validation_bonus"],
                         record["selection_fitness"])
        self._finish_fitness_calculation()
        winner_index = next(index for index, player in enumerate(candidates) if player is self.population[0])
        self._artifacts.append_pool_validation(self.generation, records)
        logger.debug("Selected pool candidate {} with combined fitness {}.",
                     records[winner_index]["uid"], records[winner_index]["selection_fitness"])
        self._record_validation(results[winner_index])

    def _finish_fitness_calculation(self) -> None:
        """Rank and persist the evaluated population and its current winner."""
        self.population.sort(key=lambda player: player.scores.fitness, reverse=True)
        if not self.population:
            raise RuntimeError("Cannot calculate fitness for an empty population.")

        self._artifacts.append_metrics(self.population, self.generation, self.metric_fields)
        self.save_generation_samples()
        if self._movement_calibration is not None:
            self._artifacts.append_calibration(self._movement_calibration)
        if self.verbose_logging:
            self._begin_telemetry()

    def _capture_gameplay(self, game) -> None:
        """Snapshot training before validation reuses the rendered game."""
        self._gameplay_snapshot = GameplaySnapshot(
            wall_time_seconds=perf_counter() - self._gameplay_started if self._gameplay_started else None,
            simulated_time_seconds=getattr(game, "time_running", None),
            normal_ticks=getattr(game, "normal_ticks", None),
            zones={
                id(zone.ai_player): ZoneSnapshot(
                    physical_steps=zone.physical_steps,
                    cpu_moves=zone.cpu_moves,
                    serves_total=zone.serves_total,
                    serves_unsaveable_ai=zone.serves_unsaveable_ai,
                    serves_unsaveable_cpu=zone.serves_unsaveable_cpu,
                )
                for zone in getattr(game, "zones", [])
                if hasattr(zone, "ai_player") and hasattr(zone, "physical_steps")
            },
        )
        zones = self._gameplay_snapshot.zones
        if self.fitness_variant != FitnessVariant.SCORE_PRIORITY:
            return
        if not zones:
            raise RuntimeError("Missing gameplay movement data for the population.")
        fractions = []
        for player in self.population:
            zone = zones.get(id(player))
            if zone is None:
                raise RuntimeError("Missing gameplay movement data for a population member.")
            player.movement_physical_steps = zone.physical_steps
            fractions.append(movement_fraction(
                player.scores.left_moves + player.scores.right_moves, zone.physical_steps,
            ))
        observed = median(fractions)
        previous_progress = self._movement_progress
        self._movement_bonus_weight = movement_weight(previous_progress)
        self._movement_progress = max(previous_progress, observed)
        self._movement_calibration = MovementCalibration(
            generation=self.generation,
            fitness_version=3,
            population_size=len(fractions),
            median_movement_fraction=observed,
            progress_before=previous_progress,
            progress_after=self._movement_progress,
            weight_used=self._movement_bonus_weight,
            weight_next=movement_weight(self._movement_progress),
        )

    def _begin_telemetry(self) -> None:
        """Write individual telemetry and initialize generation lineage records."""
        self._telemetry = GenerationTelemetry(
            self.run_dir, self.population, self.generation, self._gameplay_snapshot,
            self.fitness_variant, self.render, self.timeout, self.individual_fields, self._movement_bonus_weight,
        )

    def _record_validation(self, result: ValidationResult) -> None:
        """Persist shared suite results and latch the success indicator for the window."""
        just_reached = result.reached and not self.validation_reached
        self.validation_reached = self.validation_reached or result.reached
        if just_reached:
            self.validation_achievement = ValidationStatus(
                reached=True, generation=self.generation,
                win_rate=result.win_rate, shutout_rate=result.shutout_rate,
            )
        self.validation_status = self.validation_achievement or ValidationStatus(
            reached=self.validation_reached, generation=self.generation,
            win_rate=result.win_rate, shutout_rate=result.shutout_rate,
        )
        if self._rendered.game is not None:
            self._rendered.game.validation_status = self.validation_status
        result.reached = self.validation_reached
        self._artifacts.append_validation(result)
        logger.info(
            "Elite validation: wins {:.0%} ({}/{}), CPU shutouts {:.0%} ({}/{}).",
            result.win_rate,
            result.wins,
            result.games,
            result.shutout_rate,
            result.shutouts,
            result.games,
        )
        if just_reached:
            logger.success(
                "Validation target reached; training continues. Rendered status will be green."
            )
        self.print_scores()

    def cull_population(self) -> None:
        """Keep elite copies and retain fitter members for reproduction."""
        self.population = select_survivors(self.population, self.elite_factor, self._telemetry)

    def repopulate(self) -> None:
        """Restore the population to its configured size."""
        refill_population(self.population, self.population_size, self._telemetry)

    def crossover(self) -> list[IndividualPlayer]:
        """Create paired offspring from the top-ranked mating pool."""
        return create_offspring(self.population, self.population_size, self.crossover_rate, self._telemetry)

    def mutate_and_append_to_population(self, offsprings: list[IndividualPlayer]) -> None:
        """Reset and mutate offspring, replacing the weakest population members."""
        self.population = replace_with_offspring(self.population, offsprings, self.population_size, self._telemetry)
        self.repopulate()
        if self._telemetry is not None:
            self._telemetry.finish(self.population, len(offsprings))
            self._telemetry = None

    def save_generation_samples(self, top_n: int = 2) -> None:
        """Save the generation's top checkpoints and its current elite."""
        self._artifacts.save_generation_samples(self.population, self.generation, top_n)

    def print_scores(self) -> None:
        """Print the best individual's fitness breakdown."""
        if self.population:
            print(f"P0: {self.population[0].get_scores()}\n")
