"""Incremental, single-window training lifecycle."""

from __future__ import annotations

import random
from enum import Enum
from time import perf_counter
from typing import TYPE_CHECKING

from src.ga.player_state import DisplayScores
from src.training_phase import TrainingPhase
from src.timing import simulation_delta
from src.utils import logger

if TYPE_CHECKING:
    from src.ga.player import IndividualPlayer
    from src.ga.validation import PooledValidationRun
    from src.game import Game

    from .algorithm import GeneticAlgorithm


class RenderedPhase(str, Enum):
    """Bounded stages in the rendered training lifecycle."""

    GAMEPLAY = "gameplay"
    FITNESS = "fitness"
    VALIDATION = "validation"
    SELECTION = "selection"
    CROSSOVER = "crossover"
    MUTATION = "mutation"
    COMPLETE = "complete"
    STOPPED = "stopped"


class RenderedTraining:
    """Drive training incrementally through one Arcade window."""

    def __init__(self, algorithm: "GeneticAlgorithm") -> None:
        """Associate a lifecycle with its population and training configuration."""
        self.algorithm = algorithm
        self.game: Game | None = None
        self.phase: RenderedPhase | None = None
        self.generation_limit: int | None = None
        self.fitness_cursor = 0
        self.offsprings: list[IndividualPlayer] = []
        self.validation_run: PooledValidationRun | None = None
        self.validation_candidates: list[IndividualPlayer] = []

    def start(self, generation_limit: int | None) -> None:
        """Start the first generation and enter the window event loop."""
        self.generation_limit = generation_limit
        self.begin_generation(0)
        if self.game is None:
            raise RuntimeError("Rendered training did not create a game.")
        self.game.start()

    def begin_generation(self, generation: int) -> None:
        """Start gameplay inside the window already owned by the rendered run."""
        ga = self.algorithm
        ga.generation = generation
        ga._gameplay_started = perf_counter()
        logger.info("Generation: {}, Population: {}", generation, ga.population_size)
        for player in ga.population:
            player.reset_scores()
        random.shuffle(ga.population)

        if self.game is None:
            from src.game import Game

            self.game = Game(
                ga.population,
                width=ga.validator.width,
                height=ga.validator.height,
                timeout=ga.timeout,
                fps=ga.fps,
                speed=ga.speed,
                steps_per_frame=ga.steps_per_frame,
                paddle_width=ga.paddle_width,
                difficulty=ga.validator.serve_geometry.difficulty,
                validation_status=ga.validation_status,
                sound_enabled=ga.sound_enabled,
                generation=generation,
                training_phase=TrainingPhase.GAMEPLAY.value,
            )
            self.game.training_update_callback = self.update
            self.game.training_close_callback = self.cancel
        else:
            self.game.configure_epoch(
                ga.population,
                timeout=ga.timeout,
                paddle_width=ga.paddle_width,
                phase=TrainingPhase.GAMEPLAY.value,
                generation=generation,
            )
            self.game.validation_status = ga.validation_status
        self.phase = RenderedPhase.GAMEPLAY

    def update(self, delta_time: float) -> None:
        """Advance one bounded lifecycle unit from the window update callback."""
        ga = self.algorithm
        game = self.game
        if game is None or self.phase in (None, RenderedPhase.STOPPED, RenderedPhase.COMPLETE):
            return

        if self.phase == RenderedPhase.GAMEPLAY:
            step_delta = simulation_delta(ga.fps, ga.speed, ga.steps_per_frame)
            game.run_steps(ga.steps_per_frame, step_delta)
            self.set_display_scores(game)
            if game.is_finished:
                ga._capture_gameplay(game)
                for player in ga.population:
                    player.age += 1
                self.fitness_cursor = 0
                self.phase = RenderedPhase.FITNESS
                game.training_phase = TrainingPhase.FITNESS.value
            return

        if self.phase == RenderedPhase.FITNESS:
            end = min(self.fitness_cursor + 16, len(ga.population))
            for player in ga.population[self.fitness_cursor:end]:
                player.calculate_fitness(ga.fitness_variant, movement_bonus_weight=ga._movement_bonus_weight)
            self.fitness_cursor = end
            if self.fitness_cursor == len(ga.population):
                self.validation_candidates = ga._validation_candidates()
                self.validation_run = ga.validator.start_pool(self.validation_candidates, ga.generation, game=game)
                self.phase = RenderedPhase.VALIDATION
                game.training_phase = TrainingPhase.VALIDATION.value
                game.validation_scenario = 1
                game.validation_count = ga.validator.games
                game.validation_record = (0, 0, 0)
                self.set_display_scores(game)
            return

        if self.phase == RenderedPhase.VALIDATION:
            if self.validation_run is None:
                raise RuntimeError("Rendered validation has no active scenario suite.")
            step_delta = simulation_delta(ga.fps, ga.speed, ga.steps_per_frame)
            self.validation_run.advance(ga.steps_per_frame, step_delta)
            self.set_display_scores(game)
            game.validation_scenario = min(self.validation_run.scenario_index + 1, ga.validator.games)
            game.validation_record = self.validation_record_so_far()
            if self.validation_run.is_complete:
                results = self.validation_run.pool_results
                self.validation_run = None
                ga._finish_pool_validation(self.validation_candidates, results)
                self.validation_candidates = []
                self.phase = RenderedPhase.SELECTION
                game.training_phase = TrainingPhase.SELECTION.value
                game.validation_scenario = 0
                game.validation_count = 0
            return

        if self.phase == RenderedPhase.SELECTION:
            ga.cull_population()
            ga.repopulate()
            self.phase = RenderedPhase.CROSSOVER
            game.training_phase = TrainingPhase.CROSSOVER.value
            return

        if self.phase == RenderedPhase.CROSSOVER:
            self.offsprings = ga.crossover()
            self.phase = RenderedPhase.MUTATION
            game.training_phase = TrainingPhase.MUTATION.value
            return

        if self.phase == RenderedPhase.MUTATION:
            ga.mutate_and_append_to_population(self.offsprings)
            if self.generation_limit is not None and ga.generation + 1 >= self.generation_limit:
                self.phase = RenderedPhase.COMPLETE
                game.training_phase = TrainingPhase.COMPLETE.value
                return
            self.begin_generation(ga.generation + 1)

    def set_display_scores(self, game) -> None:
        """Copy the displayed player's current scores to the training overlay."""
        display_player = game.get_display_player()
        if display_player is not None:
            game.training_scores = DisplayScores(display_player.scores.player, display_player.scores.cpu)

    def validation_record_so_far(self) -> tuple[int, int, int]:
        """Count completed wins, losses, and ties in the current validation."""
        if self.validation_run is None:
            raise RuntimeError("Rendered validation has no active scenario suite.")
        results = self.validation_run.results
        wins = sum(result.win for result in results)
        losses = sum(result.player_score < result.cpu_score for result in results)
        ties = len(results) - wins - losses
        return wins, losses, ties

    def cancel(self) -> None:
        """Cancel validation and prevent future generations when the window closes."""
        if self.validation_run is not None:
            self.validation_run.close()
            self.validation_run = None
        self.phase = RenderedPhase.STOPPED
