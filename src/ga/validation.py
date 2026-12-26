"""Evaluate generation elites across deterministic, randomized Pong scenarios."""

import random
from copy import deepcopy
from dataclasses import asdict

import numpy as np
import torch

from src.ga.player import IndividualPlayer
from src.ga.validation_state import ScenarioResult, ValidationResult, ValidationScenario
from src.components.playzone import PlayZone
from src.components.serves import ServeGeometry, sample_serve, spawn_bounds
from src.training_phase import TrainingPhase
from src.timing import simulation_delta
from src.utils import logger
from src.components.physics import BALL_HEIGHT, BALL_WIDTH, PADDLE_HEIGHT
from src.variables import VARIABLES, validate_paddle_width


class EliteValidator:
    """Run a fixed-size scenario suite and measure wins and CPU shutouts."""

    def __init__(
        self,
        *,
        seed: int,
        games: int = 2,
        duration_range: tuple[float, float] = (6.0, 18.0),
        paddle_width: float | None = None,
        win_rate_target: float = 0.95,
        shutout_rate_target: float = 0.90,
        fps: float = 144,
        speed: float = 2.5,
        steps_per_frame: int = 15,
        width: int | None = None,
        height: int | None = None,
        difficulty: float | None = None,
    ):
        width = VARIABLES["WIDTH"] if width is None else width
        height = VARIABLES["HEIGHT"] if height is None else height
        if games < 1:
            raise ValueError("Validation requires at least one game.")
        if not 0 < win_rate_target <= 1 or not 0 < shutout_rate_target <= 1:
            raise ValueError("Validation rate targets must be in (0, 1].")
        if duration_range[0] <= 0 or duration_range[1] < duration_range[0]:
            raise ValueError("Validation durations must be positive and ordered.")
        paddle_width = VARIABLES["PADDLE_WIDTH"] if paddle_width is None else paddle_width
        validate_paddle_width(paddle_width, width)

        self.seed = seed
        self.games = games
        self.duration_range = duration_range
        self.paddle_width = paddle_width
        self.win_rate_target = win_rate_target
        self.shutout_rate_target = shutout_rate_target
        self.fps = fps
        self.speed = speed
        self.steps_per_frame = steps_per_frame
        self.width = width
        self.height = height
        self.serve_geometry = ServeGeometry(
            width, height, paddle_width, PADDLE_HEIGHT, speed,
            BALL_WIDTH, BALL_HEIGHT, PlayZone.ball_speed_magnitude,
            difficulty=VARIABLES["DIFFICULTY"] if difficulty is None else difficulty,
        )
        # Fail before an output directory or rendered window is created.
        spawn_bounds(self.serve_geometry, -1)
        spawn_bounds(self.serve_geometry, 1)

    def scenarios_for(self, generation: int) -> list[ValidationScenario]:
        rng = random.Random(self.seed + generation * 1_000_003)
        scenarios = []
        for index in range(self.games):
            half_paddle = self.paddle_width / 2
            direction = rng.choice((-1, 1))
            serve = sample_serve(self.serve_geometry, direction, rng)
            scenarios.append(
                ValidationScenario(
                    seed=self.seed + generation * self.games + index + 1,
                    duration=rng.uniform(*self.duration_range),
                    paddle_width=self.paddle_width,
                    ball_x=serve.x,
                    ball_y=serve.y,
                    ball_vertical_direction=direction,
                    ai_paddle_x=rng.uniform(half_paddle, self.width - half_paddle),
                    cpu_paddle_x=rng.uniform(half_paddle, self.width - half_paddle),
                    ball_vx=serve.vx,
                    ball_vy=serve.vy,
                )
            )
        return scenarios

    def start(self, elite: IndividualPlayer, generation: int, game=None) -> "EliteValidationRun":
        """Create a resumable suite; a supplied game is reused by the rendered runner."""
        return EliteValidationRun(self, elite, generation, game)

    def start_pool(
        self, players: list[IndividualPlayer], generation: int, game=None,
    ) -> "PooledValidationRun":
        """Create a resumable suite testing every player on the same scenarios."""
        if not players:
            raise ValueError("Pooled validation requires at least one player.")
        return PooledValidationRun(self, players, generation, game)

    def configure_scenario(self, game, scenario: ValidationScenario) -> None:
        """Apply the same randomized start state to both rendered and headless scenarios."""
        for zone in game.zones:
            zone.reset_cpu_reaction()
            zone.ball.pos_x = scenario.ball_x
            zone.ball.pos_y = scenario.ball_y
            zone.ball.speed.x = scenario.ball_vx
            zone.ball.speed.y = scenario.ball_vy
            zone.ai_paddle.pos_x = scenario.ai_paddle_x
            zone.cpu_paddle.pos_x = scenario.cpu_paddle_x
            zone.reset_serve_counters()
            zone.record_serve(zone.ball)

    def aggregate(self, generation: int, results: list[ScenarioResult]) -> ValidationResult:
        """Summarize per-scenario outcomes identically for every validation mode."""
        wins = sum(result.win for result in results)
        shutouts = sum(result.shutout for result in results)
        win_rate = wins / self.games
        shutout_rate = shutouts / self.games
        return ValidationResult(
            generation=generation,
            games=self.games,
            wins=wins,
            losses=sum(result.player_score < result.cpu_score for result in results),
            ties=sum(result.player_score == result.cpu_score for result in results),
            win_rate=win_rate,
            shutouts=shutouts,
            shutout_rate=shutout_rate,
            win_rate_target=self.win_rate_target,
            shutout_rate_target=self.shutout_rate_target,
            reached=win_rate >= self.win_rate_target and shutout_rate >= self.shutout_rate_target,
            scenarios=results,
        )

    def evaluate(self, elite: IndividualPlayer, generation: int) -> ValidationResult:
        """Run the shared scenario suite to completion for headless callers."""
        run = self.start(elite, generation)
        step_delta = simulation_delta(self.fps, self.speed, self.steps_per_frame)
        try:
            while not run.is_complete:
                run.run_headless_scenario(step_delta)
            return run.result
        finally:
            run.close()

    def evaluate_pool(self, players: list[IndividualPlayer], generation: int) -> list[ValidationResult]:
        """Evaluate a population pool headlessly, preserving input order."""
        run = self.start_pool(players, generation)
        step_delta = simulation_delta(self.fps, self.speed, self.steps_per_frame)
        try:
            while not run.is_complete:
                run.run_headless_scenario(step_delta)
            return run.pool_results
        finally:
            run.close()


class EliteValidationRun:
    """Advance elite scenarios incrementally while isolating training RNG streams."""

    def __init__(self, validator: EliteValidator, elite: IndividualPlayer, generation: int, game=None):
        """Initialize an isolated validation suite and start its first scenario."""
        self.validator = validator
        self.generation = generation
        self.scenarios = validator.scenarios_for(generation)
        self.results: list[ScenarioResult] = []
        self.scenario_index = -1
        self.player = None
        self.game = game
        self._reuse_game = game is not None
        self._closed = False
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_state = torch.random.get_rng_state().clone()
        cuda_states = (
            [state.clone() for state in torch.cuda.get_rng_state_all()]
            if torch.cuda.is_available()
            else None
        )
        # Validation seeds each scenario deterministically, then restores selection's RNG streams.
        self._rng_state = (python_state, numpy_state, torch_state, cuda_states)
        logger.info(
            "Validating generation {} across {} fresh scenarios.",
            generation,
            validator.games,
        )
        try:
            self._start_next_scenario(elite)
        except BaseException:
            self.close()
            raise

    @property
    def is_complete(self) -> bool:
        return self.scenario_index >= len(self.scenarios)

    @property
    def result(self) -> ValidationResult:
        """Return the aggregate outcome after every scenario has completed."""
        if not self.is_complete:
            raise RuntimeError("Validation results are unavailable before the suite completes.")
        return self.validator.aggregate(self.generation, self.results)

    def _start_next_scenario(self, elite: IndividualPlayer) -> None:
        self.scenario_index += 1
        if self.is_complete:
            self.close()
            return

        scenario = self.scenarios[self.scenario_index]
        scenario_seed = scenario.seed % (2**32)
        random.seed(scenario_seed)
        np.random.seed(scenario_seed)
        torch.manual_seed(scenario_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(scenario_seed)

        self.player = deepcopy(elite)
        self.player.reset_scores()
        from src.game import Game

        if not self._reuse_game:
            self.game = Game(
                [self.player],
                width=self.validator.width,
                height=self.validator.height,
                fps=self.validator.fps,
                timeout=scenario.duration,
                speed=self.validator.speed,
                steps_per_frame=self.validator.steps_per_frame,
                paddle_width=scenario.paddle_width,
                difficulty=self.validator.serve_geometry.difficulty,
            )
        else:
            self.game.configure_epoch(
                [self.player],
                timeout=scenario.duration,
                paddle_width=scenario.paddle_width,
                phase=TrainingPhase.VALIDATION.value,
                generation=self.generation,
                validation_scenario=self.scenario_index + 1,
                validation_count=self.validator.games,
                difficulty=self.validator.serve_geometry.difficulty,
            )
            # A single-player display lock keeps draw cadence out of the scenario RNG stream.
            self.game._display_player = self.player
            self.game._display_zone = self.game.zones[0]
        self.validator.configure_scenario(self.game, scenario)
        logger.debug(
            "Validation scenario {}/{} ({:.1f}s, {}px paddles)",
            self.scenario_index + 1,
            self.validator.games,
            scenario.duration,
            scenario.paddle_width,
        )

    def advance(self, steps: int, step_delta: float) -> None:
        """Run bounded fixed-delta steps; the rendered caller supplies the historical step size."""
        if self.is_complete:
            return
        self.game.run_steps(steps, step_delta)
        if self.game.is_finished:
            self._complete_scenario()

    def run_headless_scenario(self, step_delta: float) -> None:
        """Preserve the synchronous Game headless runner for existing evaluation callers."""
        if self.is_complete:
            return
        self.game.run_headless(step_delta)
        self._complete_scenario()

    def _complete_scenario(self) -> None:
        """Record the finished scenario and advance or close the suite."""
        scenario = self.scenarios[self.scenario_index]
        scores = self.player.scores
        zone = self.game.zones[0]
        self.results.append(ScenarioResult(
            **asdict(scenario),
            player_score=scores.player,
            cpu_score=scores.cpu,
            win=scores.player > scores.cpu,
            shutout=scores.cpu == 0,
            left_moves=scores.left_moves,
            right_moves=scores.right_moves,
            total_moves=scores.left_moves + scores.right_moves,
            cpu_moves=zone.cpu_moves,
            normal_ticks=self.game.normal_ticks,
            physical_steps=zone.physical_steps,
        ))
        logger.info(
            "Validation progress: {}/{} scenarios complete.",
            len(self.results),
            self.validator.games,
        )
        if len(self.results) == self.validator.games:
            self.scenario_index = len(self.scenarios)
            self.close()
        else:
            self._start_next_scenario(self.player)

    def close(self) -> None:
        """Restore every training RNG even if a rendered window is closed mid-suite."""
        if self._closed:
            return
        python_state, numpy_state, torch_state, cuda_states = self._rng_state
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
        self._closed = True


class PooledValidationRun(EliteValidationRun):
    """Evaluate candidates simultaneously with independent common serve streams."""

    def __init__(self, validator: EliteValidator, players: list[IndividualPlayer], generation: int, game=None):
        """Capture candidate order and start the first shared scenario."""
        self.candidates = list(players)
        self.results_by_candidate: list[list[ScenarioResult]] = [[] for _ in players]
        self.players: list[IndividualPlayer] = []
        super().__init__(validator, self.candidates, generation, game)
        self.results = self.results_by_candidate[0]

    @property
    def pool_results(self) -> list[ValidationResult]:
        """Return results in candidate order after all scenarios have completed."""
        if not self.is_complete:
            raise RuntimeError("Validation results are unavailable before the suite completes.")
        return [self.validator.aggregate(self.generation, results) for results in self.results_by_candidate]

    def _start_next_scenario(self, elite) -> None:
        """Start all candidates in the same initial state with independent RNGs."""
        self.scenario_index += 1
        if self.is_complete:
            self.close()
            return
        scenario = self.scenarios[self.scenario_index]
        scenario_seed = scenario.seed % (2**32)
        random.seed(scenario_seed)
        np.random.seed(scenario_seed)
        torch.manual_seed(scenario_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(scenario_seed)
        self.players = [deepcopy(player) for player in self.candidates]
        for player in self.players:
            player.reset_scores()
        self.player = self.players[0]
        from src.game import Game

        if not self._reuse_game:
            self.game = Game(
                self.players, width=self.validator.width, height=self.validator.height,
                fps=self.validator.fps, timeout=scenario.duration, speed=self.validator.speed,
                steps_per_frame=self.validator.steps_per_frame, paddle_width=scenario.paddle_width,
                difficulty=self.validator.serve_geometry.difficulty,
            )
        else:
            self.game.configure_epoch(
                self.players, timeout=scenario.duration, paddle_width=scenario.paddle_width,
                phase=TrainingPhase.VALIDATION.value, generation=self.generation,
                validation_scenario=self.scenario_index + 1, validation_count=self.validator.games,
                difficulty=self.validator.serve_geometry.difficulty,
            )
        self.game._display_player = self.player
        self.game._display_zone = self.game.zones[0]
        for zone in self.game.zones:
            zone.serve_rng = random.Random(scenario_seed)
        self.validator.configure_scenario(self.game, scenario)
        logger.debug("Validating {} players in scenario {}/{}.", len(self.players),
                     self.scenario_index + 1, self.validator.games)

    def _complete_scenario(self) -> None:
        """Record all candidate outcomes before advancing the shared suite."""
        scenario = self.scenarios[self.scenario_index]
        for player, zone, results in zip(self.players, self.game.zones, self.results_by_candidate):
            scores = player.scores
            results.append(ScenarioResult(
                **asdict(scenario), player_score=scores.player, cpu_score=scores.cpu,
                win=scores.player > scores.cpu, shutout=scores.cpu == 0,
                left_moves=scores.left_moves, right_moves=scores.right_moves,
                total_moves=scores.left_moves + scores.right_moves, cpu_moves=zone.cpu_moves,
                normal_ticks=self.game.normal_ticks, physical_steps=zone.physical_steps,
            ))
        logger.info("Pool validation progress: {}/{} scenarios complete.",
                    self.scenario_index + 1, self.validator.games)
        self._start_next_scenario(self.candidates)
