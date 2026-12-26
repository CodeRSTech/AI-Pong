"""Game orchestration, simulation scheduling, and rendered lifecycle."""

import math
import random
from math import ceil
from time import perf_counter
from typing import Callable

import arcade
import numpy as np

from src.components.playzone import PlayZone
from src.ga.network import BatchedPopulationBrain
from src.ga.player_state import DisplayScores
from src.presentation import _PongWindow, _display_progress
from src.timing import valid_timing
from src.training_phase import TrainingPhase
from src.variables import VARIABLES, validate_difficulty, validate_paddle_width


class Game:
    """
    Manages zones and runs one Arcade epoch, returning the updated players list.
    """
    

    def __init__(self, players, width=VARIABLES['WIDTH'], height=VARIABLES['HEIGHT'],
                 fps=VARIABLES['FPS'], timeout=VARIABLES['TIME_OUT'],
                 speed=VARIABLES['SPEED'], steps_per_frame=VARIABLES['STEPS_PER_FRAME'],
                 paddle_width=None, validation_status=None, sound_enabled=False,
                 generation=0, training_phase=TrainingPhase.STANDALONE.value, difficulty=None):
        """Create a game and configure its first simulation epoch."""

        if not players:
            raise ValueError("Game requires at least one player.")
        if not valid_timing(fps, speed, steps_per_frame):
            raise ValueError("fps, speed, and steps_per_frame must be positive.")
        if not math.isfinite(timeout) or (timeout <= 0 and timeout != -1):
            raise ValueError("timeout must be positive, or -1 for an unbounded game.")
        
        self.batched_brain = None
        self.time_running = 0.0
        self.normal_ticks = 0
        self.display_score = False
        self.fps = fps
        self.speed = speed
        self.steps_per_frame = steps_per_frame
        self.paddle_width = VARIABLES["PADDLE_WIDTH"] if paddle_width is None else paddle_width
        self.difficulty = VARIABLES["DIFFICULTY"] if difficulty is None else difficulty
        self.timeout = timeout
        self.validation_status = validation_status
        self.sound_enabled = sound_enabled
        self._sound_effects = None
        self.players = players
        self.play_width = width
        self.panel_width = VARIABLES.get('PANEL_WIDTH', 260)
        self.height = height
        self.num_zones = len(players)
        self.zones = []
        self._display_player = None
        self._display_zone = None
        self._window = None
        self._batch_inputs = np.empty((self.num_zones, 7), dtype=np.float32)
        self.training_phase = training_phase
        self.generation = generation
        self.validation_scenario = 0
        self.validation_count = 0
        self.validation_record = (0, 0, 0)
        self.training_scores = DisplayScores()
        self.training_update_callback = None
        self.training_close_callback = None
        self.configure_epoch(players, timeout=timeout, paddle_width=self.paddle_width)

    def configure_epoch(
        self,
        players,
        *,
        timeout=None,
        paddle_width=None,
        phase=None,
        generation=None,
        validation_scenario=0,
        validation_count=0,
        difficulty=None,
    ) -> None:
        """Replace a simulation epoch without transferring or recreating its Arcade window."""
        if not players:
            raise ValueError("Game requires at least one player.")
        next_timeout = self.timeout if timeout is None else timeout
        if not math.isfinite(next_timeout) or (next_timeout <= 0 and next_timeout != -1):
            raise ValueError("timeout must be positive, or -1 for an unbounded game.")
        next_paddle_width = self.paddle_width if paddle_width is None else paddle_width
        validate_paddle_width(next_paddle_width, self.play_width)
        next_difficulty = self.difficulty if difficulty is None else difficulty
        validate_difficulty(next_difficulty)

        self.players = players
        self.timeout = next_timeout
        self.paddle_width = next_paddle_width
        self.difficulty = next_difficulty
        self.num_zones = len(players)
        self.batched_brain = None
        self.time_running = 0.0
        self.normal_ticks = 0
        self._display_player = None
        self._display_zone = None
        self.zones = []
        if phase is not None:
            self.training_phase = phase
        if generation is not None:
            self.generation = generation
        self.validation_scenario = validation_scenario
        self.validation_count = validation_count

        best_score = players[0].scores.fitness
        for i, player in enumerate(players):
            self.zones.append(
                PlayZone(
                    self.play_width,
                    self.height,
                    self.speed,
                    player,
                    best_score,
                    paddle_width=self.paddle_width,
                    difficulty=self.difficulty,
                    sound_event_callback=(
                        lambda event, zone_index=i: self._dispatch_sound_event(
                            self.zones[zone_index], event
                        )
                        if self.sound_enabled
                        else None
                    ),
                )
            )
        self._batch_inputs = np.empty((self.num_zones, 7), dtype=np.float32)
        self._time_credit = [0.0] * self.num_zones
        self.training_scores = DisplayScores(players[0].scores.player, players[0].scores.cpu)

    def _dispatch_sound_event(self, zone: PlayZone, event: str) -> None:
        """Only the visible zone may play audio; sound never affects headless runs."""
        if (
            self.sound_enabled
            and self._sound_effects is not None
            and zone is self._display_zone
        ):
            self._sound_effects.play(event)

    def _physical_steps(self, indices, step_deltas) -> None:
        """Advance selected zones once, with aligned physical-step durations."""
        self._ensure_brain()
        for row, index in enumerate(indices):
            self.zones[index].ai_player.look_into(self.zones[index], self._batch_inputs[row])
        selected = None if len(indices) == self.num_zones else indices
        outputs = self.batched_brain.predict_batch(self._batch_inputs[:len(indices)], selected)
        for row, index in enumerate(indices):
            zone = self.zones[index]
            zone.ai_player.apply_move(zone, *(bool(value) for value in outputs[row]))
            zone.update(step_deltas[row])
            zone.physical_steps += 1

    def step_physical(self, step_delta: float) -> None:
        """Advance all zones by exactly one physical decision, without scheduling."""
        if not math.isfinite(step_delta) or step_delta <= 0:
            raise ValueError("step_delta must be a finite positive value.")
        self.time_running += step_delta
        self._physical_steps(
            list(range(self.num_zones)),
            [step_delta] * self.num_zones,
        )

    def step(self, step_delta: float) -> None:
        """Advance one normal-time tick, scheduling each zone independently."""
        from src.fast_forward import multiplier

        if not math.isfinite(step_delta) or step_delta <= 0:
            raise ValueError("step_delta must be a finite positive value.")
        self.time_running += step_delta
        self.normal_ticks += 1
        credits = self._time_credit
        for index in range(self.num_zones):
            credits[index] += 1.0
        for _ in range(5):
            active = []
            active_step_deltas = []
            for index, zone in enumerate(self.zones):
                velocity = zone.ball.speed
                cost = 1.0 / multiplier(velocity.x, velocity.y)
                if credits[index] + 1e-12 >= cost:
                    credits[index] = max(0.0, credits[index] - cost)
                    active.append(index)
                    active_step_deltas.append(step_delta * cost)
            if not active:
                break
            self._physical_steps(active, active_step_deltas)

    def run_steps(self, count: int, step_delta: float) -> None:
        """
        Run up to `count` steps, stopping early once the timeout is reached.
        """
        for _ in range(count):
            self.step(step_delta)
            if self.is_finished:
                return

    @property
    def is_finished(self) -> bool:
        return self.timeout != -1 and self.time_running >= self.timeout

    def run_headless(
        self,
        step_delta: float = 1.0 / 60,
        progress_callback: Callable[[int, int, float], None] | None = None,
    ) -> list:
        """
        Run the whole epoch without a window; optionally report step progress.
        """
        if self.timeout == -1:
            raise ValueError("run_headless requires a finite timeout")
        if not math.isfinite(step_delta) or step_delta <= 0:
            raise ValueError("step_delta must be a finite positive value.")
        total_steps = max(1, ceil(self.timeout / step_delta))
        progress_interval = max(1, total_steps // 10)
        next_progress_step = progress_interval
        started_at = perf_counter()
        completed_steps = 0
        while not self.is_finished:
            self.step(step_delta)
            completed_steps += 1
            if progress_callback and (
                completed_steps >= next_progress_step or self.is_finished
            ):
                progress_callback(completed_steps, total_steps, perf_counter() - started_at)
                while next_progress_step <= completed_steps:
                    next_progress_step += progress_interval
        return self.players

    def _ensure_brain(self) -> None:
        if self.batched_brain is None:
            self.batched_brain = BatchedPopulationBrain(self.players)

    def get_display_player(self):
        """Return the cached display player, selecting one if necessary."""
        if self._display_player is not None:
            return self._display_player
        if not self.players:
            return None

        fitness_values = [p.scores.fitness for p in self.players]
        if len(set(fitness_values)) == 1:
            self._display_player = random.choice(self.players)
        else:
            self._display_player = max(self.players, key=lambda p: p.scores.fitness)
        return self._display_player

    def get_display_zone(self):
        if self._display_zone is not None:
            return self._display_zone

        player = self.get_display_player()
        if player is None:
            return None
        for zone in self.zones:
            if zone.ai_player is player:
                self._display_zone = zone
                return zone

        self._display_zone = self.zones[0] if self.zones else None
        return self._display_zone

    def get_display_architecture(self):
        player = self.get_display_player()
        if player is None:
            # Safe fallback so UI can still render something
            return _PongWindow.network_fallback_architecture[:]

        net = getattr(player, "neural_net", None)
        if net is None or not hasattr(net, "layers"):
            return _PongWindow.network_fallback_architecture[:]

        if len(net.layers) == 0:
            # Net not built yet (lazy or failed init) — draw default scaffold
            return _PongWindow.network_fallback_architecture[:]

        first_linear = net.layers[0][0]
        architecture = [first_linear.in_features]
        for layer in net.layers:
            linear = layer[0]
            architecture.append(linear.out_features)
        return architecture

    def start(self) -> list:
        """
        Run the standalone Arcade epoch or the attached continuous training lifecycle.
        """
        # The Game owns the single Arcade window; training reconfigures its simulation
        # between epochs instead of closing the window and starting another event loop.
        self.batched_brain = BatchedPopulationBrain(self.players)
        self.time_running = 0.0

        self._window = _PongWindow(self)
        try:
            arcade.run()
        finally:
            try:
                if self._sound_effects is not None:
                    try:
                        self._sound_effects.close()
                    finally:
                        self._sound_effects = None
            finally:
                try:
                    if self._window is not None:
                        self._window.close()
                finally:
                    self._window = None

        return self.players
