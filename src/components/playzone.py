# src/playzone.py
"""
PlayZone: a self-contained arena that owns a ball, two paddles and an AI player.

This module keeps simulation in y-down space (origin top-left). Rendering
converts to y-up in draw calls of each entity.
"""

import math
import random
from typing import Callable

from src.components.physics import skew_ball_direction, create_paddle, create_ball
from src.components.colors import CPU_ACCENT, PLAYER_ACCENT
from src.components.events import SoundEvent
from src.components.serves import ServeGeometry, is_serve_reachable, sample_serve
from src.variables import VARIABLES, validate_paddle_width

_CPU_MIN_REACTION_FRACTION = 0.2


class PlayZone:
    """
    The Play-zone container.

    Contains unique instances of ball, paddles and player.

    Updates by letting the ball, cpu paddle and player paddle make their moves
    and handling collisions. Updates the scores.
    """
    ball_speed_magnitude = 5.0

    def __init__(
        self,
        width,
        height,
        speed,
        ai_player,
        best_ai_fitness=0,
        paddle_width=None,
        sound_event_callback: Callable[[str], None] | None = None,
        difficulty=None,
    ):
        """
        Args:
            width (int): Width of the play zone.
            height (int): Height of the play zone.
            speed (int): Speed scalar for movements.
            ai_player (IndividualPlayer): AI player object.
            best_ai_fitness (int): Best fitness of the AI player (for display/tuning).
        """
        paddle_width = VARIABLES["PADDLE_WIDTH"] if paddle_width is None else paddle_width
        validate_paddle_width(paddle_width, width)
        self.time_running = 0
        self.WIDTH = width
        self.HEIGHT = height
        self.speed = speed
        self.paddle_width = paddle_width
        self.sound_event_callback = sound_event_callback
        self.serve_rng = random

        self.ball = create_ball()
        self.cpu_paddle = create_paddle(
            width, height, CPU_ACCENT, is_cpu=True, width=paddle_width
        )
        self.ai_paddle = create_paddle(
            width, height, PLAYER_ACCENT, width=paddle_width
        )
        self.ai_player = ai_player
        self.best_ai_fitness = best_ai_fitness
        self.serve_geometry = ServeGeometry(
            width, height, paddle_width, self.ai_paddle.height, speed,
            self.ball.width, self.ball.height, self.ball_speed_magnitude,
            difficulty=VARIABLES["DIFFICULTY"] if difficulty is None else difficulty,
        )
        difficulty_fraction = self.serve_geometry.difficulty / 10.0
        self.cpu_reaction_fraction = _CPU_MIN_REACTION_FRACTION + (
            1.0 - _CPU_MIN_REACTION_FRACTION
        ) * difficulty_fraction**2
        self._cpu_reaction_pending = False
        self._cpu_reaction_y: float | None = None
        self.serves_total = 0
        self.serves_unsaveable_ai = 0
        self.serves_unsaveable_cpu = 0
        self.physical_steps = 0
        self.cpu_moves = 0

        self.respawn_ball(self.ball)

    def update(self, step_delta: float = 1.0 / 60.0) -> None:
        """
        Advance simulation one step: CPU, collisions, and state sync.

        Args:
            step_delta: Simulation seconds represented by this physical step.

        Raises:
            ValueError: If the simulation step is not finite and positive.
        """
        if not math.isfinite(step_delta) or step_delta <= 0:
            raise ValueError("step_delta must be a finite positive value.")
        self.cpu_move(step_delta)
        self.check_collisions()
        self.update_variables()

    def cpu_move(self, step_delta: float = 1.0 / 60.0) -> None:
        """
        Track the inbound ball, reacting to side-wall bounces after a delay.

        Args:
            step_delta: Simulation seconds represented by this physical step.

        Raises:
            ValueError: If the simulation step is not finite and positive.
        """
        if not math.isfinite(step_delta) or step_delta <= 0:
            raise ValueError("step_delta must be a finite positive value.")
        cpu_paddle = self.cpu_paddle
        ball = self.ball

        # Only react if ball is heading towards the CPU (top in y-down space)
        if ball.speed.y >= 0:
            self.reset_cpu_reaction()
            return

        if self._cpu_reaction_pending:
            self._cpu_reaction_pending = False
            if self.cpu_reaction_fraction < 1:
                contact_y = cpu_paddle.bottom + ball.height / 2
                distance_y = max(0.0, ball.pos_y - contact_y)
                # With constant vertical velocity, distance and remaining flight steps
                # have the same proportion; no division is needed for shallow shots.
                self._cpu_reaction_y = contact_y + distance_y * self.cpu_reaction_fraction

        if self._cpu_reaction_y is not None:
            if ball.pos_y > self._cpu_reaction_y:
                return
            self._cpu_reaction_y = None

        previous_x = cpu_paddle.pos_x
        distance = ball.pos_x - cpu_paddle.pos_x
        step = max(-self.speed, min(self.speed, distance * 0.1))
        cpu_paddle.pos_x += step

        # Clamp to visible bounds using center coordinates
        half = cpu_paddle.width / 2.0
        cpu_paddle.pos_x = max(half, min(self.WIDTH - half, cpu_paddle.pos_x))
        if cpu_paddle.pos_x != previous_x:
            self.cpu_moves += 1

    def reset_cpu_reaction(self) -> None:
        """Clear any pending reaction to a previous wall bounce."""
        self._cpu_reaction_pending = False
        self._cpu_reaction_y = None

    def check_collisions(self) -> None:
        """
        Handle wall and paddle collisions, score updates, and ball respawns.
        """
        zone = self
        ball = zone.ball

        # Wall collisions (left/right): bounce horizontally
        wall_bounce = (
            ball.right > zone.WIDTH and ball.speed.x > 0
        ) or (
            ball.left < 0 and ball.speed.x < 0
        )
        if wall_bounce:
            ball.flip_x()
            if ball.speed.y < 0:
                self._cpu_reaction_pending = True
                self._cpu_reaction_y = None
            self._emit_sound_event(SoundEvent.WALL.value)
            # nudging to avoid sticking to the wall
            ball.update_variables()

        # Bottom border crossed, player paddle missed: CPU +1
        if ball.bottom > zone.HEIGHT:
            zone.ai_player.scores.cpu += 1
            self._emit_sound_event(SoundEvent.SCORE.value)
            zone.respawn_ball(ball)
            zone.ai_player.reset_winning_streak()

        # Top border crossed, CPU paddle missed: Player +1
        elif ball.top < 0:
            zone.ai_player.scores.player += 1
            self._emit_sound_event(SoundEvent.SCORE.value)
            zone.respawn_ball(ball)
            zone.ai_player.add_win_to_streak()

        # Inline the AABB checks: these run for every paddle in every zone,
        # at every simulation step.
        ball_left = ball.pos_x - ball.width / 2
        ball_right = ball.pos_x + ball.width / 2
        ball_top = ball.pos_y - ball.height / 2
        ball_bottom = ball.pos_y + ball.height / 2
        ai_paddle = self.ai_paddle
        if ball.speed.y > 0 and not (
            ball_right < ai_paddle.pos_x - ai_paddle.width / 2
            or ball_left > ai_paddle.pos_x + ai_paddle.width / 2
            or ball_bottom < ai_paddle.pos_y - ai_paddle.height / 2
            or ball_top > ai_paddle.pos_y + ai_paddle.height / 2
        ):
            self.handle_collision(self.ball, self.ai_paddle)

        ball_left = ball.pos_x - ball.width / 2
        ball_right = ball.pos_x + ball.width / 2
        ball_top = ball.pos_y - ball.height / 2
        ball_bottom = ball.pos_y + ball.height / 2
        cpu_paddle = self.cpu_paddle
        if ball.speed.y < 0 and not (
            ball_right < cpu_paddle.pos_x - cpu_paddle.width / 2
            or ball_left > cpu_paddle.pos_x + cpu_paddle.width / 2
            or ball_bottom < cpu_paddle.pos_y - cpu_paddle.height / 2
            or ball_top > cpu_paddle.pos_y + cpu_paddle.height / 2
        ):
            self.handle_collision(self.ball, self.cpu_paddle, player_is_cpu=True)

    def handle_collision(self, ball, paddle, player_is_cpu=False) -> None:
        """
        Respond to ball hitting a paddle: bounce and skew, update hit counter.
        """

        ai_player = self.ai_player
        self.reset_cpu_reaction()
        ball.flip_y()
        skew_ball_direction(ball, paddle, is_cpu=player_is_cpu)
        if player_is_cpu:
            ball.pos_y = paddle.bottom + ball.height / 2
        else:
            ball.pos_y = paddle.top - ball.height / 2
        self._emit_sound_event(SoundEvent.PADDLE.value)
        if player_is_cpu:
            ai_player.scores.cpu_hits += 1
        else:
            ai_player.scores.player_hits += 1
            ai_player.add_hit_to_streak()

    def _emit_sound_event(self, event: str) -> None:
        """Notify the rendered game; headless zones have no event listener."""
        if self.sound_event_callback is not None:
            self.sound_event_callback(event)

    def update_variables(self) -> None:
        """
        Update the variables of game elements after each update.
        """
        self.ball.update_variables()

    def render_to(self, window_height: float) -> None:
        """
        Render zone entities (delegates to their Arcade draw routines).

        Args:
            window_height: Current window height, used to flip y-axis for Arcade.
        """
        self.ball.render_to(window_height)
        self.ai_paddle.render_to(window_height)
        self.cpu_paddle.render_to(window_height)

    def respawn_ball(self, ball) -> None:
        """
        Respawn using the shared ideal-reachability-aware serve sampler.
        """
        from src.components.geometry import Vec2
        self.reset_cpu_reaction()
        self.ai_player.reset_hit_streak()
        serve = sample_serve(self.serve_geometry, self.serve_rng.choice((-1, 1)), self.serve_rng)
        ball.pos_x, ball.pos_y = serve.x, serve.y
        ball.speed = Vec2(serve.vx, serve.vy)
        self.record_serve(ball)

    def record_serve(self, ball) -> None:
        """Count a serve against the receiving paddle's current position."""
        self.serves_total += 1
        paddle = self.ai_paddle if ball.speed.y > 0 else self.cpu_paddle
        if not is_serve_reachable(self.serve_geometry, ball.pos_x, ball.pos_y,
                                  ball.speed.x, ball.speed.y, paddle.pos_x):
            if ball.speed.y > 0:
                self.serves_unsaveable_ai += 1
            else:
                self.serves_unsaveable_cpu += 1

    def reset_serve_counters(self) -> None:
        self.serves_total = 0
        self.serves_unsaveable_ai = 0
        self.serves_unsaveable_cpu = 0
