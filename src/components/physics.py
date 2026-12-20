"""Gameplay entity factories and paddle impact steering."""

import math

from numpy.random import random

from src.components import Ball, Paddle, Vec2

PADDLE_HEIGHT = 10
BALL_WIDTH = 12
BALL_HEIGHT = 12


def skew_ball_direction(ball: Ball, paddle: Paddle, is_cpu: bool = False) -> None:
    """
    Skew/tilt the ball direction based on hit position on paddle.

    The farther from the paddle center, the stronger the skew.

    Args:
        ball: Ball object.
        paddle: Paddle object.
        is_cpu: If True, invert the skew (for the top paddle).
    """
    offset = max(-1.0, min(1.0, (ball.center_x - paddle.center_x) / (paddle.width / 2)))
    magnitude = math.hypot(ball.speed.x, ball.speed.y)
    angle = math.atan2(ball.speed.x, abs(ball.speed.y)) + math.radians(offset * 30)
    # Keep the reflected ball moving away even for nearly horizontal approaches.
    angle = max(-math.radians(89), min(math.radians(89), angle))
    ball.speed.x = magnitude * math.sin(angle)
    ball.speed.y = magnitude * math.cos(angle) * (1 if is_cpu else -1)


def create_paddle(
    screen_width: float, screen_height: float, color: tuple[int, ...], is_cpu: bool = False, width: float = 80
) -> Paddle:
    """
    Create a paddle positioned at top (CPU) or bottom (Player).

    Args:
        screen_width: Width of the screen.
        screen_height: Height of the screen.
        color: RGB tuple.
        is_cpu: If True, place at top; else bottom.
        width: Paddle width in pixels.
    """
    left = screen_width / 2
    top = 0 if is_cpu else screen_height - PADDLE_HEIGHT
    paddle = Paddle(left, top, width, PADDLE_HEIGHT)
    paddle.color = color
    paddle.pos_x = left
    return paddle


def create_ball() -> Ball:
    """
    Create a new Ball object with random velocity and color.
    """
    ball = Ball(150, 150, BALL_WIDTH, BALL_HEIGHT)
    ball.speed = Vec2(2, 0)
    ball.speed.rotate_ip(random() * 360)
    ball.color = (
        int(random() * 255),
        int(random() * 255),
        int(random() * 255)
    )
    return ball
