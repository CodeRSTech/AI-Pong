"""Arcade drawing for entities represented in y-down simulation coordinates."""

import arcade

from src.components.colors import BALL_HALO


def draw_ball(ball, window_height: float) -> None:
    """Draw a simulation ball using Arcade's y-up coordinates."""
    y_up_center = window_height - ball.pos_y
    radius = ball.height / 2
    arcade.draw_circle_outline(ball.pos_x, y_up_center, radius + 5, (*BALL_HALO, 110), 2)
    arcade.draw_circle_filled(ball.pos_x, y_up_center, radius, (245, 249, 255))
    arcade.draw_circle_outline(ball.pos_x, y_up_center, radius, (255, 255, 255), 1)


def draw_rectangle(rectangle, window_height: float) -> None:
    """Draw a simulation rectangle using Arcade's y-up coordinates."""
    top = window_height - rectangle.top
    bottom = window_height - rectangle.bottom
    points = [
        (rectangle.left, top),
        (rectangle.right, top),
        (rectangle.right, bottom),
        (rectangle.left, bottom),
    ]
    arcade.draw_polygon_filled(points, rectangle.color)
    arcade.draw_polygon_outline(points, arcade.color.BLACK, 1)
