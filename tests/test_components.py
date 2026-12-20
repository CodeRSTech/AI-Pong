import pytest
from types import SimpleNamespace
from unittest.mock import Mock, call

from src.components import Ball, Vec2
from src.components import drawing
from src.components.rectangle import Rectangle
from src.utils.functions import skew_ball_direction, squash


def test_rectangle_edges_use_y_down_space():
    r = Rectangle(10, 20, 30, 40)
    assert (r.left, r.right, r.top, r.bottom) == (10, 40, 20, 60)
    assert r.center == (25, 40)


def test_rectangle_collision():
    a = Rectangle(0, 0, 10, 10)
    assert a.collide_rect(Rectangle(5, 5, 10, 10))
    assert not a.collide_rect(Rectangle(20, 20, 5, 5))


def test_entity_rendering_flips_y_without_changing_simulation_geometry(monkeypatch):
    """Entity drawing uses y-up coordinates while retaining y-down state."""
    polygon = Mock()
    circles = Mock()
    monkeypatch.setattr(drawing.arcade, "draw_polygon_filled", polygon)
    monkeypatch.setattr(drawing.arcade, "draw_polygon_outline", Mock())
    monkeypatch.setattr(drawing.arcade, "draw_circle_filled", circles)
    monkeypatch.setattr(drawing.arcade, "draw_circle_outline", Mock())
    rectangle = Rectangle(10, 20, 30, 40)
    ball = Ball(10, 20, 10, 10)

    rectangle.render_to(100)
    ball.render_to(100)

    polygon.assert_called_once_with([(10, 80), (40, 80), (40, 40), (10, 40)], rectangle.color)
    assert circles.call_args_list == [call(15, 75, 5, (245, 249, 255))]
    assert rectangle.center == (25, 40)
    assert ball.center == (15, 25)


def test_ball_flip_and_motion():
    ball = Ball(10, 10, 5, 5)
    assert (ball.speed.x, ball.speed.y) == (0, 0)
    ball.speed = Vec2(2, -3)
    ball.flip_y()
    ball.flip_x()
    assert (ball.speed.x, ball.speed.y) == (-2, 3)
    x, y = ball.pos_x, ball.pos_y
    ball.update_variables()
    assert (ball.pos_x, ball.pos_y) == (x - 2, y + 3)
    assert ball.is_going_down()


def test_vec2_rotation_and_magnitude():
    v = Vec2(1, 0)
    v.rotate_ip(90)
    assert v.x == pytest.approx(0, abs=1e-9)
    assert v.y == pytest.approx(1)
    assert v.magnitude() == pytest.approx(1)
    assert Vec2(1, 0).angle_to(Vec2(0, 1)) == pytest.approx(90)


def test_squash_is_bounded_and_monotonic():
    assert squash(0, 10) == 0
    assert squash(1000, 10) == pytest.approx(10)
    assert squash(1, 10) < squash(2, 10)


@pytest.mark.parametrize("is_cpu", [False, True])
@pytest.mark.parametrize(("offset", "expected_x"), [(-80, -2.5), (-20, -1.294095), (0, 0), (20, 1.294095), (80, 2.5)])
def test_paddle_steering_is_symmetric_and_clamped(is_cpu, offset, expected_x):
    ball = SimpleNamespace(center_x=offset, speed=Vec2(0, 5 if is_cpu else -5))
    paddle = SimpleNamespace(center_x=0, width=80)
    skew_ball_direction(ball, paddle, is_cpu)
    assert ball.speed.x == pytest.approx(expected_x, abs=1e-5)
    assert ball.speed.magnitude() == pytest.approx(5)
    assert ball.speed.y * (1 if is_cpu else -1) > 0


@pytest.mark.parametrize("is_cpu", [False, True])
def test_paddle_steering_keeps_angled_ball_moving_away(is_cpu):
    ball = SimpleNamespace(center_x=40, speed=Vec2(5, 0.1 if is_cpu else -0.1))
    skew_ball_direction(ball, SimpleNamespace(center_x=0, width=80), is_cpu)
    assert ball.speed.magnitude() == pytest.approx((25.01) ** 0.5)
    assert ball.speed.y * (1 if is_cpu else -1) > 0
