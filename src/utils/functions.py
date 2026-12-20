"""Compatibility exports for historical utility imports."""

import time

from src.components.physics import BALL_HEIGHT, BALL_WIDTH, PADDLE_HEIGHT, create_ball, create_paddle, skew_ball_direction
from src.ga.crossover import crossover_neuron_masks, crossover_parameter_masks, two_point_crossover
from src.utils import logger
from src.utils.math_helpers import squash


class ActivationsMismatchError(SyntaxError):
    """
    Custom exception class for activations mismatch error in neural network layers.
    """

    def __init__(self, layer_index, activation1, activation2):
        self.layer_index = layer_index
        self.activation1 = activation1
        self.activation2 = activation2
        super().__init__()

    def __str__(self):
        return f"Activations mismatch in layer {self.layer_index}: '{self.activation1}' and '{self.activation2}'"


def timeit(func):
    """
    A decorator to time a function's execution and print the duration.
    """

    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        logger.debug(f"{func.__name__} \t=\t {(end_time - start_time) * 1000:.5f} ms")
        return result

    return wrapper
