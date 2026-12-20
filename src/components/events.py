"""Sound events emitted by gameplay simulation."""

from enum import Enum


class SoundEvent(str, Enum):
    """Names of the supported synthesized sound effects."""

    WALL = "wall"
    PADDLE = "paddle"
    SCORE = "score"
