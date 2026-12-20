"""Structured player statistics and their version-one serialized representation."""

from dataclasses import dataclass, fields
from enum import Enum
from typing import ClassVar


class FitnessVariant(str, Enum):
    """Supported fitness policies and their persisted names."""

    LEGACY = "legacy"
    SCORE_PRIORITY = "score-priority"


class PlayerOrigin(str, Enum):
    """Origins recorded for individuals across generations."""

    INITIAL = "initial"
    ELITE_CLONE = "elite_clone"
    SURVIVOR = "survivor"
    OFFSPRING = "offspring"
    FRESH_RANDOM = "fresh_random"


@dataclass(frozen=True)
class DisplayScores:
    """Current player and CPU scores for the training overlay."""

    player: int = 0
    cpu: int = 0


@dataclass
class PlayerScores:
    """Mutable match statistics and calculated fitness for one player."""

    player: int = 0
    cpu: int = 0
    left_moves: int = 0
    right_moves: int = 0
    player_hits: int = 0
    cpu_hits: int = 0
    hit_streak: int = 0
    winning_streak: int = 0
    fitness: float = 0

    _labels: ClassVar[dict[str, str]] = {
        "player": "Player",
        "cpu": "CPU",
        "left_moves": "Left Moves",
        "right_moves": "Right Moves",
        "player_hits": "Player Hits",
        "cpu_hits": "CPU Hits",
        "hit_streak": "Hit Streak",
        "winning_streak": "Winning Streak",
        "fitness": "fitness",
    }

    def as_dict(self) -> dict[str, int | float]:
        """Return the version-one score fields."""
        return {label: getattr(self, name) for name, label in self._labels.items()}

    @classmethod
    def from_dict(cls, values: dict) -> "PlayerScores":
        """Read a version-one score record."""
        if not isinstance(values, dict) or set(values) != set(cls._labels.values()):
            raise ValueError("Invalid player score record.")
        return cls(**{name: values[label] for name, label in cls._labels.items()})


@dataclass
class FitnessScores:
    """Display-oriented fitness values, including variant-specific fields."""

    score_ratio: float
    total_moves: int
    move_ratio: float
    gap: float | None = None
    move_bonus: float | None = None
    hits: float | None = None
    hits_streak: float | None = None
    winning_streak: float | None = None
    fitness: int | None = None

    _labels: ClassVar[dict[str, str]] = {
        "gap": "Gap",
        "move_bonus": "Move-bonus",
        "hits": "Hits",
        "hits_streak": "Hits-streak",
        "winning_streak": "Winning-streak",
        "score_ratio": "Score Ratio",
        "total_moves": "Total Moves",
        "move_ratio": "Move Ratio",
        "fitness": "Fitness",
    }

    def as_dict(self) -> dict[str, int | float]:
        """Return the fields present for the selected fitness variant."""
        return {
            label: value for name, label in self._labels.items()
            if (value := getattr(self, name)) is not None
        }

    @classmethod
    def from_dict(cls, values: dict) -> "FitnessScores":
        """Read the display fields of a version-one fitness record."""
        if not isinstance(values, dict) or not set(values).issubset(cls._labels.values()):
            raise ValueError("Invalid fitness display record.")
        try:
            return cls(**{name: values[label] for name, label in cls._labels.items() if label in values})
        except TypeError as exc:
            raise ValueError("Invalid fitness display record.") from exc


@dataclass
class FitnessDecomposition:
    """Exact fitness terms, including values specific to each variant."""

    gap_score: float
    move_bonus: float
    hits_score: float
    hits_streak_score: float
    fitness: float
    cpu_preference: float | None = None
    tie_budget: float | None = None
    movement_baseline_rate: float | None = None
    movement_expected_moves: float | None = None
    winning_streak_score: float | None = None
    pre_multiplier_sum: float | None = None
    score_ratio_multiplier: float | None = None
    victory_bonus_multiplier: float | None = None
    move_bonus_share: float | None = None
    had_negative_pre_multiplier: bool | None = None

    def as_dict(self) -> dict[str, int | float | bool]:
        """Return the fitness terms present for the selected variant."""
        return {
            item.name: value for item in fields(self)
            if (value := getattr(self, item.name)) is not None
        }

    @classmethod
    def from_dict(cls, values: dict) -> "FitnessDecomposition":
        """Read a version-one fitness decomposition."""
        if not isinstance(values, dict):
            raise ValueError("Invalid fitness decomposition.")
        try:
            return cls(**values)
        except TypeError as exc:
            raise ValueError("Invalid fitness decomposition.") from exc
