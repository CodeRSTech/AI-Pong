"""Structured validation scenarios, outcomes, and displayed status."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ValidationScenario:
    """Reproducible initial ball and paddle state for one validation game."""

    seed: int
    duration: float
    paddle_width: float
    ball_x: float
    ball_y: float
    ball_vertical_direction: int
    ai_paddle_x: float
    cpu_paddle_x: float
    ball_vx: float
    ball_vy: float


@dataclass(frozen=True)
class ScenarioResult(ValidationScenario):
    """Outcome and counters for a completed validation scenario."""

    player_score: int
    cpu_score: int
    win: bool
    shutout: bool
    left_moves: int
    right_moves: int
    total_moves: int
    cpu_moves: int
    normal_ticks: int
    physical_steps: int

    def as_dict(self) -> dict:
        """Return the existing flat scenario artifact fields."""
        return asdict(self)


@dataclass
class ValidationResult:
    """Aggregate outcome and scenario details for one validation suite."""

    generation: int
    games: int
    wins: int
    losses: int
    ties: int
    win_rate: float
    shutouts: int
    shutout_rate: float
    win_rate_target: float
    shutout_rate_target: float
    reached: bool
    scenarios: list[ScenarioResult]

    def as_dict(self) -> dict:
        """Return the existing aggregate and scenario artifact fields."""
        return asdict(self)


@dataclass(frozen=True)
class ValidationStatus:
    """Displayed validation achievement, including its latched generation."""

    reached: bool
    generation: int
    win_rate: float
    shutout_rate: float
