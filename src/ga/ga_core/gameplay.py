"""Structured snapshots of generation gameplay and movement calibration."""

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class ZoneSnapshot:
    """Capture movement and serve counts for one player."""

    physical_steps: int
    cpu_moves: int
    serves_total: int
    serves_unsaveable_ai: int
    serves_unsaveable_cpu: int

    def as_dict(self) -> dict:
        """Return the existing serialized zone fields."""
        return asdict(self)


@dataclass(frozen=True)
class GameplaySnapshot:
    """Capture a generation before the rendered game is reused."""

    wall_time_seconds: float | None = None
    simulated_time_seconds: float | None = None
    normal_ticks: int | None = None
    zones: dict[int, ZoneSnapshot] = field(default_factory=dict)


@dataclass(frozen=True)
class MovementSample:
    """Record the CPU movement observed in a generation."""

    cpu_moves: int
    physical_steps: int
    zones: int


@dataclass(frozen=True)
class MovementCalibration:
    """Record population movement progress and reward weights for a generation."""

    generation: int
    fitness_version: int
    population_size: int
    median_movement_fraction: float
    progress_before: float
    progress_after: float
    weight_used: float
    weight_next: float

    def as_dict(self) -> dict:
        """Return the versioned calibration artifact fields."""
        return asdict(self)
