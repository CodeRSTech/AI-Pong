"""Structured run settings and their existing JSON representation."""

from dataclasses import asdict, dataclass

from src.components.serves import ServeGeometry, SpawnBounds


@dataclass(frozen=True)
class FitnessConfiguration:
    """Fitness variant and its optional movement calibration settings."""

    variant: str
    version: int
    movement_calibration_generations: int | None = None
    movement_baseline: str | None = None
    movement_weight_initial: float | None = None
    movement_weight_final: float | None = None
    movement_progress: str | None = None

    def as_dict(self) -> dict:
        """Return the fields applicable to the selected fitness variant."""
        return {key: value for key, value in asdict(self).items() if value is not None}


@dataclass(frozen=True)
class SpawnConfiguration:
    """Requested serve difficulty and achievable direction-specific bounds."""

    difficulty: float
    serve_forgiveness: float
    geometry: ServeGeometry
    up: SpawnBounds
    down: SpawnBounds


@dataclass(frozen=True)
class ValidationConfiguration:
    """Parameters of the randomized elite validation suite."""

    seed: int
    games: int
    duration_range_seconds: tuple[float, float]
    paddle_width_range_pixels: list[float]
    win_rate_target: float
    shutout_rate_target: float
    pool_fraction: float
    bonus_fraction: float
    policy_version: int


@dataclass(frozen=True)
class RunConfiguration:
    """Reproducibility settings recorded for one training run."""

    created_at: str
    seed: int | None
    population_size: int
    generations: int | None
    render: bool
    timeout_seconds: float
    fps: float
    speed: float
    steps_per_frame: int
    fast_forward: dict
    output_directory: str
    elite_factor: float
    selection_policy: str
    crossover_rate: float
    mutation_scale: float
    mutation_probability: float
    python_version: str
    numpy_version: str
    torch_version: str
    torch_device: str
    torch_threads: int
    sound_enabled: bool
    verbose_logging: bool
    fitness: FitnessConfiguration
    spawn: SpawnConfiguration
    variables: dict
    validation: ValidationConfiguration

    def as_dict(self) -> dict:
        """Return the existing settings JSON fields."""
        result = asdict(self)
        result["fitness"] = self.fitness.as_dict()
        return result
