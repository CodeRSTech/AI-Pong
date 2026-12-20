"""Structured selection and lineage records for training telemetry."""

from dataclasses import asdict, dataclass, field

from .constants import MUTATION_PROBABILITY, MUTATION_SCALE


@dataclass
class EliteCopy:
    """Identify an elite clone and its source."""

    uid: str
    source_uid: str


@dataclass
class Survivor:
    """Record a probabilistically retained individual."""

    uid: str
    rank: int
    fitness: float
    favourable_factor: float
    was_already_elite: bool


@dataclass
class Removal:
    """Describe why an individual left the population."""

    uid: str
    stage: str
    reason: str


@dataclass
class Mating:
    """Record one pair of parents and their reciprocal children."""

    parent_1_uid: str
    parent_2_uid: str
    parent_1_source_uid: str
    parent_2_source_uid: str
    is_clone_self_cross: bool
    cut_points: list
    child_1_uid: str
    child_2_uid: str


@dataclass
class EvaluatedIndividual:
    """Track a ranked individual through selection and reproduction."""

    rank: int
    score_gap: int
    fitness: float
    total_moves: int
    origin: str
    source_uid: str | None
    selection_probability: float | None = None
    selection_draw: float | None = None
    selected: bool | None = None
    elite_copy_uids: list[str] = field(default_factory=list)
    retained: bool = False
    retained_elite_copy_uids: list[str] = field(default_factory=list)
    used_as_parent: bool = False
    elite_copy_parent_uids: list[str] = field(default_factory=list)


@dataclass
class PopulationMember:
    """Identify an individual in the next population."""

    uid: str
    origin: str
    source_uid: str | None


@dataclass
class SelectionSummary:
    """Summarize population outcomes for one selection cycle."""

    population_size: int
    stationary_count: int
    score_gap_min: int
    score_gap_mean: float
    score_gap_max: int
    fitness_min: float
    fitness_mean: float
    fitness_median: float
    fitness_max: float
    elite_copies_created: int
    elite_copies_retained: int
    fresh_created: int
    fresh_retained: int
    offspring_created: int
    offspring_retained: int
    mating_unique_sources: int


@dataclass
class SelectionDetails:
    """Capture evaluated individuals, selection decisions, and their descendants."""

    generation: int
    fitness_variant: str
    evaluated: dict[str, EvaluatedIndividual]
    removed: list[Removal] = field(default_factory=list)
    summary: SelectionSummary | None = None
    mating_pool_uids: list[str] = field(default_factory=list)
    matings: list[Mating] = field(default_factory=list)
    next_population: list[PopulationMember] = field(default_factory=list)

    def as_dict(self) -> dict:
        """Return the existing selection-details artifact fields."""
        return asdict(self)


@dataclass
class LineageAudit:
    """Capture generation statistics and reproduction lineage."""

    generation: int
    render: bool
    fitness_variant: str
    wall_time_seconds: float | None
    simulated_time_seconds: float | None
    configured_timeout_seconds: float
    normal_ticks: int | None
    mean_physical_steps_per_zone: float | None
    population_size: int
    best_fitness: float
    mean_fitness: float
    median_fitness: float
    min_fitness: float
    mean_move_bonus: float
    negative_pre_multiplier_count: int | None
    mean_move_bonus_share: float | None
    mean_moves_ratio: float
    elite_copies_added: list[EliteCopy] = field(default_factory=list)
    probabilistic_survivors: list[Survivor] = field(default_factory=list)
    post_repopulate_fresh_uids: list[str] = field(default_factory=list)
    dropped_before_next_gen_uids: list[str] = field(default_factory=list)
    matings: list[Mating] = field(default_factory=list)
    mutation_scale: float = MUTATION_SCALE
    mutation_probability: float = MUTATION_PROBABILITY
    num_elites: int = 0
    elite_uids: list[str] = field(default_factory=list)
    culled_count: int = 0
    post_cull_size: int = 0
    mating_pool_size: int = 0
    mating_pool_unique_uids: int = 0
    mating_pool_uids: list[str] = field(default_factory=list)
    mating_pool_unique_sources: int = 0
    next_gen_origin_counts: dict[str, int] = field(default_factory=dict)
    next_gen_unique_lineage_count: int = 0

    def as_dict(self) -> dict:
        """Return the existing lineage artifact fields."""
        return asdict(self)
