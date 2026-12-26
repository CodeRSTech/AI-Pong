"""Collect and persist per-generation selection and lineage telemetry."""

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median

from src.ga.fitness import movement_fraction
from src.ga.player import IndividualPlayer
from src.ga.player_state import FitnessVariant, PlayerOrigin
from .gameplay import GameplaySnapshot
from .telemetry_records import (
    EliteCopy,
    EvaluatedIndividual,
    LineageAudit,
    Mating,
    PopulationMember,
    Removal,
    SelectionDetails,
    SelectionSummary,
    Survivor,
)


@dataclass
class IndividualTelemetry:
    """Associate an evaluated player with generation and gameplay metadata."""

    generation: int
    rank: int
    player: IndividualPlayer
    snapshot: GameplaySnapshot
    fitness_variant: str
    movement_weight: float

    def as_dict(self) -> dict:
        """Return the existing individual CSV row fields."""
        player = self.player
        scores = player.scores
        fit = player.fit_scores
        decomposition = player.fitness_decomposition
        if fit is None or decomposition is None:
            raise RuntimeError("Cannot record telemetry before fitness is calculated.")
        cuts = player.crossover_cut_points
        zone = self.snapshot.zones.get(id(player))
        return {
            "generation": self.generation, "rank": self.rank, "uid": str(player.uid),
            "origin": player.origin, "source_uid": player.source_uid,
            "parent_1_uid": player.parent_1_uid, "parent_2_uid": player.parent_2_uid,
            "crossover_cut_start": cuts[0] if cuts else None,
            "crossover_cut_end": cuts[1] if cuts else None, "age": player.age,
            "player_score": scores.player, "cpu_score": scores.cpu,
            "score_gap": scores.player - scores.cpu, "score_ratio": fit.score_ratio,
            "player_hits": scores.player_hits, "cpu_hits": scores.cpu_hits,
            "hits_ratio": scores.player_hits / (scores.cpu_hits + 1),
            "hit_streak": scores.hit_streak, "winning_streak": scores.winning_streak,
            "left_moves": scores.left_moves, "right_moves": scores.right_moves,
            "total_moves": fit.total_moves, "moves_ratio": fit.move_ratio,
            "normal_ticks": self.snapshot.normal_ticks,
            "fitness_variant": self.fitness_variant,
            "movement_fraction": (
                movement_fraction(scores.left_moves + scores.right_moves, zone.physical_steps)
                if self.fitness_variant == FitnessVariant.SCORE_PRIORITY and zone is not None else None
            ),
            "movement_weight": self.movement_weight if self.fitness_variant == FitnessVariant.SCORE_PRIORITY else None,
            **(zone.as_dict() if zone is not None else {}),
            **decomposition.as_dict(),
            "validation_bonus": scores.fitness - decomposition.fitness,
            "selection_fitness": scores.fitness,
        }


class GenerationTelemetry:
    """Collect selection events for one evaluated generation."""

    def __init__(
        self,
        run_dir: Path,
        population: list[IndividualPlayer],
        generation: int,
        snapshot: GameplaySnapshot,
        fitness_variant: str,
        render: bool,
        timeout: float,
        individual_fields: tuple[str, ...],
        movement_weight: float,
    ) -> None:
        """Write evaluated-player rows and initialize typed lineage records."""
        self.run_dir = run_dir
        rows = [
            IndividualTelemetry(generation, rank, player, snapshot, fitness_variant, movement_weight)
            for rank, player in enumerate(population)
        ]
        if not rows:
            raise RuntimeError("Cannot record telemetry for an empty population.")
        with (run_dir / "individuals.csv").open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=individual_fields)
            if file.tell() == 0:
                writer.writeheader()
            writer.writerows(row.as_dict() for row in rows)

        fitnesses = [row.player.get_fitness() for row in rows]
        physical = [zone.physical_steps for row in rows
                    if (zone := snapshot.zones.get(id(row.player))) is not None]
        decompositions = [row.player.fitness_decomposition for row in rows]
        fits = [row.player.fit_scores for row in rows]
        if any(part is None for part in decompositions) or any(fit is None for fit in fits):
            raise RuntimeError("Cannot record telemetry before fitness is calculated.")
        legacy_parts = [part for part in decompositions if part is not None]
        legacy_shares = [part.move_bonus_share for part in legacy_parts]
        if fitness_variant == FitnessVariant.LEGACY and any(share is None for share in legacy_shares):
            raise RuntimeError("Legacy fitness decomposition is missing movement shares.")
        self.audit = LineageAudit(
            generation=generation, render=render, fitness_variant=fitness_variant,
            wall_time_seconds=snapshot.wall_time_seconds,
            simulated_time_seconds=snapshot.simulated_time_seconds,
            configured_timeout_seconds=timeout, normal_ticks=snapshot.normal_ticks,
            mean_physical_steps_per_zone=mean(physical) if physical else None,
            population_size=len(rows), best_fitness=max(fitnesses), mean_fitness=mean(fitnesses),
            median_fitness=median(fitnesses), min_fitness=min(fitnesses),
            mean_move_bonus=mean(part.move_bonus for part in legacy_parts),
            negative_pre_multiplier_count=(
                sum(part.had_negative_pre_multiplier is True for part in legacy_parts)
                if fitness_variant == FitnessVariant.LEGACY else None
            ),
            mean_move_bonus_share=(
                mean(share for share in legacy_shares if share is not None)
                if fitness_variant == FitnessVariant.LEGACY else None
            ),
            mean_moves_ratio=mean(fit.move_ratio for fit in fits if fit is not None),
        )
        self.details = SelectionDetails(
            generation=generation,
            fitness_variant=fitness_variant,
            evaluated={
                str(row.player.uid): EvaluatedIndividual(
                    rank=row.rank,
                    score_gap=row.player.scores.player - row.player.scores.cpu,
                    fitness=row.player.get_fitness(),
                    total_moves=row.player.fit_scores.total_moves,
                    origin=row.player.origin,
                    source_uid=row.player.source_uid,
                )
                for row in rows
            },
        )
        self.children: list[tuple[IndividualPlayer, IndividualPlayer, IndividualPlayer, IndividualPlayer]] = []

    def record_elite_copy(self, clone: IndividualPlayer) -> None:
        """Record an elite clone and associate it with the original individual."""
        if clone.source_uid is None:
            raise RuntimeError("Elite clone has no source individual.")
        uid = str(clone.uid)
        self.audit.elite_copies_added.append(EliteCopy(uid, clone.source_uid))
        self.details.evaluated[clone.source_uid].elite_copy_uids.append(uid)

    def record_selection(
        self, player: IndividualPlayer, rank: int, probability: float, draw: float, selected: bool, num_elites: int,
    ) -> None:
        """Record one probabilistic survival decision."""
        uid = str(player.uid)
        details = self.details.evaluated[uid]
        details.selection_probability = probability
        details.selection_draw = draw
        details.selected = selected
        if selected:
            self.audit.probabilistic_survivors.append(
                Survivor(uid, rank, player.get_fitness(), probability, rank < num_elites)
            )
        else:
            self.details.removed.append(Removal(uid, "selection", "not_selected"))

    def record_cull(
        self, elites: list[IndividualPlayer], population_size: int, retained: int, survivors: int,
    ) -> None:
        """Record the resulting population size after selection."""
        self.audit.num_elites = len(elites)
        self.audit.elite_uids = [str(player.uid) for player in elites]
        self.audit.culled_count = population_size - retained
        self.audit.post_cull_size = survivors

    def record_fresh(self, player: IndividualPlayer) -> None:
        """Record a newly generated individual."""
        self.audit.post_repopulate_fresh_uids.append(str(player.uid))

    def record_removals(self, players: list[IndividualPlayer], stage: str, reason: str) -> None:
        """Record individuals dropped after selection."""
        for player in players:
            uid = str(player.uid)
            self.audit.dropped_before_next_gen_uids.append(uid)
            self.details.removed.append(Removal(uid, stage, reason))

    def record_mating_pool(self, players: list[IndividualPlayer]) -> None:
        """Record mating-pool identities and distinct lineages."""
        uids = [str(player.uid) for player in players]
        self.audit.mating_pool_size = len(players)
        self.audit.mating_pool_unique_uids = len(set(uids))
        self.audit.mating_pool_uids = uids
        self.audit.mating_pool_unique_sources = len({player.source_uid or str(player.uid) for player in players})

    def record_children(
        self, parent_1: IndividualPlayer, parent_2: IndividualPlayer,
        child_1: IndividualPlayer, child_2: IndividualPlayer,
    ) -> None:
        """Retain mating references until offspring receive their final IDs."""
        self.children.append((parent_1, parent_2, child_1, child_2))

    def finish(self, population: list[IndividualPlayer], offspring_count: int) -> None:
        """Complete lineage summaries and append the two JSONL artifacts."""
        audit = self.audit
        details = self.details
        for parent_1, parent_2, child_1, child_2 in self.children:
            source_1 = parent_1.source_uid or str(parent_1.uid)
            source_2 = parent_2.source_uid or str(parent_2.uid)
            audit.matings.append(Mating(
                parent_1_uid=str(parent_1.uid), parent_2_uid=str(parent_2.uid),
                parent_1_source_uid=source_1, parent_2_source_uid=source_2,
                is_clone_self_cross=source_1 == source_2,
                cut_points=[child_1.crossover_cut_points, child_2.crossover_cut_points],
                child_1_uid=str(child_1.uid), child_2_uid=str(child_2.uid),
            ))
        audit.next_gen_origin_counts = {
            origin.value: sum(player.origin == origin for player in population)
            for origin in (PlayerOrigin.ELITE_CLONE, PlayerOrigin.SURVIVOR,
                           PlayerOrigin.OFFSPRING, PlayerOrigin.FRESH_RANDOM)
        }
        audit.next_gen_unique_lineage_count = len({
            player.source_uid or str(player.uid) for player in population
        })
        retained = {str(player.uid) for player in population}
        parents = {uid for mating in audit.matings for uid in (mating.parent_1_uid, mating.parent_2_uid)}
        for uid, player_details in details.evaluated.items():
            copies = set(player_details.elite_copy_uids)
            player_details.retained = uid in retained
            player_details.retained_elite_copy_uids = sorted(copies & retained)
            player_details.used_as_parent = uid in parents
            player_details.elite_copy_parent_uids = sorted(copies & parents)
        moves = [entry.total_moves for entry in details.evaluated.values()]
        gaps = [entry.score_gap for entry in details.evaluated.values()]
        details.summary = SelectionSummary(
            population_size=len(moves), stationary_count=sum(value == 0 for value in moves),
            score_gap_min=min(gaps), score_gap_mean=mean(gaps), score_gap_max=max(gaps),
            fitness_min=audit.min_fitness, fitness_mean=audit.mean_fitness,
            fitness_median=audit.median_fitness, fitness_max=audit.best_fitness,
            elite_copies_created=len(audit.elite_copies_added),
            elite_copies_retained=audit.next_gen_origin_counts[PlayerOrigin.ELITE_CLONE.value],
            fresh_created=len(audit.post_repopulate_fresh_uids),
            fresh_retained=audit.next_gen_origin_counts[PlayerOrigin.FRESH_RANDOM.value],
            offspring_created=offspring_count,
            offspring_retained=audit.next_gen_origin_counts[PlayerOrigin.OFFSPRING.value],
            mating_unique_sources=audit.mating_pool_unique_sources,
        )
        details.mating_pool_uids = audit.mating_pool_uids
        details.matings = audit.matings
        details.next_population = [
            PopulationMember(str(player.uid), player.origin, player.source_uid)
            for player in population
        ]
        with (self.run_dir / "selection_details.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(details.as_dict()) + "\n")
        with (self.run_dir / "ga_lineage.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(audit.as_dict()) + "\n")
