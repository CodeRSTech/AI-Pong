"""Population selection, crossover, and offspring replacement."""

import random
import uuid
from copy import deepcopy

from src.ga.player import IndividualPlayer
from src.ga.crossover import two_point_crossover
from src.ga.player_state import PlayerOrigin
from src.utils import logger

from .constants import MUTATION_PROBABILITY, MUTATION_SCALE
from .telemetry import GenerationTelemetry


def select_survivors(
    population: list[IndividualPlayer], elite_factor: float, telemetry: GenerationTelemetry | None,
) -> list[IndividualPlayer]:
    """Keep elite copies and probabilistically retain fitter members."""
    if not population:
        raise RuntimeError("Cannot select survivors from an empty population.")

    fittest = population[0]
    weakest = population[-1]
    num_elites = max(1, int(len(population) * elite_factor))
    elites = population[:num_elites]
    logger.info("Elite players chosen: {}", num_elites)
    max_score = fittest.get_fitness()
    min_score = weakest.get_fitness()
    score_range = max_score - min_score
    survivors = deepcopy(elites) + deepcopy(elites) + deepcopy(elites)
    for index, clone in enumerate(survivors):
        original = elites[index % num_elites]
        clone.uid = uuid.uuid4()
        clone.origin = PlayerOrigin.ELITE_CLONE.value
        clone.source_uid = str(original.uid)
        if telemetry is not None:
            telemetry.record_elite_copy(clone)

    retained = 0
    for rank, player in enumerate(population):
        player_score = player.get_fitness()
        favourable_factor = (player_score - min_score) / score_range if score_range > 0 else 0.1
        draw = random.random()
        selected = draw < favourable_factor
        logger.trace("Selection rank={} uid={} fitness={} probability={} draw={} retained={}.",
                     rank, player.uid, player_score, favourable_factor, draw, selected)
        if telemetry is not None:
            telemetry.record_selection(player, rank, favourable_factor, draw, selected, num_elites)
        if selected:
            retained += 1
            player.origin = PlayerOrigin.SURVIVOR.value
            player.source_uid = str(player.uid)
            survivors.append(player)

    if telemetry is not None:
        telemetry.record_cull(elites, len(population), retained, len(survivors))
    logger.debug("Selection retained {} players and created {} elite copies.",
                 retained, len(elites) * 3)
    return survivors


def refill_population(
    population: list[IndividualPlayer], population_size: int, telemetry: GenerationTelemetry | None,
) -> None:
    """Restore a population to its configured size in place."""
    logger.info("Repopulating population...")
    current_size = len(population)
    if current_size < population_size:
        for _ in range(population_size - current_size):
            player = IndividualPlayer()
            player.origin = PlayerOrigin.FRESH_RANDOM.value
            population.append(player)
            if telemetry is not None:
                telemetry.record_fresh(player)
    elif current_size > population_size:
        if telemetry is not None:
            telemetry.record_removals(population[population_size:], "repopulation", "population_limit")
        del population[population_size:]


def create_offspring(
    population: list[IndividualPlayer], population_size: int, crossover_rate: float,
    telemetry: GenerationTelemetry | None,
) -> list[IndividualPlayer]:
    """Create paired offspring from the top-ranked mating pool."""
    logger.info("Performing crossover...")
    num_to_mate = min(population_size, max(2, int(population_size * crossover_rate)))
    if num_to_mate % 2:
        num_to_mate += 1 if num_to_mate < population_size else -1

    mating_pool = population[:num_to_mate]
    random.shuffle(mating_pool)
    if telemetry is not None:
        telemetry.record_mating_pool(mating_pool)
    offsprings = []
    for index in range(0, len(mating_pool), 2):
        parent_1, parent_2 = mating_pool[index:index + 2]
        child_1 = two_point_crossover(parent_1, parent_2)
        child_2 = two_point_crossover(parent_2, parent_1)
        for child, first, second in ((child_1, parent_1, parent_2), (child_2, parent_2, parent_1)):
            child.origin = PlayerOrigin.OFFSPRING.value
            child.parent_1_uid = str(first.uid)
            child.parent_2_uid = str(second.uid)
        offsprings.extend((child_1, child_2))
        if telemetry is not None:
            telemetry.record_children(parent_1, parent_2, child_1, child_2)
    logger.debug("Number of offsprings: {}", len(offsprings))
    return offsprings


def replace_with_offspring(
    population: list[IndividualPlayer], offsprings: list[IndividualPlayer], population_size: int,
    telemetry: GenerationTelemetry | None,
) -> list[IndividualPlayer]:
    """Reset and mutate offspring, replacing the weakest population members."""
    for offspring in offsprings:
        offspring.reset_defaults()
        offspring.neural_net.mutate(mutation_scale=MUTATION_SCALE, mutation_probability=MUTATION_PROBABILITY)
    offspring = offsprings[:population_size]
    survivors = population[:population_size - len(offspring)]
    if telemetry is not None:
        telemetry.record_removals(population[len(survivors):], "offspring_replacement", "offspring_slots")
    return survivors + offspring
