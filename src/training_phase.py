"""Labels displayed for the stages of rendered training."""

from enum import Enum


class TrainingPhase(str, Enum):
    """Names used by the training overlay and progress display."""

    STANDALONE = "Gameplay"
    GAMEPLAY = "Generation gameplay"
    FITNESS = "Training fitness"
    VALIDATION = "Pool validation"
    SELECTION = "Selection"
    CROSSOVER = "Crossover"
    MUTATION = "Mutation"
    COMPLETE = "Training complete"
