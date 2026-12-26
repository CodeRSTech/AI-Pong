# Architecture: from a Pong game to a population

Imagine watching the ball approach a paddle. The player has to decide whether
to move left, stay, or move right. AI-Pong repeats that decision across a
population of players, then uses their results to build another generation.

This page follows that journey. You do not need to understand the source code
to start; the links at each stop lead to the details.

## One decision

For each player, the game turns the current court state into seven normalized
observations: information about the ball and paddles, including ball velocity.
The player's neural network uses those observations to produce three signals.
The effective action moves the paddle—or leaves it where it is—and the game
advances its physics.

```mermaid
flowchart LR
    A[Court state] --> B[Seven observations]
    B --> C[Player's neural network]
    C --> D[Left, stay, or right]
    D --> E[Paddle and ball update]
    E --> A
```

The signals are independently thresholded, not a vote for one action. Stay
overrides the directions; otherwise conflicting or absent direction signals
also leave the paddle still. The [neural network guide](neural-network.md)
shows the network, inputs and action rules in detail.

## Many games at once

Each player has its own game area, or *play zone*. AI-Pong gathers observations
from active zones and evaluates their networks together in a batch; the
players still have separate networks and choose actions for their own games.
The simulation then advances each zone.

Rendered training shows one representative game and its dashboard, while the
rest of the population continues playing. That representative is a display
choice, not a promise that it is the fitness winner. Headless training uses
the same simulation without a game window. See
[simulation and rendering](simulation-rendering.md) for scheduling, physics
and display details.

## Evolution loop

When the generation's time budget ends, the games give way to a different
question: which players should influence the next generation?

1. **Score and rank.** Calculate each player's fitness from its gameplay
   results. Fitness is a selection score, not a win rate.
2. **Validate and save.** Test the top 10% on fresh scenarios and add a
   bounded bonus for wins and shutouts. Save the combined-fitness winner;
   it is not necessarily the best player across all generations.
3. **Make the next population.** Select survivors, combine parent networks
   through crossover, and mutate offspring. The new population plays another
   generation.

Validation affects selection but does not stop training. The default two
scenarios are quick feedback, not strong evidence of reliability; use a
separately seeded benchmark for assessment. A finite run finishes after its requested number of
generations; otherwise the cycle continues until interrupted.

The [fitness guide](../fitness.md) explains scoring, and
[selection, crossover and mutation](genetic-algorithm.md) follows reproduction
in detail. To run the cycle yourself, start with the
[first training walkthrough](../first-training-run.md).

??? info "Where does this happen in the code?"
    `Game` in `src/game.py` owns play zones and batches their observations
    and actions. `GeneticAlgorithm` in `src/ga/ga_core/algorithm.py` manages
    the population lifecycle, while `src/presentation.py` owns the Arcade
    window and dashboard. The `src.ga.ga_core` package separates rendered
    lifecycle, evolution, telemetry, and artifact-writing responsibilities.

    Rendered training advances through bounded lifecycle updates in one
    window. Closing it cancels an in-progress validation and prevents another
    generation from starting. Headless training runs synchronously without a
    window.

    `GeneticAlgorithm` remains importable from both `src.ga` and
    `src.ga.ga_core`. Crossover helpers live in `src.ga.crossover`; their
    former `src.utils.functions` imports remain available.

## Python state migration

??? info "For callers migrating from dictionary-based state"
    Player scores, fitness details and validation results use typed records
    rather than dictionaries. For example, use `player.scores.player` instead
    of `player.scores["Player"]`, and `result.win_rate` or
    `result.scenarios[0].player_score` for validation results. Fitness
    records are available after fitness is calculated. Use `as_dict()` when
    the existing serialized field names are needed.

    Stored run artifacts, weight checkpoints, and version-one population
    snapshot records retain their existing formats; loading a population
    snapshot returns typed player state. Population snapshots are not a
    training-resume feature.

## Explore further

- [Neural network](neural-network.md): the model and its inputs and actions.
- [Genetic algorithm](genetic-algorithm.md): how networks produce offspring.
- [Simulation and rendering](simulation-rendering.md): games, physics and
  the dashboard.
- [Animation pipeline](animation-pipeline.md): generated diagrams and the
  available trace tooling for planned animations.
