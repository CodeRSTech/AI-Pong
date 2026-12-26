# Follow your first training run

Your first generation has finished. What actually happened while you watched
that one game?

Each player in the population had its own game and neural network. AI-Pong
simulated those games together, scored the players, saved the fitness winner,
and tested that winner in fresh scenarios. For another generation, selection,
crossover, and mutation produce the next population. The cycle then repeats.

```mermaid
flowchart LR
    A[Population plays] --> B[Score and rank]
    B --> C[Save fitness winner]
    C --> D[Validate in fresh games]
    D --> E[Select and reproduce]
    E --> A
```

Validation reports how the winner did; it does not change selection or stop
training. With a finite generation limit, the run stops after the requested
number of generations instead of beginning another one.

## Try two generations in the terminal

From the project directory, with the environment from the
[quickstart](quickstart.md) active, run:

```console
python -m src.train --population 20 --generations 2 --validation-games 2
```

This time there is no window. The terminal prints the new run directory and
periodic progress for each generation; the process exits after the second
generation's validation and reproduction complete. The same simulation is used for
headless and rendered training, though timing and environments can affect
comparisons.

Want to watch instead? Replace `src.train` with `src.main`. Rendered validation
plays the scenarios visibly, and the window stays open at completion until you
close it. Omitting `--generations` makes either training command continue
until interrupted.

## Read the run folder

Find the timestamped `runs/` directory printed by the command. These files
give you different views of the run:

| File | What it tells you |
|---|---|
| `settings.json` | The run's configuration, including its seed and population size. |
| `metrics.csv` | Fitness and game statistics for each ranked generation. |
| `validation.csv` | Wins, losses, ties, and other summary results for each completed validation suite. |
| `validation_pool.jsonl` | Results and selection bonuses for every tested candidate. |
| `elite_model.pt` | The most recently checkpointed generation's fitness winner. |
| `checkpoints/` | Per-generation files for the top-ranked players. |

The checkpoint and metrics are written after pooled validation. An
interrupted suite does not produce a new generation checkpoint. The elite
file is overwritten each generation; it is not a best-ever model or a
training-resume file.

## Read the results with care

Two validation games help you check that the pipeline works, but they are too
few to establish that a player is reliable. A win in both can be encouraging;
it is not proof that the next games will go as well. Likewise, fitness is a
selection score, not a win rate. Even a longer run does not guarantee a
strong player.

For a more informative independent assessment, use a separately seeded
benchmark. Larger training validation suites take longer and also affect
breeding. The
[training guide](training/evaluation.md#validation-target) explains the validation
target and its limits.

## Where to go next

- [Training guide](training.md): tune a run, inspect telemetry, and evaluate
  checkpoints on a fixed suite.
- [Architecture](architecture/index.md): follow the network, simulation, and
  evolution loop in more detail.
- [Fitness functions](fitness.md): see how a generation's players are scored.
