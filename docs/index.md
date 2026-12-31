# Watch a population learn to play Pong

<img class="landing-logo" src="logo/wide-logo.svg" alt="AI Pong — Evolutionary Algorithms">

In Pong, a missed return gives your opponent a point. AI-Pong starts with
a population of neural networks that each control a paddle against the CPU.
Every player gets its own court and the same three choices: move left,
stay still or move right.

The players learn across generations. After a timed game, the highest-ranked
players face a shared set of validation scenarios. The results help decide
which networks to keep and which to combine to make new players.

Watch one court in the Arcade window to see how a network makes a move, or
train without a window and replay the saved winner later.

!!! note "An experiment, not a promise"
    Training does not guarantee a strong player. The displayed game is one
    representative of the population, not necessarily its best player.

## Your first steps

1. **[Run your first generation](quickstart.md).** Set up Python, start a
   small rendered run, and find the files it creates.
2. **[Follow a training run](first-training-run.md).** Meet the generation
   loop, try a short headless run, and learn what its results do—and do not—say.
3. **[Explore how it works](architecture/index.md).** Follow observations
   through the network, the simulation, and the genetic algorithm.

## Find your own path

| I want to… | Start here |
|---|---|
| Watch without installing Python | [Try the homepage demo](https://coderstech.github.io/AI-Pong/). It uses a separate legacy model and does not train. |
| Change a run or understand its files | [Training guide](training.md) |
| Understand how players are scored | [Fitness functions](fitness.md) |
| Change the code or contribute | [Development setup](development/development.md) |
| Look up a Python component | [API reference](reference/api/index.md) |
| Upgrade or check compatibility | [2.3.0 release notes](releases/2.3.0.md) |

Looking for something else? The [documentation map](docs-overview.md) points
to the rest of the site.
