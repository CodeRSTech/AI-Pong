# Watch a population learn to play Pong

<img class="landing-logo" src="logo/wide-logo.svg" alt="AI Pong — Evolutionary Algorithms">

!!! tip "Quick introduction"
    Most people know Pong from an inbuilt TV Game, DxBall or any other similar game. There are usually two players, each controlling a paddle to hit a ball back and forth. If a player misses, the other scores a point.
    ![img.png](img.png)

Imagine starting with a room full of Pong players who have never seen the game.
Each player has a small neural network that decides how to move its paddle.
After a generation of games, AI-Pong scores the players and uses selection,
crossover, and mutation to create the next population. Then the games begin
again.

You can watch one game as the population trains, or run the same simulation
without a window. Either way, the interesting part is not just the score:
it's seeing how a population of different strategies changes over time.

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
