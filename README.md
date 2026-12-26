# AI-Pong

[![CI](https://github.com/CodeRSTech/AI-Pong/actions/workflows/ci.yml/badge.svg)](https://github.com/CodeRSTech/AI-Pong/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/github/license/CodeRSTech/AI-Pong)](LICENSE)

AI-Pong uses a genetic algorithm to evolve neural networks that play Pong. Each generation evaluates a population in parallel with batched PyTorch inference; Arcade displays the current population's representative game and network.

**Documentation:** [AI-Pong homepage](https://coderstech.github.io/AI-Pong/) | [Read the AI-Pong docs](https://coderstech.github.io/AI-Pong/docs/) | [Compatibility and migration](docs/releases/2.3.0.md)

![AI-Pong demo](assets/demo.gif)

The recording predates the current three-output policy.

## How it works

Each candidate AI is a fully connected **7 → 10 → 8 → 3** neural network:
seven normalized game observations enter two hidden layers, and independently
thresholded Left, Stay, and Right outputs control the paddle. Stay overrides
movement; otherwise conflicting or absent direction outputs leave it still.
Python checkpoints and population snapshots with different shapes require
matching code or retraining. The homepage browser demo temporarily retains its
[legacy two-output model](docs/web-demo.md).
The network uses
PyTorch; NumPy provides observation and batch-input arrays. Arcade supplies
the 2D window, event loop, and rendering, while headless training uses the
same simulation without opening a window.

After each generation, the genetic algorithm ranks players by fitness,
retains and probabilistically selects survivors, crosses pairs of parents,
then mutates offspring to form the next population. The current two-point
crossover swaps a contiguous interval of neurons and associated weights and
biases between parents, producing reciprocal children; the
[architecture guide](docs/architecture/genetic-algorithm.md#selection-crossover-and-mutation)
explains the details and shows the crossover schematic. The
[fitness guide](docs/fitness.md) describes how candidate players are scored.

![Diagram of the current neural network, generated from the model definition.](docs/images/neural-network.svg)

The [architecture guide](docs/architecture/genetic-algorithm.md) includes a source-driven
crossover diagram. Regenerate both diagrams from the repository root with
`python -m scripts.generate_diagrams`.

The animation scenes share a terminal-inspired palette and grid treatment:
near-black background, charcoal cards, subtle borders, and cyan/green
highlights. Crossover parent ownership uses cyan for Parent A and green for
Parent B. Signed activations in **every** network animation, and signed
checkpoint weights, retain blue for positive and pink/coral for negative;
zero is neutral. These meanings are separate from the cyan/green donor palette.

### Source-driven gameplay animation modules

Three Manim scene definitions are intended to explain a **single recorded
decision**: gameplay state to the seven normalized observations; those observations
through the actual network and sigmoid action thresholds; and the selected
action through paddle movement and following simulation states. The definitions
use the same trace and decision index. The trace includes the selected
checkpoint's SHA-256, network weights/biases once, each decision's state,
observations, activations, actions, and post-step state.

Capture only from an explicitly supplied checkpoint; this command does not
search `runs/`, select a changing elite, or substitute a fresh random model:
replace the example paths with an existing compatible checkpoint, an output
path, and, if supplied, a validation JSON file.

```powershell
python -m scripts.capture_gameplay_trace --checkpoint D:\models\selected-generation.pt --seed 42 --steps 90 --run-id selected-run --generation 12 --validation-json D:\animation-work\validation-summary.json --output D:\animation-work\gameplay-trace.json
```

`--validation-json` is optional and must contain a JSON object. If run,
generation, or validation provenance is unavailable, it is recorded as
`unknown`; the checkpoint hash and capture settings are still recorded. The
trace step delta defaults to the rendered game's configured timing and can be
overridden with `--step-delta`. Capture is bounded to 1–1000 decisions, uses
`Game.step_physical` without fast-forward scheduling, and restores Python,
NumPy, and PyTorch RNG state after recording.
Single-network cached outputs are checked against batched gameplay inference.

The repository does not yet include a scene-rendering CLI. Trace capture and
scene definitions are available; rendering and publishing the three clips
remain future work.

Use an explicit checkpoint copy and inspect preview frames before choosing a
decision or publishing media. The example is presentation selection, not a
reliability evaluation. A suitable trained demonstration is not assumed imminent:
the reported two-hour run still scored below the CPU. Training time does not
guarantee a strong or optimal player. The tooling is ready, but the three
trained-game clips and their embedded assets remain deferred. Follow the
[future checkpoint-to-animation workflow](docs/architecture/animation-pipeline.md#future-checkpoint-to-animation-workflow)
when a model and its evaluation evidence are available; it covers preservation,
provenance, capture settings, preview review and final rendering.
Temporary seeded checkpoints
are suitable for tests and local layout previews only; they are not trained
gameplay and must not be published as such.

### Planned combined decision-cycle animation

A future combined clip will compose the three modules using the **same
checkpoint, trace, and selected decision**. It will establish the recorded
court state; freeze the simulation while deriving and labeling observations;
move those exact inputs into the network; reveal actual layer activations and
sigmoid thresholds; apply the recorded action; then resume the next recorded
`Game.step` and repeat. An end-to-end timeline will label simulation-step
numbers and distinguish actual simulation steps from the longer visual
explanation pauses. It will not splice states from unrelated episodes into a
fictional causal chain. This combined clip is planned, not delivered.

### Planned generation-lifecycle animation

A separate future clip will explain one recorded training generation in source
order: initial population creation; one play zone per individual; batched
inference during parallel evaluation; fitness components and ranking; fresh
pooled validation and its selection bonus; checkpoint and metrics writes;
elite duplication and probabilistic selection;
population restoration; mating-pool construction; independent crossover cuts;
offspring mutation and replacement; and the next generation. Recorded
run/generation artifacts will supply displayed numbers; purely conceptual
transitions will be labeled as such.

The lifecycle must distinguish the generation's fitness winner, validation
achievement, the gameplay representative shown in the rendered window, and a
best-ever model (which the current implementation does not maintain). It must
not imply that validation success stops training or that the displayed player
is necessarily the fitness winner. This lifecycle animation is planned, not
delivered.

**Source-driven explanations:** see the
[network guide](docs/architecture/neural-network.md) and
[crossover guide](docs/architecture/genetic-algorithm.md) for generated
static diagrams. See the [animation pipeline](docs/architecture/animation-pipeline.md)
for available trace capture and planned rendering.

<!-- Image placeholders: replace these notes with captured assets when available. -->
> **Gameplay screenshot placeholder:** Add a capture of the rendered court during training.
>
> **Network panel screenshot placeholder:** Add a close view of the live network visualization.

## Quick start

Requires Python 3.10 or newer. From the repository root:

```bash
python -m venv .venv
```

Activate the virtual environment (`.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS/Linux), then install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run the rendered genetic algorithm:

```bash
python -m src.main
```

Rendered games use synthesized paddle-hit, wall-bounce, and scoring sounds by default. Disable audio with `python -m src.main --no-sound` or `python -m src.tester --no-sound`; headless training remains silent.

In rendered training and tester playback, press **N** to hide or show the player dashboard. It is visible by default and includes the network, live player statistics, and timed-game progress; hiding it narrows the window to the court and skips dashboard drawing and its extra inference.

Run headless training with periodic progress output:

```bash
python -m src.train
```

Both commands train continuously until interrupted by `Ctrl+C`; use `--generations` to set a limit. Each generation tests its top 10% on 2 fresh scenarios per player by default; use `--validation-games 20` for a larger suite. Validation contributes a bounded bonus to selection fitness. The rendered runner shows a green border once the selected player wins at least 95% of scenarios and shuts out the CPU in at least 90%; training continues after that target is reached. With only 2 scenarios, both must be wins and CPU shutouts; this small sample is not strong evidence of general reliability.

For a more informative reliability assessment, evaluate checkpoints on a separately seeded [benchmark](docs/training/evaluation.md#headless-learning-benchmark). Training validation influences selection and is not an independent holdout.

To watch a saved elite model, run:

```bash
python -m src.tester
```

Each run creates a timestamped folder under `runs/` containing settings, per-generation metrics, validation results, and checkpoints. Two [fitness functions](docs/fitness.md) are available: `--fitness score-priority` (default) and `--fitness legacy` (previous formula). The run settings record the selected function. Use `python -m src.train --help` or `python -m src.main --help` to see CLI options. `python -m src.tester` loads the latest run's elite; use `--checkpoint` to select a specific model.

The saved elite is overwritten with each generation's fitness winner before
validation; it is not a best-ever model, guaranteed to meet the validation
target, or a resumable training checkpoint. Every invocation starts a fresh
population. See the [2.0.0 release notes](docs/releases/2.0.0.md) for migration
details and the [training guide](docs/training/artifacts.md#checkpoints) for current
artifact schemas and save timing.

To collect a fixed-suite learning curve, train locally with `python -m
src.train`, then evaluate a completed compatible run with `python -m
scripts.benchmark_training`. The hosted **Headless benchmark** workflow was
removed to avoid accidental billing; local evaluation remains available. See
the [benchmark guide](docs/training/evaluation.md#headless-learning-benchmark) for commands,
required inputs, and interpretation limits.
The [benchmark findings](docs/benchmark-report.md) describe the first cloud
run, short checkpoint diagnostics, and potential improvements.

## Configuration

Defaults in `src/variables.py`:

| Setting           | Default | Description                                                                         |
|-------------------|--------:|-------------------------------------------------------------------------------------|
| `WIDTH`           |   `476` | Width of the play area, in pixels.                                                  |
| `HEIGHT`          |   `500` | Height of the play area, in pixels.                                                 |
| `PADDLE_WIDTH`    |    `80` | Width of both paddles in training, validation, and tester playback, in pixels.     |
| `DIFFICULTY`      |   `7.5` | Serve difficulty from 0 to 10; higher values reserve less ideal reaction time.     |
| `FPS`             |   `144` | Base Arcade update rate; multiplied by `SPEED` to determine the window update rate. |
| `TIME_OUT`        |    `12` | Generation duration in seconds. Use `-1` for an unbounded interactive game.         |
| `SPEED`           |   `2.5` | Update-rate and paddle movement speed multiplier.                                   |
| `STEPS_PER_FRAME` |    `15` | Simulation steps evaluated on each Arcade update.                                   |
| `PANEL_WIDTH`     |   `640` | Width of the neural-network visualization panel.                                    |

The approximate simulation workload is `FPS × SPEED × STEPS_PER_FRAME` steps per second; the per-step time increment keeps the timeout in elapsed seconds. Population size, generations, seed, timeout, and timing values can be set from either CLI; see `python -m src.train --help`. The tester restores saved simulation settings when available; `--difficulty` overrides the saved difficulty. At the default 7.5, the requested ideal reaction slack is 25%; court geometry may reduce it. This idealized reachability is not a guarantee of actual gameplay or shutouts. See [serve geometry](docs/training/evaluation.md#serve-geometry-and-reachability) for the scale and limitations. Validation randomizes positions and ball direction and game duration (6–18 seconds), but uses the same configured paddle width as training. The GA's elite/crossover rates are defined in `src/ga/ga_core/algorithm.py` and mutation settings in `src/ga/ga_core/constants.py`.

## FAQ

**Scores stop improving. What should I try?**

Increase `TIME_OUT` in `src/variables.py` to give each generation more time to play. Training behavior can also vary with the initial population and random seed.

**Where are my training runs saved?**

Each run is saved under `runs/<timestamp>/`, including `settings.json`, `metrics.csv`, the elite checkpoint, and top generation checkpoints. Use `python -m src.tester` to watch the newest elite.

**How do I run the tests?**

Install the development extras with `python -m pip install -e ".[dev]"`, then run `pytest`.

## Feature tracker

| Feature                                                                   | Status          |
|---------------------------------------------------------------------------|-----------------|
| Batched population inference and neural-network visualization             | Available       |
| High-contrast Arcade court, distinct paddles, and ball visibility effects | Available       |
| Generated paddle-hit, wall-bounce, and scoring sounds in rendered play    | Available       |
| Per-run folders with settings, metrics, validation, and checkpoints       | Available       |
| Randomized elite validation and ongoing-training success indicator        | Available       |
| Headless fixed-scenario benchmark and downloadable learning curves         | Available       |
| Gameplay demo GIF                                                         | Available       |

The existing demo GIF predates the current three-output policy.

## Website and documentation publishing

The repository's GitHub Pages workflow publishes the project homepage at
<https://coderstech.github.io/AI-Pong/> and the documentation site at
<https://coderstech.github.io/AI-Pong/docs/>. On pushes to `main` or manual
dispatch, it builds the docs into `site/docs/`, adds the root `index.html`, and
deploys both as one Pages artifact.

Before the first deployment, configure **Settings → Pages → Build and
deployment → Source** to **GitHub Actions**. No cross-repository token is
needed.

To preview the docs locally with Python 3.11 or newer, install the docs
dependencies and serve the site from the repository root:

```bash
python -m pip install -r requirements-docs.txt
python -m scripts.zensical_docs serve
```

The preview watches documentation and Python source changes. The existing
`python -m mkdocs serve` command remains available as a fallback, including on
Python 3.10.

Manual deployment builds only when dispatched from the `main` branch.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, tests, and pull-request guidance. Report bugs or request features using the [repository issue templates](https://github.com/CodeRSTech/AI-Pong/issues/new/choose).
