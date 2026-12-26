# Configure and run training

Start with a small, finite run, then adjust the population, generation time,
and evaluation settings for the question you want to explore. Install the
project dependencies first (see the [quickstart](../quickstart.md)) and run
commands from the repository root. For example, in PowerShell:

```powershell
python -m src.train --population 20 --generations 1 --validation-games 2
```

This runs headlessly and prints a timestamped directory under `runs/`. Use
`python -m src.main` instead for a window. After training, find the files in
the [artifacts guide](artifacts.md) and assess a winner with
[validation and benchmarking](evaluation.md).

## Command reference

Both training commands accept the options below. Start by choosing
`--population`, `--generations`, and `--timeout` to bound the workload;
increase `--validation-games` when you need more evidence. Use `--help` for
the authoritative description and argument validation.

| Option | Default | Purpose |
|---|---:|---|
| `--population` | `200` | Individuals per generation; minimum 2. |
| `--generations` | unlimited | Stop after this many generations. |
| `--seed` | `334` | Seed Python, NumPy, and PyTorch. |
| `--timeout` | `12` | Positive generation duration in normal-time seconds. |
| `--output-dir` | `runs` | Root for timestamped run directories. |
| `--fps` | `144` | Base update rate. |
| `--speed` | `2.5` | Update-rate and paddle speed multiplier. |
| `--steps-per-frame` | `15` | Normal-time ticks per rendered update. |
| `--torch-threads` | `1` | PyTorch CPU intra-op threads. |
| `--validation-games` | `2` | Fresh scenarios per tested player per generation. |
| `--difficulty` | `7.5` | Serve and CPU difficulty from 0 to 10. |
| `--fitness` | `score-priority` | Select `score-priority` or `legacy`. |
| `--no-verbose-logs` | off | Disable per-individual and GA lineage artifacts. |

Rendered training additionally accepts `--no-sound`. The tester accepts
`--checkpoint`, `--runs-dir`, `--difficulty`, `--paddle-width`, and `--no-sound`; see
`python -m src.tester --help`.

!!! warning "Checkpoint compatibility"
    Current Python training produces three-output checkpoints. Older
    two-output and 7 → 10 → 5 → 3 Python checkpoints require matching code
    or retraining; the browser demo intentionally uses its separate legacy
    model. Checkpoints cannot resume an evolution run.

## Generation timeout

Each generation has a normal-time budget. The default `TIME_OUT` in
`src/variables.py` is 12 seconds; increase `--timeout` if players need more
time to rally and score. Training commands require a finite positive timeout.
An interactive `Game` can instead use `-1` for no timeout.

## Population size

The initial population defaults to 200. Choose a smaller or larger population
with, for example, `python -m src.train --population 100`. Larger populations
explore more candidate networks per generation but require more computation
and memory. This example runs until stopped; the GA restores the target size
between generations.

## Mutation and selection

Mutation and selection settings are code constants, not CLI options. For
each run, `settings.json` records the seed and settings, `metrics.csv` has
one training row per generation, and `validation.csv` and
`validation_scenarios.jsonl` contain validation summaries and scenarios.

??? info "Current mutation and selection constants"
    Offspring use a mutation scale of `0.2` and a per-parameter mutation
    probability of `0.1`, defined in `src/ga/ga_core/constants.py`. The
    elite factor (`0.1`) and crossover rate (`0.4`) are defined in
    `src/ga/ga_core/algorithm.py`.

## Fitness function

Both training commands offer two selectable [fitness functions](../fitness.md):
`--fitness score-priority` is the default; pass `--fitness legacy` to select
the previous formula. Run settings record the choice. The score-priority
variant is the current default, but its performance improvement is not yet
established. For example, this starts a separate 50-generation run and prints
its output directory:

```powershell
python -m src.train --population 250 --generations 50 --fitness score-priority
```

## Update rate, speed, and simulation steps

The timeout is a **normal-time** budget, not a wall-clock deadline or a fixed
number of physical steps. Rendered training, headless training, and tester
playback use the same fixed normal-time delta. A slow rendered window therefore
takes longer in wall-clock time rather than changing the tick budget.

Shallow trajectories receive extra physical steps, independently per zone.
Zones share the same timeout budget but can have different numbers of
decisions and scoring opportunities. Fast-forward can increase computation and
wall-clock runtime even as it reduces normal time spent waiting for shallow
rallies. Headless progress reports appear every tenth of each generation and
include measured normal-time ticks per second.

Historical timing changes and differing [fitness variants](../fitness.md)
affect run comparability. `settings.json` records fast-forward and fitness
policies; benchmark provenance records training and evaluation policies. See
the [network guide](../architecture/neural-network.md) for checkpoint
compatibility.

??? info "How timing settings determine the tick rate"
    `FPS` is the base update rate. `SPEED` multiplies the Arcade update rate
    and also affects paddle movement in each play zone. `STEPS_PER_FRAME`
    defaults to 15 and determines the normal-time ticks per Arcade update.
    The approximate tick rate per normal-time second is
    `FPS × SPEED × STEPS_PER_FRAME`; the per-tick increment is scaled to keep
    `TIME_OUT` a normal-time budget.

    Near-horizontal trajectories can receive up to 5× as many physical
    steps; see [simulation rules](../architecture/simulation-rendering.md).
    `--torch-threads` controls PyTorch CPU intra-op parallelism and defaults
    to one thread for these small batched networks.

Rendered training and tester playback use synthesized paddle-hit, wall-bounce,
and scoring sounds by default. Use `--no-sound` to mute either; headless
training does not initialize or play sounds. Press **N** in either rendered
window to hide or show the dashboard; it starts visible and the setting
persists across training and validation in that window. In the tester,
press **S** to hide or show the translucent centered score; dashboard statistics
remain visible when the court score is hidden.

??? info "What the dashboard reports"
    The panel shows the displayed player's live score, hits, AI total and
    left/right movement counts, CPU movement count, and current and best hit
    and win streaks. During validation these belong to the displayed
    validation player, not the population. Movement counts reflect actual
    position changes, not attempted moves.

    The progress bar shows simulated time against the current game's timeout,
    not wall time. It resets for each validation scenario and labels selection
    and other untimed phases without a percentage; unlimited playback also
    has no percentage. Hiding the panel narrows the window to the unchanged
    court and skips dashboard drawing and display-only inference.

## Rendered generation lifecycle

`python -m src.main` keeps one Arcade window open while it moves through
generation gameplay, training fitness, pooled validation, checkpointing,
selection, and reproduction. The window shows the
current generation and phase; during validation it also shows scenario
progress, the live score, and the accumulated win/loss/tie record. Closing the
window interrupts the run without launching another generation. A finite
`--generations` limit leaves the window open with a completion status.
During pooled validation, the window displays the first training-ranked
candidate; the player number, live score and record refer to that candidate.

Validation advances in fixed-delta batches so the rendered suite uses the same
scenario setup, timing, and metrics as headless validation without blocking
Arcade's event loop for the entire suite. All configured scenarios are played
visibly in rendered runs, so the between-generation portion takes longer than
headless validation.

### Saving and assessing a rendered run

Start a fresh **rendered** run with `python -m src.main`, for example:

```powershell
python -m src.main --population 200 --generations 30 --seed 456457 --timeout 25 --output-dir runs
```

The window displays gameplay and validation, and the terminal prints the
timestamped run directory. When the configured generation limit is reached,
the window remains open with a completion status; close it before analyzing
files.

You can close it earlier or omit `--generations` for an unbounded run.
Closing during gameplay or validation leaves the current generation
incomplete. New checkpoints and metrics are saved after validation finishes.

After the window **and training process have stopped**, evaluate only the
fully validated prefix with a different seed and a new output directory:

```powershell
python -m scripts.benchmark_training --run-dir "runs\<timestamp>" --output-dir "runs\rendered-report" --rendered-prefix --seed 10001 --games 20
```

`--rendered-prefix` is an explicit confirmation that the source run is no
longer active; it does not stop or lock the training process. The helper
checks for changes during evaluation, but cannot prove a process is stopped.
It checks metrics, validation summaries, scenario counts and checkpoints;
malformed or inconsistent data fail instead of being silently skipped.

The report gives configured and fully validated generation counts. For older
runs it also excludes at most one generation whose metrics were written
before validation finished.
A run with no fully validated generation cannot yet be assessed. The report's
`complete.json` means **the evaluation finished**, not that training reached
its configured limit; `provenance.json` records that source completion is
unverified. `summary.txt`, the CSV and the graphs make the results easier to
review and document. Raw inputs remain in the original run folder.

Evaluation itself is headless and uses fixed normal-time ticks. Rendered
training also uses fixed normal-time ticks; identical settings and seeds do
not by themselves guarantee equivalence across environments. For a manually
selected generation, use `checkpoints\p0gen<N>.pt` rather than assuming
`elite_model.pt` is the best model. The [homepage demo](../web-demo.md) currently
uses a legacy two-output model and cannot export these new checkpoints.
The [benchmark findings](../benchmark-report.md) show how to explain results and
limitations without overstating them.

## Command-line examples

From the repository root in PowerShell, these commands start separate runs;
each prints its timestamped output directory. The second and third run until
stopped; the third opens a rendered window.

```powershell
python -m src.train --population 100 --generations 50 --seed 12
python -m src.train --timeout 30 --output-dir D:\training-runs
python -m src.main --fps 60 --speed 1.5 --steps-per-frame 4
```

