# Training tips

## Generation timeout

`TIME_OUT` in `src/variables.py` defaults to 12 seconds per generation. Increase it if players need more time to rally and score. `-1` means no timeout for an interactive `Game`; training commands require a finite positive timeout.

## Population size

The initial population size defaults to 200. Choose another size with `python -m src.train --population 100`. A larger population explores more candidate networks per generation but requires more computation and memory. The GA restores this target size between generations.

## Mutation and selection

Mutation settings are currently code constants rather than CLI options: offspring use a mutation scale of `0.2`, and each parameter has the network's default mutation probability of `0.1`. The GA's elite factor (`0.1`) and crossover rate (`0.4`) are in `src/ga/ga_core.py`. Each run records its seed and settings in `settings.json`, one training row per generation in `metrics.csv`, and validation summaries/scenarios in `validation.csv` and `validation_scenarios.jsonl`.

## Update rate, speed, and simulation steps

`FPS` is the base update rate; `SPEED` multiplies the Arcade update rate and is also passed to play zones to affect paddle movement. `STEPS_PER_FRAME` (default 15) determines the number of normal-time ticks evaluated on each Arcade update. The approximate tick rate is `FPS × SPEED × STEPS_PER_FRAME` per normal-time second. The per-tick time increment is scaled so `TIME_OUT` remains a normal-time budget, not a number of physical steps.

Shallow trajectories receive independent extra physical steps, up to 5× near horizontal; see [simulation rules](architecture/simulation-rendering.md). Each zone has the same timeout budget but may get a different number of decisions and scoring opportunities. This changes fitness and prevents direct comparison with runs before fast-forward. `settings.json` records the policy; benchmark provenance records both the training and evaluation policies and warns when they differ. Existing checkpoints still load.

Headless runs report progress every tenth of each generation, including measured normal-time ticks per second. Fast-forward may increase computation and wall-clock runtime even though it reduces the normal-time budget spent waiting for shallow rallies. `--torch-threads` controls PyTorch's CPU intra-op parallelism and defaults to one thread for these small batched networks.

Rendered `src.main` training and `src.tester` playback use synthesized paddle-hit, wall-bounce, and scoring sounds by default. Use `--no-sound` to mute either rendered command. Headless training does not initialize or play sounds.

## Rendered generation lifecycle

`python -m src.main` keeps one Arcade window open while it moves through
generation gameplay, fitness and checkpointing, the elite's configured visible
validation scenarios, selection, and reproduction. The window shows the
current generation and phase; during validation it also shows scenario
progress, the live score, and the accumulated win/loss/tie record. Closing the
window interrupts the run without launching another generation. A finite
`--generations` limit leaves the window open with a completion status.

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

The window displays gameplay and validation. When the configured generation
limit is reached, it remains open with a completion status; close it before
analyzing files. You can also close it earlier. The terminal prints the
timestamped run directory. `--generations` may be omitted for an unbounded
run, but closing during gameplay or validation leaves the current generation
incomplete. Checkpoints and metrics are saved before validation; a checkpoint
alone does not mean that generation's validation finished.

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
It reports the configured and fully validated generation counts and excludes
at most one generation whose metrics were written before validation finished.
A run with no fully validated generation cannot yet be assessed. A report's
`complete.json` means **the evaluation finished**, not that training reached
its configured limit; `provenance.json` records that source completion is
unverified. `summary.txt`, the CSV and the graphs make the results easier to
review and document. Raw inputs remain in the original run folder.

Evaluation itself is headless and uses fixed normal-time ticks. The *training*
run remains rendered: its gameplay steps use frame deltas and may differ with
display timing or system load. Even identical settings and seeds do not make a
rendered training run equivalent to a cloud headless run. For a manually
selected generation, use `checkpoints\p0gen<N>.pt` rather than assuming
`elite_model.pt` is the best model; see [homepage export](web-demo.md#export-a-new-checkpoint).
The [benchmark findings](benchmark-report.md) show how to explain results and
limitations without overstating them.

## Checkpoints

Each training run creates a timestamped subdirectory under `runs/` (or the path specified with `--output-dir`). It contains `settings.json`, `metrics.csv`, `validation.csv`, `validation_scenarios.jsonl`, `elite_model.pt`, and top-player checkpoints under `checkpoints/`. Metrics and the generation checkpoints, including `elite_model.pt`, are saved after fitness ranking and before validation. The elite file is overwritten each generation with that generation's fitness winner; it is not the best-ever model and may not pass validation. Validation records are appended after the entire scenario suite finishes. See the [1.4.0 release notes](releases/1.4.0.md) for exact fields and timing.

Run `python -m src.tester` to load the newest run directory containing an elite checkpoint, or specify a file with `python -m src.tester --checkpoint path\to\model.pt`. The viewer also accepts `--runs-dir` to change the default search root (`runs`). Existing checkpoints are not used to resume evolution: each training invocation creates a fresh population and a new run directory.

## Validation target

**Recommended:** use `--validation-games 20` or a higher count when assessing an elite's reliability. The default of 2 is intended for quick developmental feedback; a green indicator from such a small suite is not a robust assessment. Larger suites take longer, especially when rendered, and still do not guarantee performance on every possible scenario.

```console
python -m src.main --validation-games 20
python -m src.train --validation-games 20
```

Every generation's elite is tested in 2 fresh scenarios by default in both training modes. Use `--validation-games 20` (or another positive count) for a larger suite. Ball and paddle positions and ball direction vary, and game duration ranges from 6–18 seconds. Both paddles use the same `PADDLE_WIDTH` setting as training and tester playback (80 pixels by default); edit `src/variables.py` to change it. The target remains at least 95% wins and 90% CPU shutouts. With 2 games, both must be wins and CPU shutouts, and the small sample provides limited evidence of reliability. Reaching the target is recorded and shown in green in the rendered `src.main` window; validation is informational and does not affect fitness ranking or selection.

Earlier versions randomized paddle width from 50–120 pixels. Removing that draw also changes the other scenario values produced for the same seed, so results from the earlier validation policy are not directly comparable. New run settings and scenario records contain the actual width. Benchmarking uses the width recorded in the source run, or the historical 80-pixel training default for older settings without a width.

## Headless learning benchmark

The manually dispatched **Headless benchmark** GitHub Actions workflow trains
one seeded population on a CPU runner and evaluates each generation's saved
fitness winner against the same separately seeded scenarios. Open the
repository's **Actions** tab, choose **Headless benchmark**, select **Run
workflow**, and enter the run parameters. The evaluation seed must differ from
the training seed modulo `2**32`. The workflow defaults to five generations,
20 individuals, and 20 benchmark games per generation; adjust these values for
the desired evidence and compute budget. Ordinary training validation uses
two fresh games per generation by default; `validation_games` changes that
count independently of the fixed-suite `benchmark_games`.

Download the `headless-benchmark-...` artifact from the completed workflow run:

| Artifact | Contents |
|---|---|
| `training/<timestamp>/` | Original settings, metrics, validation results, elite and per-generation checkpoints |
| `results/benchmark.csv` | Per-generation wins, losses, ties, rates, aggregate scores, mean score difference and checkpoint SHA-256 |
| `results/scenarios.jsonl` | Initial scenario parameters and outcomes for every checkpoint and game |
| `results/win-rate.svg`, `results/score-difference.svg` | Learning curves against the fixed suite |
| `results/provenance.json`, `results/requirements-freeze.txt` | Seeds, settings, evaluation revision, environment, benchmark command and installed package versions |
| `results/complete.json` | Completion marker and expected generation and game counts |
| `commands.txt`, `training.log`, `benchmark.log` | Actual workflow commands and logs |

Win rate counts only games in which the AI scores more than the CPU; ties are
not wins. Score difference is AI points minus CPU points, averaged over games.
A CPU shutout means zero CPU points, including a scoreless tie, so it is not
necessarily a win. Training fitness is a separate composite score and is not a
win rate. Generation zero is the first generation's fitness winner, not a
random-agent baseline; the saved winner is not necessarily the best-ever
model. Fixed scenarios improve comparability, but repeated evaluation on one
suite and a single training seed do not establish generalization or
training-run variability. The graphs describe performance against this CPU
opponent only; they do not prove that training improved the AI.

The workflow has finite hosted-runner limits (up to 270 minutes for training,
45 minutes for evaluation, and 330 minutes for the job). Setup and upload
also consume the job budget, so these step limits do not guarantee that all
stages will have their full allowance. Actual runtime
depends strongly on generation count, population, timing settings and
evaluation games. Increase the evaluation count for stronger evidence, but
reduce the workload if it exceeds the limits. Training cannot resume from its
checkpoints. Failed steps retain available files when artifact upload can run;
a failed, cancelled or timed-out run is not a completed benchmark and may have
no artifact.
The benchmark writes `complete.json` only after all evaluations and graphs are
finished; do not treat partial results without it as a completed benchmark.

After changing physics, compare against the earlier cloud settings first:
200 individuals, 30 generations, training seed `456457`, 25-second
generations, 2 fresh validation games and 2 benchmark games with seed `2678`,
using FPS 144, speed 2.5 and 15 steps per frame. The old run took about
57 minutes for training and 2 minutes 20 seconds for its fixed-suite
evaluation, excluding setup and upload. Different code means this is an
apples-to-apples configuration comparison, not a replay of identical
trajectories. Review the result before attempting the proposed 100-generation,
100-individual, 30-second run with 3 fresh validation games per generation;
choose the separate benchmark count explicitly. Its actual runtime is unknown
and it may exceed the budget; training cannot resume if interrupted.

For a manual reproduction on a compatible machine, check out the recorded
commit, reconstruct the Python environment using the recorded package versions
and CPU PyTorch wheel source, and use the commands in `commands.txt`. Training
creates a new timestamped directory, so update the evaluator's `--run-dir` to
that new directory and choose an unused `--output-dir`. The paths and `xvfb-run`
prefix are specific to the Linux workflow; adjust paths or the display setup
for the machine in use. The standalone evaluator can also be run against an
already completed headless run:

```console
python -m scripts.benchmark_training --run-dir runs/<timestamp> --output-dir benchmark-results --seed 10001 --games 20
```

The output directory must not already exist. The helper requires all configured
generations in `metrics.csv` and `validation.csv` and their elite checkpoints;
missing or incomplete inputs fail rather than producing a partial curve.
Provenance records whether tracked files were modified, but it does not preserve
local modifications. The workflow trains and evaluates the same checkout; for
an existing run evaluated separately, the recorded revision describes the
evaluator, not necessarily the training code. Seeds and version records support
reproduction in a matching environment; exact results are not guaranteed
across hardware, operating systems, PyTorch versions, or devices. Only load
trusted checkpoints.

## Command-line examples

```bash
python -m src.train --population 100 --generations 50 --seed 12
python -m src.train --timeout 30 --output-dir D:\training-runs
python -m src.main --fps 60 --speed 1.5 --steps-per-frame 4
```
