# Validation, serves, and benchmarking

Use validation for quick feedback during training, then use a separately
seeded benchmark to compare saved generation winners. Neither is proof of
general performance. Serve and CPU difficulty affect the scenarios, so check
the assumptions below before comparing runs.

Install the project dependencies and run commands from the repository root.
See [configuring training](running.md) to create a run and
[run artifacts](artifacts.md) to find its checkpoints.

## Serve geometry and reachability

First choose a difficulty appropriate for the run you want to examine.
Training, validation, and tester playback share a direction-specific serve
sampler. `DIFFICULTY` in `src/variables.py` or `--difficulty` controls both
the serve behavior and CPU reaction. The CPU tracks the ball at the same speed
at every difficulty, and only while it travels toward the CPU. After an inbound
side-wall bounce, the CPU delays tracking until the final fraction of the
estimated flight to its paddle. That fraction is
`0.2 + 0.8 * (difficulty / 10) ** 2`: 20% at difficulty 0, 40% at 5, and
100% at 10. The window uses physical simulation steps, not elapsed seconds;
another inbound wall bounce recalculates it and a new rally clears it. Discrete
steps and wall collision handling make the estimate approximate.

Set the value in `src/variables.py` or pass `--difficulty` to
`python -m src.main`, `python -m src.train`, or `python -m src.tester`. It
accepts finite real values from 0 to 10, including fractional values; higher
values mean harder serves, less ideal reaction slack, and a quicker CPU reaction.

| Difficulty | Requested fraction of minimum flight time reserved as slack |
|---|---|
| `0` | 100% |
| `7.5` (default) | 25% |
| `10` | 0% |

Initial position and velocity are correlated rather than independently sampled.

??? info "How the ideal landing band is calculated"
    The requested fraction is `1 - difficulty / 10`. For each direction the solver
    uses the far-court band and the fastest possible vertical velocity to find
    ideal reflected landing points reachable from **every** legal starting paddle
    center using the remaining fraction of that minimum flight time. It uses the
    slower of the AI cap `max(2, speed)` and CPU cap `speed`, plus the paddle and
    ball half-widths. Larger requested slack narrows the y band toward the far
    collision plane and narrows the permitted landing interval. The recorded
    `x_min` and `x_max` are enclosing wall-margin bounds, not an independently
    sampled rectangle: horizontal velocity remains uniformly sampled from 12% to
    32% of ball speed with either sign, and initial x is chosen by inverting a
    safe reflected landing. Position and velocity are therefore correlated.
    Validation scenarios record the complete initial velocity.

If the requested slack exceeds what the court and speeds allow, it is clamped
to the maximum achievable ideal fraction, and the run reports the clamp.
`settings.json` records requested `spawn.difficulty` and
`spawn.serve_forgiveness`, direction-specific
`effective_serve_forgiveness` and bounds, and `variables.DIFFICULTY`.
Geometries that cannot meet even zero slack in this conservative model are
rejected with an error. Tester playback loads the run's saved difficulty
unless an explicit `--difficulty` overrides it.

The calculation assumes continuous arrival, ideal wall reflections and a
paddle able to move directly at its speed cap. Actual discrete wall and
collision handling, CPU tracking, and AI decisions differ. It does **not**
guarantee real interceptions, zero observed unsaveable serves, or CPU
shutouts. The `individuals.csv` unsaveable counters continue to evaluate each
actual receiving paddle position using the original ideal physical-speed
test without reaction slack; they are not observed misses.

The previous `--target-unsaveable-rate` option and
`target_unsaveable_rate` Python arguments have been removed; there is no
equivalent direct conversion, so select a difficulty instead. Benchmarking
new runs uses their recorded difficulty. For older runs, benchmarking uses the
current default and warns that serve policies differ; provenance records the
evaluation policy. Seeded scenarios and resulting scores are not directly
comparable across the policy change, but checkpoint shapes are unchanged.

## Validation target

???+ tip "Use a larger validation suite for assessment"
    The default of 2 is quick feedback, not robust evidence of reliability.
    Training validation influences selection, so assess a checkpoint using
    the separately seeded benchmark below. Larger suites take longer and
    cannot guarantee performance on every scenario.

For example, choose either rendered or headless training. Without
`--generations`, each command runs until stopped:

```console
python -m src.main --validation-games 20
python -m src.train --validation-games 20
```

Each generation tests the top 10% of players by training fitness, at least
one, on two fresh scenarios each by default in both training modes. Players
run in separate zones concurrently and share initial scenarios and seeded
serve sequences. Choose `--validation-games 20`, or another positive count,
for more games per player. Scenarios vary ball and paddle positions, ball
direction, and duration from 6–18 seconds. Both paddles use the training
`PADDLE_WIDTH` setting, 80 pixels by default; edit `src/variables.py` to
change it for new runs. Tester playback uses the saved width when available.

The target is at least 95% wins and 90% CPU shutouts. With two games, both
must be wins and CPU shutouts, and the small sample provides limited evidence
of reliability. Reaching the target is recorded and shown in green in the
rendered window. Validation also contributes a bonus to selection fitness:
the average of win rate and shutout rate times 10% of the population's
training-fitness range. If every training fitness is identical, the maximum
bonus is 10% of the absolute tied fitness, or 0.1 if it is zero. Untested
players receive no bonus. The combined score determines the checkpointed
winner and breeding. Since selection uses these results, they are not an
independent assessment.

Results from the earlier validation policy are not directly comparable.
Current run settings and scenario records contain the actual width;
benchmarking uses the source run's recorded width, or the historical
80-pixel training default if older settings omit it.

??? info "Earlier validation paddle widths"
    Earlier versions randomized paddle width from 50–120 pixels. Removing
    that draw also changes the other scenario values produced for the same
    seed.

## Headless learning benchmark

The local evaluator compares each generation's saved fitness winner against
the same separately seeded scenarios. First train a finite headless run, then
evaluate its completed run directory. For example, in PowerShell:

```powershell
python -m src.train --population 20 --generations 5 --seed 334
python -m scripts.benchmark_training --run-dir "runs\<timestamp>" --output-dir benchmark-results --seed 10001 --games 20
```

Replace `<timestamp>` with the directory printed by training. The output
directory must not already exist. The evaluator's seed must differ from the
training seed modulo `2**32`; `--games` defaults to 20 fixed scenarios per
generation, separately from training's `--validation-games` (default 2 fresh
scenarios). The helper requires all configured generations in `metrics.csv`
and `validation.csv` and their compatible elite checkpoints. Missing or
incomplete inputs fail rather than producing a partial curve.

On completion, the output directory contains `benchmark.csv`,
`scenarios.jsonl`, graphs, `provenance.json`, `requirements-freeze.txt`,
and `complete.json`. The local evaluator writes these directly to the chosen
directory, not to a nested workflow artifact directory.

For a stopped rendered run, use
[`--rendered-prefix`](running.md#saving-and-assessing-a-rendered-run) instead. Old
two-output checkpoints need their original code/environment, not this
version's three-output evaluator.

!!! note "Historical hosted workflow"
    The manually dispatched **Headless benchmark** GitHub Actions workflow
    was removed on December 13, 2026 to avoid accidental billing. It cannot
    currently be launched from the Actions tab. The local evaluator remains
    supported; this update does not restore hosted training.

??? info "Historical hosted artifact layout"
    Previously downloaded `headless-benchmark-...` artifacts use this layout.
    Local evaluation writes the contents of `results/` directly to the
    specified output directory; it does not create workflow logs.

    | Artifact | Contents |
    |---|---|
    | `training/<timestamp>/` | Original settings, metrics, validation results, elite and per-generation checkpoints |
    | `results/benchmark.csv` | Per-generation wins, losses, ties, rates, aggregate scores, mean score difference and checkpoint SHA-256 |
    | `results/scenarios.jsonl` | Initial scenario parameters and outcomes for every checkpoint and game |
    | `results/win-rate.svg`, `results/score-difference.svg` | Learning curves against the fixed suite |
    | `results/provenance.json`, `results/requirements-freeze.txt` | Seeds, settings, evaluation revision, environment, benchmark command and installed package versions |
    | `results/complete.json` | Completion marker and expected generation and game counts |
    | `commands.txt`, `training.log`, `benchmark.log` | Actual workflow commands and logs |

Read the results as measures against this CPU opponent, not proof that
training improved the AI:

- Win rate counts only games in which the AI scores more than the CPU;
  ties are not wins. Score difference is AI points minus CPU points, averaged
  over games.
- A CPU shutout means zero CPU points, including a scoreless tie, so it is not
  necessarily a win. Training fitness is a separate composite score, not a
  win rate.
- Generation zero is the first generation's fitness winner, not a random-agent
  baseline; the saved winner is not necessarily the best-ever model.

Fixed scenarios improve comparability, but repeated evaluation on one suite
and a single training seed do not establish generalization or training-run
variability.

Runtime depends strongly on generation count, population, timing settings and
evaluation games. Increase the evaluation count for stronger evidence, but
choose a workload suitable for the machine. Training cannot resume from its
checkpoints. The benchmark writes `complete.json` only after all evaluations and graphs are
finished; do not treat partial results without it as a completed benchmark.

??? info "Historical cloud benchmark settings"
    For historical configuration comparisons, the earlier cloud settings were:
    200 individuals, 30 generations, training seed `456457`, 25-second
    generations, 2 fresh validation games and 2 benchmark games with seed `2678`,
    using FPS 144, speed 2.5 and 15 steps per frame. The old run took about
    57 minutes for training and 2 minutes 20 seconds for its fixed-suite
    evaluation, excluding setup and upload. Reusing these settings with current
    code is a configuration comparison, not a replay of identical trajectories
    or a controlled measurement of one algorithm change.

For a manual reproduction on a compatible machine, check out the recorded
commit, reconstruct the Python environment using the recorded package versions
and CPU PyTorch wheel source, and use the commands in `commands.txt`. Training
creates a new timestamped directory, so update the evaluator's `--run-dir` to
that new directory and choose an unused `--output-dir`. The paths and `xvfb-run`
prefix are specific to the historical Linux workflow; adjust paths or the
display setup for the machine in use.

Provenance records whether tracked files were modified, but it does not
preserve local modifications. The historical workflow trained and evaluated
the same checkout; for an existing run evaluated separately, the recorded
revision describes the evaluator, not necessarily the training code. Seeds
and version records support reproduction in a matching environment; exact
results are not guaranteed across hardware, operating systems, PyTorch
versions, or devices. Only load trusted checkpoints.

